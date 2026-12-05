"""16.3 — dez músicas do teste pela aplicação, contra as previsões do notebook.

A pergunta é: *"every transformation of the training pipeline runs again here, in the same order,
with the same fitted parameters. Demonstrate it"*. A demonstração não é olhar para dez previsões e
ver que coincidem — se coincidissem por sorte, não se saberia. Por isso compara-se também, para cada
música, **as 80 colunas de entrada**, uma a uma, com a linha que o notebook 14 usou. Se os vectores
batem e o estimador é o mesmo objecto, as previsões não podem divergir, e a tabela das dez passa a
ser a demonstração em vez do teste.

Três cuidados para isto medir o que diz medir:

1. **Passa pela aplicação, não pelo nosso código.** Chama-se `contract.predict`, que é o que a página
   chama, e os metadados são montados com o `contract.prediction_metadata` a partir da linha do
   `metadata.csv` e das caixas pré-enchidas — exactamente o que o `app.py` faz quando se escolhe uma
   música no menu.
2. **Os ficheiros são copiados para nomes neutros** num diretório temporário (`audio`, `lyrics`,
   `cover`), como a página faz com os ficheiros carregados. Se as features continuarem a bater,
   fica provado que nada depende do nome do ficheiro nem da pasta `Q1..Q4` — que é o rótulo, e a
   regra 5 proíbe lê-lo como informação.
3. **As dez músicas saem de uma regra**, escrita antes de ver os resultados: ordenadas por
   `Audio_Song`, as duas primeiras de cada quadrante, mais as duas primeiras sem capa (para a
   previsão passar pela política de faltas da 16.5). Se faltarem, completa-se pela mesma ordem.

Correr de dentro de `16_deployment/`, com o `model.joblib` já escrito:

    python student_pipeline.py      # grava o model.joblib
    python demo_16_3.py             # escreve reports/tables/16.3_dez_musicas.csv
"""
from __future__ import annotations

import joblib
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import contract  # noqa: E402  (a app importa-se depois de o seu diretório entrar no sys.path)
import student_pipeline as sp  # noqa: E402

from ecac.config import ARTIFACTS, CLASSES, TABLES  # noqa: E402
from ecac.data import load_cleaned_dataset, load_metadata, split_test  # noqa: E402
from ecac.selection import engineered_data  # noqa: E402

TOLERANCIA = 1e-6   # as matrizes da 10.1 foram calculadas noutra máquina: float32, ~1e-7 (#44)


def escolher(test: pd.DataFrame, sem_capa: set[str], n_por_classe: int = 2, n_sem_capa: int = 2):
    """As dez músicas, pela regra do cabeçalho. Determinista e independente do resultado."""
    ordenadas = test.sort_values("Audio_Song")
    escolhidas: list[str] = []
    for q in CLASSES:
        ids = ordenadas.loc[ordenadas.Quadrant == q, "Audio_Song"].tolist()
        escolhidas += ids[:n_por_classe]
    faltam_capa = [i for i in ordenadas.Audio_Song if i in sem_capa and i not in escolhidas]
    escolhidas += faltam_capa[:n_sem_capa]
    for i in ordenadas.Audio_Song:
        if len(escolhidas) >= n_por_classe * len(CLASSES) + n_sem_capa:
            break
        if i not in escolhidas:
            escolhidas.append(i)
    return escolhidas[:n_por_classe * len(CLASSES) + n_sem_capa]


def como_a_pagina(record: dict) -> dict:
    """Os metadados que a página envia ao escolher esta música no menu.

    O `_apply_observation` pré-enche uma caixa por campo de `METADATA_FIELDS` a partir da linha, e o
    `prediction_metadata` junta-as ao resto da linha (sem o `Quadrant`). Enviar `fields=None` **não**
    é equivalente: nesse caso o `prediction_metadata` remove todos os campos que são caixa.
    """
    caixas = {c: ("" if record.get(c) is None else str(record.get(c, ""))) for c in contract.METADATA_FIELDS}
    return contract.prediction_metadata(record, caixas)


def main() -> None:
    songs = load_cleaned_dataset()
    _, test = split_test(songs)
    X_all, _ = engineered_data(songs)
    posicao = {s: i for i, s in enumerate(songs.Audio_Song)}

    raw = load_metadata()
    linha_crua = {r["Audio_Song"]: r for r in raw.to_dict("records")}
    notebook = pd.read_csv(ARTIFACTS / "14_previsoes_teste.csv", encoding="utf-8").set_index("Audio_Song")
    colunas = list(joblib.load(sp.MODEL_PATH)["columns"])

    sem_capa = {s.Audio_Song for s in test.itertuples() if sp.song_media(s.Audio_Song)["cover_path"] is None}
    escolhidas = escolher(test, sem_capa)
    print(f"teste: {len(test)} músicas · sem capa: {len(sem_capa)} · escolhidas: {len(escolhidas)}\n")

    linhas = []
    for sid in escolhidas:
        verdade = test.loc[test.Audio_Song == sid, "Quadrant"].iloc[0]
        lyric_id = songs.loc[songs.Audio_Song == sid, "Lyric_Song"].iloc[0]
        media = sp.song_media(sid, lyric_id)

        # como a página: bytes iguais, nomes neutros num temporário
        with tempfile.TemporaryDirectory(prefix="ecac-16.3-") as tmp:
            destino = {}
            for chave, origem in media.items():
                if origem is None:
                    destino[chave] = None
                    continue
                novo = Path(tmp) / f"{chave.split('_')[0]}{Path(origem).suffix}"
                shutil.copyfile(origem, novo)
                destino[chave] = novo

            meta = como_a_pagina(linha_crua[sid])
            resultado = contract.predict(meta, **destino)
            row = sp.feature_row(meta, **destino)

        esperado = X_all.iloc[posicao[sid]]
        iguais = 0
        difs = []
        for c in colunas:
            a, b = row[c], esperado[c]
            if isinstance(a, str) or isinstance(b, str):
                ok = str(a) == str(b)
            else:
                a = float(a) if a == a else np.nan
                b = float(b) if b == b else np.nan
                ok = (np.isnan(a) and np.isnan(b)) or abs(a - b) <= TOLERANCIA
            iguais += ok
            if not ok:
                difs.append(c)

        p_app = resultado["quadrant"]
        c_app = max(resultado["probabilities"].values())
        p_nb = notebook.loc[sid, "previsto"]
        c_nb = float(notebook.loc[sid, "confiança"])
        linhas.append({
            "música": sid,
            "quadrante real": verdade,
            "previsão (notebook)": p_nb,
            "confiança (notebook)": round(c_nb, 4),
            "previsão (aplicação)": p_app,
            "confiança (aplicação)": round(c_app, 4),
            "idêntica": "sim" if p_app == p_nb and abs(c_app - c_nb) < 5e-4 else "NÃO",
            "colunas iguais": f"{iguais}/{len(colunas)}",
            "ficheiros": "".join("ALC"[i] if destino[k] is not None else "–"
                                 for i, k in enumerate(("audio_path", "lyrics_path", "cover_path"))),
        })
        if difs:
            print(f"  {sid}: colunas diferentes → {difs}")

    tabela = pd.DataFrame(linhas).set_index("música")
    TABLES.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(TABLES / "16.3_dez_musicas.csv", encoding="utf-8")
    print(tabela.to_string())

    n_ident = (tabela["idêntica"] == "sim").sum()
    n_cols = sum(int(v.split("/")[0]) for v in tabela["colunas iguais"])
    total = len(tabela) * len(colunas)
    print(f"\nprevisões idênticas: {n_ident}/{len(tabela)}"
          f" · colunas iguais: {n_cols}/{total}"
          f" (tolerância {TOLERANCIA:g}; A=áudio, L=letra, C=capa)")
    if n_ident != len(tabela):
        raise SystemExit("ALGUMA PREVISÃO DIFERE — a 16.3 não se pode reportar assim.")


if __name__ == "__main__":
    main()

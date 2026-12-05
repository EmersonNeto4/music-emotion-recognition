"""16.3, a verificação completa: as **409** músicas de teste, não só as dez da tabela.

As dez da `demo_16_3.py` saem de uma regra fixada antes de ver resultados, mas uma regra não garante
cobertura: o `fix_errors` passa a correr música a música, e casos raros — uma sentinela 1900 no
`ActualYear`, uma `Duration` em milissegundos, uma letra sem título — podem ser tratados de outra
forma à unidade do que em lote. Foi o que o Emerson apontou na revisão do #90, e tem razão: **409/409
é mais forte do que 800/800**, porque cobre o corpus de teste inteiro em vez de uma amostra.

O que se compara, por música: as **80 colunas de entrada** calculadas pelo caminho dos ficheiros contra
a linha que o notebook 14 usou (`engineered_data`), e a **previsão** contra a do notebook
(`artifacts/14_previsoes_teste.csv`).

Nada é ajustado: o modelo vem do `model.joblib` e as previsões do notebook vêm do ficheiro. Isto é uma
verificação de reprodutibilidade, não uma segunda pontuação do teste.

Tolerância de 1e-6 nas colunas numéricas: as matrizes da 10.1 foram calculadas noutra máquina e o
float32 dá diferenças de ~1e-7 (decisão 44). O relatório diz quais colunas chegam a diferir e qual é a
maior diferença, para a tolerância ser uma escolha informada e não um tapete.

Demora ~5-10 min (a extração do áudio das 409). Correr da raiz do repositório:

    python 16_deployment/verificar_409.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import contract  # noqa: E402
import student_pipeline as sp  # noqa: E402

from ecac.config import ARTIFACTS, TABLES  # noqa: E402
from ecac.data import load_cleaned_dataset, load_metadata, split_test  # noqa: E402
from ecac.selection import engineered_data  # noqa: E402

TOLERANCIA = 1e-6


def main() -> None:
    songs = load_cleaned_dataset()
    _, test = split_test(songs)
    X_all, _ = engineered_data(songs)
    posicao = {s: i for i, s in enumerate(songs.Audio_Song)}
    colunas = list(joblib.load(sp.MODEL_PATH)["columns"])

    notebook = pd.read_csv(ARTIFACTS / "14_previsoes_teste.csv", encoding="utf-8").set_index("Audio_Song")
    crua = {r["Audio_Song"]: r for r in load_metadata().to_dict("records")}

    print(f"a verificar {len(test)} músicas de teste, {len(colunas)} colunas cada "
          f"({len(test) * len(colunas)} comparações)")

    pior = {}            # coluna -> maior |diferença| vista
    difere_em = {}       # coluna -> em quantas músicas excede a tolerância
    musicas_ok = 0
    previsoes_ok = 0
    falhas = []

    for n, linha in enumerate(test.itertuples(), start=1):
        sid = linha.Audio_Song
        media = sp.song_media(sid, linha.Lyric_Song)
        registo = crua[sid]
        caixas = {c: ("" if registo.get(c) is None else str(registo.get(c, "")))
                  for c in contract.METADATA_FIELDS}
        meta = contract.prediction_metadata(registo, caixas)

        try:
            row = sp.feature_row(meta, **media)
            resultado = contract.predict(meta, **media)
        except Exception as erro:                      # uma música que rebenta é um achado, não um fim
            falhas.append({"música": sid, "o que falhou": f"{type(erro).__name__}: {erro}"})
            continue

        esperado = X_all.iloc[posicao[sid]]
        iguais = True
        for c in colunas:
            a, b = row[c], esperado[c]
            if isinstance(a, str) or isinstance(b, str):
                ok = str(a) == str(b)
                d = 0.0 if ok else float("inf")
            else:
                a = float(a) if a == a else np.nan
                b = float(b) if b == b else np.nan
                if np.isnan(a) and np.isnan(b):
                    ok, d = True, 0.0
                else:
                    d = abs(a - b)
                    ok = d <= TOLERANCIA
            if d > pior.get(c, 0.0):
                pior[c] = d
            if not ok:
                iguais = False
                difere_em[c] = difere_em.get(c, 0) + 1
        musicas_ok += iguais

        p_nb = notebook.loc[sid, "previsto"]
        previsoes_ok += resultado["quadrant"] == p_nb
        if resultado["quadrant"] != p_nb:
            falhas.append({"música": sid,
                           "o que falhou": f"previsão {resultado['quadrant']} contra {p_nb} do notebook"})
        if n % 50 == 0:
            print(f"  {n}/{len(test)} · colunas iguais em {musicas_ok} · previsões iguais {previsoes_ok}")

    print(f"\nmúsicas com as {len(colunas)} colunas iguais: {musicas_ok}/{len(test)}")
    print(f"previsões iguais às do notebook:            {previsoes_ok}/{len(test)}")
    print(f"colunas que chegam a exceder {TOLERANCIA:g}: {sorted(difere_em) or 'nenhuma'}")

    maiores = sorted(pior.items(), key=lambda kv: -kv[1])[:5]
    print("\nmaior |diferença| por coluna (as 5 piores, para a tolerância ser informada):")
    for c, d in maiores:
        print(f"  {c:24} {d:.3e}")

    resumo = pd.DataFrame([{
        "músicas": len(test),
        "colunas por música": len(colunas),
        "músicas com todas as colunas iguais": musicas_ok,
        "previsões iguais ao notebook": previsoes_ok,
        "tolerância": TOLERANCIA,
        "maior diferença": max(pior.values()) if pior else 0.0,
        "coluna da maior diferença": maiores[0][0] if maiores else "—",
        "colunas que excedem a tolerância": ", ".join(sorted(difere_em)) or "nenhuma",
    }])
    TABLES.mkdir(parents=True, exist_ok=True)
    resumo.to_csv(TABLES / "16.3_todas_409.csv", index=False, encoding="utf-8")
    if falhas:
        pd.DataFrame(falhas).to_csv(TABLES / "16.3_falhas.csv", index=False, encoding="utf-8")
        print(f"\n{len(falhas)} falhas, em reports/tables/16.3_falhas.csv")
    print(f"escrito {TABLES / '16.3_todas_409.csv'}")


if __name__ == "__main__":
    main()

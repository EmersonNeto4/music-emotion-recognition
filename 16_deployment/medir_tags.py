"""16.4 — quanto é que o modelo perde com as tags **ausentes**, e porque é que isso não é o 0,026 da 15.1.

A 16.4 pergunta que campos de metadados existiriam para uma música que ainda não está em catálogo
nenhum, e o que se segue para o modelo. As quatro colunas de tags (`Genres`, `GenreWeights`, `Styles`,
`StyleWeights`) são do AllMusic e **não existem** para essa música: chegam vazias, e o `TagEncoder`
devolve zeros em todas as tags, sem indicador de falta (decisão 39, e a 73 na aplicação).

Faltava o número. O que havia era o 0,026 da 15.1 — a queda quando se **baralha** o `Styles` —, e
baralhar não é tirar:

* **baralhadas**, cada música fica com as tags de outra: tags erradas, e as músicas dispersam-se;
* **ausentes**, todas as músicas ficam com o **mesmo** vector de zeros, e deslocam-se na mesma direção
  no espaço da LDA.

São perguntas diferentes e podem dar números diferentes em qualquer sentido, por isso este script mede
**as duas** sobre exactamente as mesmas colunas e os mesmos folds, em vez de as comparar de boca.

**Desenho.** O modelo é ajustado como o que está em produção (com tags, porque as músicas de treino
têm-nas) e a condição muda só na **validação** — que é a situação real: o modelo já existe e a música
nova é que chega sem tags. Em cada fold do protocolo da secção 8, com o modelo ajustado no treino
(`evaluate(..., keep_models=True)`, o mecanismo que a 15.1 usa), pontuam-se as músicas de validação
três vezes: como estão, com as quatro colunas a vazio, e com as quatro baralhadas juntas (10 repetições).

**Leitura.** São **duas condições fixadas de antemão**, por isso a regra da #47 aplica-se sem correção
para testes múltiplos: 5 de 5 folds separa-se, 4 de 5 é uma direção, ≤ 3 é empate. É a distinção que a
#70 fixou — a mesma regra usada como filtro sobre muitas entradas (a 15.1) precisaria de Holm; aqui não.

Precisa dos dados locais e das matrizes da 10.1 em `artifacts/features/`. Demora ~10 min (a CV aninhada
do pipeline final). Correr da raiz do repositório, igual em Windows e macOS:

    python 16_deployment/medir_tags.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ecac.config import SEED, TABLES
from ecac.data import load_cleaned_dataset, split_test
from ecac.evaluation import evaluate
from ecac.grid import LDA_DIM, cell_pipeline
from ecac.imputation import TAGS
from ecac.selection import engineered_data

N_REPETICOES = 10

# O terminal do Windows e cp1252 e rejeita U+2212. Num notebook a saida e UTF-8 e isto nao acontece;
# num script acontecia DEPOIS da medicao e ANTES de os CSV serem escritos: dez minutos de CV perdidos
# por causa de uma mensagem. Dai o reconfigure, e dai gravar antes de imprimir.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    songs = load_cleaned_dataset()
    dev, test = split_test(songs)
    X_all, blocks = engineered_data(songs)
    is_test = songs.Audio_Song.isin(set(test.Audio_Song)).to_numpy()
    X = X_all[~is_test].reset_index(drop=True)
    y = dev.Quadrant.to_numpy()
    grupos = dev.group.to_numpy()

    print(f"dev {len(y)} músicas · colunas de tags: {TAGS}")
    print("a correr a CV do pipeline final (#67) com keep_models — demora ~10 min...")
    res = evaluate(cell_pipeline("engineered", "lda", LDA_DIM, blocks), X, y,
                   groups=grupos, protocol="artist", keep_models=True)
    print(f"macro F1 em validação: {res.summary()['macro_f1_mean']:.3f} "
          f"± {res.summary()['macro_f1_std']:.3f}")

    rng = np.random.default_rng(SEED)
    linhas = []
    for k, (te, modelo) in enumerate(zip(res.test_idx, res.models)):
        Xv, yv = X.iloc[te].reset_index(drop=True), np.asarray(y)[te]
        base = f1_score(yv, modelo.predict(Xv), average="macro")

        # ausentes: todas as músicas de validação ficam sem tags, como uma música fora de catálogo
        Xz = Xv.copy()
        Xz[TAGS] = ""
        sem = f1_score(yv, modelo.predict(Xz), average="macro")

        # baralhadas: as mesmas colunas, com a mesma permutação das linhas (como a 15.1 faz)
        baralhadas = []
        for _ in range(N_REPETICOES):
            Xp = Xv.copy()
            Xp[TAGS] = Xv[TAGS].iloc[rng.permutation(len(Xv))].to_numpy()
            baralhadas.append(f1_score(yv, modelo.predict(Xp), average="macro"))

        linhas.append({"fold": k, "como estão": base, "sem tags": sem,
                       "baralhadas": float(np.mean(baralhadas)),
                       "queda sem tags": base - sem,
                       "queda baralhadas": base - float(np.mean(baralhadas))})
        print(f"  fold {k}: base {base:.3f} · sem tags {sem:.3f} "
              f"({base - sem:+.3f}) · baralhadas {np.mean(baralhadas):.3f} "
              f"({base - np.mean(baralhadas):+.3f})")

    por_fold = pd.DataFrame(linhas).set_index("fold")
    resumo = pd.DataFrame([
        {"condição": nome,
         "queda média": por_fold[col].mean(),
         "desvio entre folds": por_fold[col].std(ddof=1),
         "folds com queda": f"{int((por_fold[col] > 0).sum())}/{len(por_fold)}",
         "leitura (#47)": ("separa-se" if (por_fold[col] > 0).all()
                           else "direção" if (por_fold[col] > 0).sum() == 4 else "empate")}
        for nome, col in (("tags ausentes (16.4)", "queda sem tags"),
                          ("tags baralhadas (como a 15.1)", "queda baralhadas"))
    ]).set_index("condição")

    # gravar primeiro, imprimir depois: uma mensagem que falha nao pode levar a medicao consigo
    resumo.round(4).to_csv(TABLES / "16.4_sem_tags.csv", encoding="utf-8")
    por_fold.round(4).to_csv(TABLES / "16.4_sem_tags_por_fold.csv", encoding="utf-8")

    print("\n" + resumo.round(3).to_string())
    dif = (resumo.loc["tags ausentes (16.4)", "queda média"]
           - resumo.loc["tags baralhadas (como a 15.1)", "queda média"])
    print(f"\nausentes menos baralhadas: {dif:+.3f} "
          f"({'tirar custa mais' if dif > 0 else 'baralhar custa mais'})")
    print(f"escritos {TABLES / '16.4_sem_tags.csv'} e o detalhe por fold")


if __name__ == "__main__":
    main()

"""Secção 15: interpretação do modelo.

Tudo se mede dentro dos folds de dev (`evaluate(..., keep_models=True)`), com o modelo ajustado no treino de
cada fold e as músicas de validação desse fold. O teste não entra (regra 1).

- `permutation_importance_cv` (15.1): baralham-se as linhas de uma entrada (uma coluna, ou um bloco de colunas
  juntas) só nas músicas de validação, e mede-se quanto cai o macro F1. Baralha-se a **entrada**, antes de
  qualquer transformação, por isso funciona igual com seleção, PCA ou LDA: é agnóstico ao modelo.
- `direction` (15.1): o sentido do efeito de cada feature, pela associação (ρ de Spearman) entre o seu valor e o
  lado de cada eixo que o modelo previu (estatística simples, como na secção 3).
- `neighbours` (15.2): as vizinhas de treino de uma música e, por bloco, se é nesse bloco que elas são parecidas
  (a distância às vizinhas contra a distância média a todas as músicas de treino).

O capítulo das notas sobre explicação de modelos (o 14, com o `shap`) ainda não foi publicado: a importância por
permutação é o método agnóstico mais simples, e a terminologia confirma-se quando ele sair.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from .config import SEED

VALENCE_POSITIVE = ("Q1", "Q4")   # quadrantes do lado positivo da valência
AROUSAL_HIGH = ("Q1", "Q2")       # quadrantes do lado alto do arousal


def permutation_importance_cv(result, X: pd.DataFrame, y, inputs: dict, n_repeats: int = 10,
                              seed: int = SEED) -> pd.DataFrame:
    """Queda do macro F1 quando se baralha cada entrada nas músicas de validação de cada fold.

    `result`: o `Result` de `evaluate(..., keep_models=True)`; `inputs`: `{nome: [colunas de X]}` (as colunas de um
    nome são baralhadas juntas, com a mesma permutação das linhas). Devolve uma linha por entrada, fold e
    repetição, com `queda` = macro F1 original − macro F1 com a entrada baralhada."""
    if not result.models:
        raise ValueError("o Result tem de vir de evaluate(..., keep_models=True)")
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    rows = []
    for k, (te, model) in enumerate(zip(result.test_idx, result.models)):
        Xv, yv = X.iloc[te].reset_index(drop=True), y[te]
        base = f1_score(yv, model.predict(Xv), average="macro")
        for name, cols in inputs.items():
            for r in range(n_repeats):
                Xp = Xv.copy()
                Xp[list(cols)] = Xv[list(cols)].iloc[rng.permutation(len(Xv))].to_numpy()
                rows.append({"entrada": name, "fold": k, "repetição": r,
                             "queda": base - f1_score(yv, model.predict(Xp), average="macro")})
    return pd.DataFrame(rows)


def summarize_importance(imp: pd.DataFrame) -> pd.DataFrame:
    """Por entrada: a queda média (média das repetições em cada fold, depois média dos folds), o desvio entre
    folds e em quantos folds a queda é positiva, ordenado da maior queda para a menor."""
    by_fold = imp.groupby(["entrada", "fold"]).queda.mean().unstack("fold")
    out = pd.DataFrame({"queda do macro F1": by_fold.mean(axis=1), "± (folds)": by_fold.std(axis=1, ddof=1),
                        "folds com queda": (by_fold > 0).sum(axis=1)})
    return out.sort_values("queda do macro F1", ascending=False)


def direction(result, values: pd.DataFrame) -> pd.DataFrame:
    """O sentido do efeito de cada coluna numérica de `values` (uma linha por música de X, pela mesma ordem):
    ρ de Spearman entre o valor e o lado previsto de cada eixo, nas previsões de validação de todos os folds."""
    pos = np.concatenate(result.test_idx)
    pred = pd.Series(np.concatenate(result.pred))
    v_pos, a_high = pred.isin(VALENCE_POSITIVE).astype(int), pred.isin(AROUSAL_HIGH).astype(int)
    rows = {}
    for c in values.columns:
        x = pd.to_numeric(values[c].iloc[pos].reset_index(drop=True), errors="coerce")
        ok = x.notna()
        rows[c] = {"ρ com a valência prevista": spearmanr(x[ok], v_pos[ok]).statistic,
                   "ρ com o arousal previsto": spearmanr(x[ok], a_high[ok]).statistic}
    return pd.DataFrame(rows).T


def neighbours(model, X_train: pd.DataFrame, X_query: pd.DataFrame, column_blocks=None, block_space=None) -> tuple:
    """As vizinhas de treino de cada música de `X_query`, como o kNN de `model` as vê, e em que blocos se parecem.

    `model`: um pipeline ajustado (o passo final é o kNN). Usa o `n_neighbors` e a `metric` escolhidos no fold.
    Devolve `(índices, distâncias, razões)`: `índices` são posições em `X_train`.

    `razões` (só com `column_blocks`, o bloco de cada coluna do espaço onde se medem os blocos): uma tabela por
    música, com uma linha por bloco, e a razão entre a distância desse bloco às k vizinhas (média) e a distância
    desse bloco a todas as músicas de treino (média). **Abaixo de 1, é nesse bloco que as vizinhas são mais
    parecidas com a música do que uma música de treino qualquer; acima de 1, é onde são diferentes.** Por ser uma
    razão, não depende do número de colunas do bloco (uma fração da distância total dependeria: um bloco com mais
    colunas tem mais distância). A distância de um bloco é a soma das |diferenças| com manhattan e das diferenças
    ao quadrado com euclidiana, as parcelas de que a distância do kNN é feita.

    `block_space`: o pipeline (ajustado) que dá o espaço onde se medem os blocos; por omissão, `model[:-1]`, o
    espaço do kNN. Se o kNN trabalhar num espaço que mistura os blocos (PCA, LDA), passa-se o passo de antes (ex.:
    `model[:-2]`): as vizinhas continuam a ser as do kNN, e os blocos medem-se nas colunas que ainda têm bloco."""
    rep, knn = model[:-1], model[-1]
    dist, idx = knn.kneighbors(np.asarray(rep.transform(X_query), dtype=float))
    ratios = None
    if column_blocks is not None:
        space = block_space if block_space is not None else rep
        B_tr = np.asarray(space.transform(X_train), dtype=float)
        B_q = np.asarray(space.transform(X_query), dtype=float)
        blocks = np.asarray(column_blocks)
        if len(blocks) != B_tr.shape[1]:
            raise ValueError(f"column_blocks tem {len(blocks)} entradas e o espaço dos blocos {B_tr.shape[1]} colunas")
        power = 1 if knn.effective_metric_ == "manhattan" else 2
        ratios = []
        for q, row in enumerate(idx):
            parts = pd.DataFrame(np.abs(B_tr - B_q[q]) ** power).T.groupby(blocks).sum().T   # treino × blocos
            ratios.append(pd.DataFrame({"às vizinhas": parts.iloc[row].mean(), "a todo o treino": parts.mean()})
                          .assign(razão=lambda d: d["às vizinhas"] / d["a todo o treino"]))
    return idx, dist, ratios

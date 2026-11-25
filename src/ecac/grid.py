"""Secção 12: a grelha representação × tratamento (Exp. 3 e 4).

Cada célula é uma condição (12: "Every cell is a condition, and every cell has the same dimension"):
uma linha (`engineered`, `learned`, `both`), um tratamento (`selected`, `pca`, `lda`) e uma dimensão
de `DIMS`. A LDA só existe a 3 ("its column is filled at three only"). Com `DIMS = (3, 8, 16, 32)`
(#54) são 27 condições: 3 linhas × (4 + 4 + 1).

Cada condição corre no `evaluate` (protocolo único, artist-disjoint, `KNN_GRID` dentro de cada fold).
As peças vêm da 11 (`ecac.selection`): `representation_transformer` (com o peso por bloco da #58 só
antes do PCA e da LDA), `reducer` (o embedded da #56, o PCA, a LDA com *shrinkage* da #59).
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .evaluation import evaluate
from .selection import DIMS, SafeMemory, engineered_data, learned_data, reducer, representation_transformer

ROWS = ("engineered", "learned", "both")
KINDS = ("selected", "pca", "lda")
LDA_DIM = 3


def grid_cells(dims=DIMS) -> list[tuple[str, str, int]]:
    """As condições da grelha, `(linha, tratamento, dimensão)`, por ordem: dimensão, linha, tratamento."""
    return [(row, kind, dim) for dim in dims for row in ROWS for kind in KINDS
            if kind != "lda" or dim == LDA_DIM]


def grid_data(songs: pd.DataFrame) -> dict:
    """`{linha: (X, blocos engenheirados, blocos aprendidos)}` para as três linhas, uma música por linha
    de `songs` (pela mesma ordem). Os vetores aprendidos leem-se uma só vez."""
    Xe, eng_blocks = engineered_data(songs)
    Xl, learned_blocks = learned_data(songs)
    return {"engineered": (Xe, eng_blocks, None),
            "learned": (Xl, None, learned_blocks),
            "both": (pd.concat([Xe, Xl], axis=1), eng_blocks, learned_blocks)}


def _memory(memory):
    return SafeMemory(memory) if isinstance(memory, (str, Path)) else memory


def cell_pipeline(row: str, kind: str, dim: int, eng_blocks=None, learned_blocks=None, memory=None) -> Pipeline:
    """O pipeline de uma célula: representação → redução → kNN (o passo final chama-se `knn`, como o
    `evaluate` exige). `memory` (uma pasta, ou uma `SafeMemory`) é a cache dos passos do pipeline e também
    a do caminho L1 do embedded, que assim se calcula uma vez por fold e serve as quatro dimensões."""
    memory = _memory(memory)
    return Pipeline([("rep", representation_transformer(row, kind, eng_blocks, learned_blocks)),
                     ("red", reducer(kind, dim, memory=memory)),
                     ("knn", KNeighborsClassifier())], memory=memory)


def run_cell(row: str, kind: str, dim: int, data: dict, y, groups, memory=None) -> dict:
    """Corre uma célula no `evaluate` (artist-disjoint) e devolve uma linha: médias, o F1 e a accuracy de
    cada fold (para as comparações fold a fold), os hiperparâmetros escolhidos em cada fold (12.5) e o
    tempo da célula inteira (12.7)."""
    X, eng_blocks, learned_blocks = data[row]
    t0 = time.time()
    res = evaluate(cell_pipeline(row, kind, dim, eng_blocks, learned_blocks, memory), X, y,
                   groups=groups, protocol="artist")
    seconds = time.time() - t0
    s = res.summary()
    out = {"row": row, "kind": kind, "dim": dim,
           "macro_f1": s["macro_f1_mean"], "macro_f1_std": s["macro_f1_std"],
           "acc": s["acc_mean"], "acc_std": s["acc_std"], "seconds": round(seconds, 1)}
    for i, (f1, acc, p) in enumerate(zip(res.f1, res.acc, res.best_params), start=1):
        out[f"f1_fold{i}"] = f1
        out[f"acc_fold{i}"] = acc
        out[f"params_fold{i}"] = f"{p['knn__n_neighbors']}/{p['knn__metric']}/{p['knn__weights']}"
    return out

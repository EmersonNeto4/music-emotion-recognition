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

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .evaluation import evaluate, make_cv
from .selection import (DIMS, EqualWeight, SafeMemory, _learned_branch, engineered_data, engineered_transformer,
                        learned_data, reducer, representation_transformer)

ROWS = ("engineered", "learned", "both")
KINDS = ("selected", "pca", "lda")
LDA_DIM = 3

# 12.6: os quatro domínios, o vetor aprendido de cada um (os metadados não têm) e os ramos do
# `engineered_transformer` que lhe pertencem (o TF-IDF reduzido é das letras; as tags são dos metadados)
DOMAINS = {"áudio": "audio", "letras": "lyrics", "capas": "covers", "metadados": None}
_ENG_BRANCHES = {"áudio": ("media",), "letras": ("media", "tfidf"), "capas": ("media",), "metadados": ("meta", "tags")}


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


def domain_transformer(row: str, domain: str, eng_blocks: dict, learned_blocks: dict | None = None,
                       weighted: bool = True):
    """O passo de representação da linha `row` restrito a um domínio (12.6, "Repeat the best cell once per
    domain"). As engenheiradas do domínio são os ramos do `engineered_transformer` que lhe pertencem, com
    as mesmas definições (as letras levam o TF-IDF reduzido; os metadados, as 4 numéricas e as tags). Na
    linha `"both"` junta-se o vetor aprendido do domínio, com metade da distância para cada família
    (`weighted`, a #58 com um só domínio aprendido); os metadados não têm vetor aprendido, e aí as duas
    linhas são a mesma."""
    eng = engineered_transformer({domain: eng_blocks[domain]} if domain in eng_blocks else {})
    eng.transformers = [t for t in eng.transformers if t[0] in _ENG_BRANCHES[domain]]
    learned = DOMAINS[domain]
    if row == "engineered" or learned is None:
        return eng
    if row != "both":
        raise ValueError(f"linha sem versão por domínio: {row}")
    eng_cols = list(dict.fromkeys(c for _, _, cols in eng.transformers
                                  for c in ([cols] if isinstance(cols, str) else cols)))
    eng_steps = [("eng", eng)] + ([("weight", EqualWeight())] if weighted else [])
    return ColumnTransformer([("engineered", Pipeline(eng_steps), eng_cols),
                              (learned, _learned_branch(weighted), learned_blocks[learned])])


def cell_pipeline(row: str, kind: str, dim: int, eng_blocks=None, learned_blocks=None, memory=None,
                  domain: str | None = None) -> Pipeline:
    """O pipeline de uma célula: representação → redução → kNN (o passo final chama-se `knn`, como o
    `evaluate` exige). `memory` (uma pasta, ou uma `SafeMemory`) é a cache dos passos do pipeline e também
    a do caminho L1 do embedded, que assim se calcula uma vez por fold e serve as quatro dimensões.
    Com `domain`, a representação fica restrita a esse domínio (`domain_transformer`, 12.6)."""
    memory = _memory(memory)
    rep = (representation_transformer(row, kind, eng_blocks, learned_blocks) if domain is None
           else domain_transformer(row, domain, eng_blocks, learned_blocks, weighted=kind != "selected"))
    return Pipeline([("rep", rep), ("red", reducer(kind, dim, memory=memory)),
                     ("knn", KNeighborsClassifier())], memory=memory)


def run_cell(row: str, kind: str, dim: int, data: dict, y, groups, memory=None, domain: str | None = None) -> dict:
    """Corre uma célula no `evaluate` (artist-disjoint) e devolve uma linha: médias, o F1 e a accuracy de
    cada fold (para as comparações fold a fold), os hiperparâmetros escolhidos em cada fold (12.5) e o
    tempo da célula inteira (12.7). Com `domain`, a célula restrita a um domínio (12.6)."""
    X, eng_blocks, learned_blocks = data[row]
    t0 = time.time()
    res = evaluate(cell_pipeline(row, kind, dim, eng_blocks, learned_blocks, memory, domain), X, y,
                   groups=groups, protocol="artist")
    seconds = time.time() - t0
    s = res.summary()
    out = {"row": row, "kind": kind, "dim": dim} | ({"domain": domain} if domain else {})
    out |= {"macro_f1": s["macro_f1_mean"], "macro_f1_std": s["macro_f1_std"],
            "acc": s["acc_mean"], "acc_std": s["acc_std"], "seconds": round(seconds, 1)}
    for i, (f1, acc, p) in enumerate(zip(res.f1, res.acc, res.best_params), start=1):
        out[f"f1_fold{i}"] = f1
        out[f"acc_fold{i}"] = acc
        out[f"params_fold{i}"] = f"{p['knn__n_neighbors']}/{p['knn__metric']}/{p['knn__weights']}"
    return out


def outer_splits(X, y, groups) -> list[tuple[np.ndarray, np.ndarray]]:
    """Os cinco folds externos do `evaluate` (artist-disjoint, mesma semente): as mesmas músicas de treino e
    de validação em que a grelha foi medida."""
    return list(make_cv("artist").split(X, np.asarray(y), np.asarray(groups)))


def time_cell(row: str, kind: str, dim: int, data: dict, y, groups, params: str, fold: int = 0) -> dict:
    """O custo de uma célula (12.7), medido à parte da grelha: ajusta o pipeline uma vez no treino do fold
    `fold` com os hiperparâmetros `params` (`"k/métrica/peso"`, os que a grelha escolheu nesse fold) e
    prevê a validação. Sem cache e sem a procura de hiperparâmetros: é o que custa o pipeline em si, o
    que se paga ao ajustar o modelo final (14) e ao classificar uma música (16). Os tempos da grelha
    (`run_cell`) incluem a CV aninhada e dependem do que a cache já tinha."""
    X, eng_blocks, learned_blocks = data[row]
    y = np.asarray(y)
    tr, te = outer_splits(X, y, groups)[fold]
    k, metric, weights = params.split("/")
    pipe = cell_pipeline(row, kind, dim, eng_blocks, learned_blocks).set_params(
        knn__n_neighbors=int(k), knn__metric=metric, knn__weights=weights)
    t0 = time.perf_counter()
    pipe.fit(X.iloc[tr], y[tr])
    t1 = time.perf_counter()
    pipe.predict(X.iloc[te])
    t2 = time.perf_counter()
    red = pipe.named_steps["red"]
    # as colunas que chegam à redução (o L1PathSelector não guarda n_features_in_; o caminho tem uma entrada por coluna)
    n_columns = len(red.entry_) if kind == "selected" else red.n_features_in_
    return {"row": row, "kind": kind, "dim": dim, "fit_s": round(t1 - t0, 2), "predict_s": round(t2 - t1, 3),
            "ms_per_song": round(1000 * (t2 - t1) / len(te), 2), "n_columns": n_columns}

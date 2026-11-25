"""Protocolo de avaliação ÚNICO para todo o projeto (secções 7 e 8).

Uma "condição" = o melhor que um pipeline consegue, com hiperparâmetros escolhidos
DENTRO de cada fold (CV aninhada). Todas as experiências (2 a 5) chamam `evaluate`,
para que as comparações sejam justas. Não criem versões paralelas disto.

Uso:
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import KNeighborsClassifier
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("knn", KNeighborsClassifier())])
    res = evaluate(pipe, X, y, groups=artists, protocol="artist")
    print(res.summary())
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold

from .config import SEED

# Grelha mínima exigida em 7 (k ímpar 1..31, duas distâncias, dois pesos).
# O passo final do pipeline TEM de se chamar "knn".
KNN_GRID = {
    "knn__n_neighbors": list(range(1, 32, 2)),
    "knn__metric": ["euclidean", "manhattan"],
    "knn__weights": ["uniform", "distance"],
}


def make_cv(protocol: str, n_splits: int = 5, seed: int = SEED):
    """'stratified' = por classe; 'artist' = artist-disjoint (todas as músicas de um artista no mesmo fold)."""
    if protocol == "stratified":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if protocol == "artist":
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    raise ValueError(protocol)


@dataclass
class Result:
    f1: list = field(default_factory=list)
    acc: list = field(default_factory=list)
    best_params: list = field(default_factory=list)

    def summary(self) -> dict:
        common = Counter(tuple(sorted(p.items())) for p in self.best_params).most_common(1)[0][0]
        return {
            "macro_f1_mean": float(np.mean(self.f1)),
            "macro_f1_std": float(np.std(self.f1, ddof=1)),
            "acc_mean": float(np.mean(self.acc)),
            "acc_std": float(np.std(self.acc, ddof=1)),
            "params_mais_frequentes": dict(common),
        }


def evaluate(pipeline, X, y, groups=None, protocol: str = "artist",
             grid: dict | None = None, n_splits: int = 5, seed: int = SEED, extra=None) -> Result:
    """CV aninhada: fold externo mede, fold interno (só no treino do externo) escolhe hiperparâmetros.

    Tudo o que é ajustado aos dados (imputer, scaler, encoder, vocabulário, PCA/LDA,
    seleção, SMOTE...) tem de estar DENTRO de `pipeline` para ser reajustado em cada fold.
    Para reamostragem usar imblearn.pipeline.Pipeline em vez do Pipeline do sklearn.

    `extra` (só com `protocol="artist"`; o teto da secção 13): `(X_extra, y_extra, links)`, linhas que
    só podem entrar no TREINO, nunca na validação. `links[j]` é o conjunto dos grupos de dev a que a linha
    extra `j` está ligada (mesmo artista, gravação, canção ou capa). Em cada fold, externo e interno, a linha
    `j` entra no treino só se nenhum desses grupos estiver na validação desse fold. Os folds e as músicas
    em que se mede são os mesmos de sempre, por isso o resultado compara-se com o das outras condições.
    Sem `extra`, o comportamento é exatamente o de antes.
    """
    X = X.reset_index(drop=True) if isinstance(X, (pd.DataFrame, pd.Series)) else np.asarray(X)
    y = np.asarray(y)
    groups = None if groups is None else np.asarray(groups)
    if protocol == "artist" and groups is None:
        raise ValueError("protocol='artist' precisa de groups (artista normalizado)")
    if extra is not None:
        if protocol != "artist":
            raise ValueError("extra só faz sentido com protocol='artist' (as ligações são a grupos de dev)")
        return _evaluate_with_extra(pipeline, X, y, groups, grid, n_splits, seed, extra)

    outer = make_cv(protocol, n_splits, seed)
    res = Result()
    take = (lambda a, i: a.iloc[i]) if isinstance(X, pd.DataFrame) else (lambda a, i: a[i])

    split_groups = groups if protocol == "artist" else None
    for tr, te in outer.split(X, y, split_groups):
        inner = make_cv(protocol, n_splits, seed + 1)
        gs = GridSearchCV(clone(pipeline), grid or KNN_GRID, cv=inner,
                          scoring="f1_macro", n_jobs=-1)
        gs.fit(take(X, tr), y[tr], **({"groups": groups[tr]} if protocol == "artist" else {}))
        pred = gs.predict(take(X, te))
        res.f1.append(f1_score(y[te], pred, average="macro"))
        res.acc.append(accuracy_score(y[te], pred))
        res.best_params.append(gs.best_params_)
    return res


def _eligible(links, valid_groups: set, offset: int) -> np.ndarray:
    """Posições (a partir de `offset`) das linhas extra sem nenhuma ligação a `valid_groups`."""
    return np.array([offset + j for j, link in enumerate(links) if not (link & valid_groups)], dtype=int)


def _evaluate_with_extra(pipeline, X, y, groups, grid, n_splits, seed, extra) -> Result:
    """O `evaluate` com linhas só de treino (ver a docstring de `evaluate`, argumento `extra`)."""
    X_extra, y_extra, links = extra
    links = [frozenset(link) for link in links]
    y_extra = np.asarray(y_extra)
    if len(links) != len(y_extra) or len(X_extra) != len(y_extra):
        raise ValueError("extra: X_extra, y_extra e links têm de ter o mesmo número de linhas")
    if isinstance(X, pd.DataFrame):
        X_extra = pd.DataFrame(X_extra).reset_index(drop=True)
        if list(X_extra.columns) != list(X.columns):
            raise ValueError("extra: X_extra tem de ter as mesmas colunas que X, pela mesma ordem")
        X_all = pd.concat([X, X_extra], ignore_index=True)
        take = lambda a, i: a.iloc[i]
    else:
        X_all = np.concatenate([X, np.asarray(X_extra)])
        take = lambda a, i: a[i]
    y_all = np.concatenate([y, y_extra])
    n = len(y)

    outer = make_cv("artist", n_splits, seed)
    res = Result()
    for tr, te in outer.split(X, y, groups):
        # treino do fold externo = as músicas de dev do treino + as linhas extra sem ligação à validação
        extra_pos = _eligible(links, set(groups[te]), n)
        fit_idx = np.concatenate([tr, extra_pos])
        # CV interna: os mesmos folds que o evaluate sem extra (só nas músicas de dev do treino), e em cada
        # um as linhas extra sem ligação à sua validação, só no treino; posições relativas a fit_idx
        inner = make_cv("artist", n_splits, seed + 1)
        g_tr = groups[tr]
        splits = []
        for itr, ite in inner.split(take(X, tr), y[tr], g_tr):
            keep = _eligible([links[p - n] for p in extra_pos], set(g_tr[ite]), len(tr))
            splits.append((np.concatenate([itr, keep]), ite))
        gs = GridSearchCV(clone(pipeline), grid or KNN_GRID, cv=splits, scoring="f1_macro", n_jobs=-1)
        gs.fit(take(X_all, fit_idx), y_all[fit_idx])
        pred = gs.predict(take(X, te))
        res.f1.append(f1_score(y[te], pred, average="macro"))
        res.acc.append(accuracy_score(y[te], pred))
        res.best_params.append(gs.best_params_)
    return res

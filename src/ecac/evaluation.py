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
    test_idx: list = field(default_factory=list)   # por fold: posições (em X) das músicas de validação
    pred: list = field(default_factory=list)       # por fold: as previsões para essas músicas (recall por classe…)
    train_idx: list = field(default_factory=list)  # por fold, só com keep_models: posições (em X) das músicas de treino
    models: list = field(default_factory=list)     # por fold, só com keep_models: o pipeline ajustado (best_estimator_)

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
             grid: dict | None = None, n_splits: int = 5, seed: int = SEED, extra=None,
             keep_models: bool = False) -> Result:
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

    `keep_models` (para a interpretação da secção 15): guarda em `Result.models` o pipeline ajustado de cada fold
    (com os hiperparâmetros escolhidos no fold interno, reajustado no treino do fold) e em `Result.train_idx` as
    posições das músicas de dev desse treino. Não muda nenhum número: só guarda o que já se calculava.
    **Não se combina com `extra`** (dá `ValueError`): com `extra`, o modelo de cada fold é ajustado também nas
    linhas extra, que não estão em `X`, e quem lesse as vizinhas a partir de `train_idx` (como
    `ecac.interpretation.neighbours`) procurá-las-ia num treino diferente daquele em que o modelo foi ajustado. O
    `extra` só serve o teto da 13, que não chega ao modelo final (regra 6), por isso nenhuma experiência precisa
    das duas coisas (revisão do #72).
    """
    X = X.reset_index(drop=True) if isinstance(X, (pd.DataFrame, pd.Series)) else np.asarray(X)
    y = np.asarray(y)
    groups = None if groups is None else np.asarray(groups)
    if protocol == "artist" and groups is None:
        raise ValueError("protocol='artist' precisa de groups (artista normalizado)")
    if keep_models and extra is not None:
        raise ValueError("keep_models não se combina com extra: o modelo de cada fold seria ajustado também nas "
                         "linhas extra, que train_idx não inclui (ver a docstring)")
    n = len(y)
    if extra is None:
        X_all, y_all, links = X, y, []
    else:
        if protocol != "artist":
            raise ValueError("extra só faz sentido com protocol='artist' (as ligações são a grupos de dev)")
        X_all, y_all, links = _with_extra(X, y, groups, extra)
    take = (lambda a, i: a.iloc[i]) if isinstance(X, pd.DataFrame) else (lambda a, i: a[i])

    outer = make_cv(protocol, n_splits, seed)
    res = Result()
    split_groups = groups if protocol == "artist" else None
    for tr, te in outer.split(X, y, split_groups):
        # treino do fold externo = as músicas de dev do treino + as linhas extra sem ligação à validação
        extra_pos = _eligible(links, set(groups[te]), n) if links else np.array([], dtype=int)
        fit_idx = np.concatenate([tr, extra_pos])
        # CV interna: os folds de sempre, só nas músicas de dev do treino; em cada um, as linhas extra sem
        # ligação à sua validação entram no treino (posições relativas a fit_idx)
        inner = make_cv(protocol, n_splits, seed + 1)
        inner_groups = groups[tr] if protocol == "artist" else None
        splits = []
        for itr, ite in inner.split(take(X, tr), y[tr], inner_groups):
            keep = (_eligible([links[p - n] for p in extra_pos], set(inner_groups[ite]), len(tr))
                    if len(extra_pos) else np.array([], dtype=int))
            splits.append((np.concatenate([itr, keep]), ite))
        gs = GridSearchCV(clone(pipeline), grid or KNN_GRID, cv=splits, scoring="f1_macro", n_jobs=-1)
        gs.fit(take(X_all, fit_idx), y_all[fit_idx])
        pred = gs.predict(take(X, te))
        res.f1.append(f1_score(y[te], pred, average="macro"))
        res.acc.append(accuracy_score(y[te], pred))
        res.best_params.append(gs.best_params_)
        res.test_idx.append(te)
        res.pred.append(pred)
        if keep_models:
            res.train_idx.append(tr)
            res.models.append(gs.best_estimator_)
    return res


def _eligible(links, valid_groups: set, offset: int) -> np.ndarray:
    """Posições (a partir de `offset`) das linhas extra sem nenhuma ligação a `valid_groups`."""
    return np.array([offset + j for j, link in enumerate(links) if not (link & valid_groups)], dtype=int)


def _with_extra(X, y, groups, extra):
    """`(X_all, y_all, links)`: X e y com as linhas extra no fim, e as ligações validadas."""
    X_extra, y_extra, links = extra
    links = [frozenset(link) for link in links]
    y_extra = np.asarray(y_extra)
    if len(links) != len(y_extra) or len(X_extra) != len(y_extra):
        raise ValueError("extra: X_extra, y_extra e links têm de ter o mesmo número de linhas")
    # um rótulo de outro tipo (texto contra número) nunca intersetaria os grupos da validação, e todas as
    # linhas extra entrariam no treino sem erro: a fuga que a regra quer evitar
    unknown = set().union(*links) - set(groups.tolist())
    if unknown:
        raise ValueError(f"extra: {len(unknown)} rótulos dos links não existem em groups (ex.: {sorted(map(repr, unknown))[:3]})")
    if isinstance(X, pd.DataFrame):
        X_extra = pd.DataFrame(X_extra).reset_index(drop=True)
        if list(X_extra.columns) != list(X.columns):
            raise ValueError("extra: X_extra tem de ter as mesmas colunas que X, pela mesma ordem")
        X_all = pd.concat([X, X_extra], ignore_index=True)
    else:
        X_all = np.concatenate([X, np.asarray(X_extra)])
    return X_all, np.concatenate([y, y_extra]), links

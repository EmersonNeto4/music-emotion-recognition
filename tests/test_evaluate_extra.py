"""Testes do protocolo único (`ecac.evaluation.evaluate`): o argumento `extra` (PR #69) e o `keep_models`.

O `evaluate` é o protocolo de todas as experiências (regra 3): uma mudança que alterasse os folds ou os
hiperparâmetros escolhidos mudaria todos os números do projeto em silêncio. Estes testes comparam-no com uma
cópia fixa do ciclo original (`_reference_evaluate`, o `evaluate` do `dev` antes do #69) e verificam a regra
das linhas só de treino.

Precisam dos dados locais (o dataset limpo e `artifacts/features/lyrics_engineered.csv`) e demoram ~1 min.
Correr, na raiz do repositório (igual em Windows e macOS):

    python tests/test_evaluate_extra.py        # ou, se o pytest estiver instalado: python -m pytest tests/
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ecac.config import ARTIFACTS, SEED
from ecac.data import load_cleaned_dataset, split_test
from ecac.evaluation import KNN_GRID, Result, _eligible, evaluate, make_cv
from ecac.lyrics import FEATURES

warnings.filterwarnings("ignore", category=UserWarning)


def _reference_evaluate(pipeline, X, y, groups=None, protocol="artist", n_splits=5, seed=SEED) -> Result:
    """O ciclo do `evaluate` tal como estava no `dev` antes do #69 (cópia fixa, não mexer)."""
    outer = make_cv(protocol, n_splits, seed)
    res = Result()
    split_groups = groups if protocol == "artist" else None
    for tr, te in outer.split(X, y, split_groups):
        inner = make_cv(protocol, n_splits, seed + 1)
        gs = GridSearchCV(clone(pipeline), KNN_GRID, cv=inner, scoring="f1_macro", n_jobs=-1)
        gs.fit(X.iloc[tr], y[tr], **({"groups": groups[tr]} if protocol == "artist" else {}))
        pred = gs.predict(X.iloc[te])
        res.f1.append(f1_score(y[te], pred, average="macro"))
        res.acc.append(accuracy_score(y[te], pred))
        res.best_params.append(gs.best_params_)
    return res


def _data():
    dev = split_test(load_cleaned_dataset())[0].reset_index(drop=True)
    X = (pd.read_csv(ARTIFACTS / "features" / "lyrics_engineered.csv", encoding="utf-8").set_index("Audio_Song")
         .reindex(dev.Audio_Song)[list(FEATURES)].reset_index(drop=True))
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("knn", KNeighborsClassifier())])
    return X, dev.Quadrant.to_numpy(), dev.group.to_numpy(), pipe


def _same(a: Result, b: Result) -> bool:
    return a.f1 == b.f1 and a.acc == b.acc and a.best_params == b.best_params


def test_sem_extra_igual_ao_original_nos_dois_protocolos():
    X, y, groups, pipe = _data()
    for protocol in ("artist", "stratified"):
        assert _same(evaluate(pipe, X, y, groups=groups, protocol=protocol),
                     _reference_evaluate(pipe, X, y, groups=groups, protocol=protocol)), protocol


def test_extra_vazio_igual_a_sem_extra():
    X, y, groups, pipe = _data()
    assert _same(evaluate(pipe, X, y, groups=groups),
                 evaluate(pipe, X, y, groups=groups, extra=(X.iloc[:0], y[:0], [])))


def test_previsoes_guardadas_batem_com_o_score():
    X, y, groups, pipe = _data()
    r = evaluate(pipe, X, y, groups=groups)
    assert sorted(np.concatenate(r.test_idx).tolist()) == list(range(len(y)))   # cada música validada uma vez
    for te, pred, f1 in zip(r.test_idx, r.pred, r.f1):
        assert f1_score(y[te], pred, average="macro") == f1


def test_nenhuma_linha_ligada_a_validacao_entra_no_treino():
    X, y, groups, _ = _data()
    links = [{g} for g in groups]                      # cópias de dev, cada uma ligada ao seu grupo
    n = len(y)
    for tr, te in make_cv("artist").split(X, y, groups):
        pos = _eligible(links, set(groups[te]), n)
        assert not set(groups[pos - n]) & set(groups[te])
        for itr, ite in make_cv("artist", seed=SEED + 1).split(X.iloc[tr], y[tr], groups[tr]):
            inner = _eligible([links[p - n] for p in pos], set(groups[tr][ite]), len(tr))
            assert not set(groups[pos[inner - len(tr)] - n]) & set(groups[tr][ite])


def test_links_com_rotulos_desconhecidos_dao_erro():
    X, y, groups, pipe = _data()
    try:
        evaluate(pipe, X, y, groups=groups, extra=(X.iloc[:3], y[:3], [{str(g)} for g in groups[:3]]))
    except ValueError as e:
        assert "não existem em groups" in str(e)
    else:
        raise AssertionError("links com rótulos de outro tipo deviam dar ValueError")


def test_a_regra_evita_a_fuga():
    """Cópias das músicas de dev como linhas extra: ligadas ao seu grupo, o score fica perto do de sem extra;
    sem ligação, cada música de validação tem a sua cópia no treino e o kNN acerta tudo com k = 1."""
    X, y, groups, pipe = _data()
    base = np.mean(evaluate(pipe, X, y, groups=groups).f1)
    guarded = evaluate(pipe, X, y, groups=groups, extra=(X, y, [{g} for g in groups]))
    leaked = evaluate(pipe, X, y, groups=groups, extra=(X, y, [set()] * len(y)))
    assert abs(np.mean(guarded.f1) - base) < 0.05
    assert np.mean(leaked.f1) > 0.95 and all(p["knn__n_neighbors"] == 1 for p in leaked.best_params)



def test_keep_models_nao_muda_nada_e_guarda_os_modelos_de_cada_fold():
    X, y, groups, pipe = _data()
    plain = evaluate(pipe, X, y, groups=groups)
    kept = evaluate(pipe, X, y, groups=groups, keep_models=True)
    assert _same(plain, kept) and plain.models == [] and plain.train_idx == []
    for tr, te, model, pred in zip(kept.train_idx, kept.test_idx, kept.models, kept.pred):
        assert not set(tr) & set(te) and len(tr) + len(te) == len(y)            # treino e validação do fold
        assert (model.predict(X.iloc[te]) == pred).all()                         # o modelo guardado é o que previu



def test_keep_models_com_extra_da_erro():
    """Com `extra`, o modelo de cada fold é ajustado também nas linhas extra, que `train_idx` não inclui: as vizinhas
    lidas a partir dele viriam de outro treino (revisão do #72). A combinação é recusada antes de ajustar nada."""
    X, y, groups, pipe = _data()
    try:
        evaluate(pipe, X, y, groups=groups, extra=(X.iloc[:3], y[:3], [{g} for g in groups[:3]]), keep_models=True)
    except ValueError as e:
        assert "keep_models" in str(e)
    else:
        raise AssertionError("keep_models com extra devia dar ValueError")

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)

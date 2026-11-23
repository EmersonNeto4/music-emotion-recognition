"""Secção 11: o conjunto de features engenheiradas e os métodos de seleção (filtro, wrapper, embedded).

**O conjunto engenheirado** (decisão #53) é o que a 10 produziu, montado por `engineered_data` +
`engineered_transformer`:

| bloco | colunas | o que aprende (dentro do fold) |
|---|---|---|
| áudio, letras, capas (10.1) | 22 + 22 + 27 | mediana (capas em falta) e padronização |
| metadados numéricos (3, #9) | 4 | `MetadataImputer` e padronização |
| tags `Genres`/`Styles` (10.5, #42) | ~127, 0/1 | o vocabulário (`TagEncoder`); **não se padronizam** |
| conteúdo das letras: TF-IDF → SVD | 22 | vocabulário, IDF e a SVD |

As tags ficam 0/1: padronizada, uma tag presente em 2 % das músicas valeria z ≈ 7 para quem a tem e
dominaria a distância. O TF-IDF entra reduzido: completo (~1400 colunas esparsas) perde para as 22
features das letras, e reduzido por SVD acrescenta-lhes um pouco (#53).

**Os seletores** são transformadores sklearn, para a 12 os voltar a ajustar dentro de cada fold
(11.3, regra 2): `SelectKBest(kruskal_scores, k)` (filtro) e `L1PathSelector(k)` (embedded). O
wrapper (`wrapper_order`) é uma função à parte: só corre na análise da 11.1, porque dentro da
grelha da 12 custaria demasiado (é a resposta à 11.3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectorMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler

from .config import ARTIFACTS, SEED
from .imputation import NUMERIC, TAGS, MetadataImputer, numeric_part
from .lyrics import LyricsText
from .tags import TagEncoder

# Dimensões-alvo da 11 e da 12 (proposta, decisão #54): quatro valores, um deles 3 (o máximo da LDA).
DIMS = (3, 8, 16, 32)

MEDIA_FILES = {"áudio": "audio_engineered.csv", "letras": "lyrics_engineered.csv", "capas": "cover_engineered.csv"}
META_INPUT = NUMERIC + TAGS
TFIDF_DIM = 22                      # tantas como as features engenheiradas das letras
TFIDF_PARAMS = dict(min_df=5, stop_words=None, sublinear_tf=True)   # os do 10b; sem lista de stopwords (decisão 60)


def engineered_data(songs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """`(X, blocos)`: as colunas de entrada do `engineered_transformer`, uma linha por música de `songs`
    (pela mesma ordem, índice reiniciado), e `{domínio: [colunas densas]}`.

    As matrizes da 10.1 vêm de `artifacts/features/` (não aprendem nada). Os metadados entram como
    texto, como o `MetadataImputer` os espera. O texto da letra é pré-calculado (`LyricsText` não aprende
    nada), para o TF-IDF não ler os ficheiros em cada ajuste."""
    songs = songs.reset_index(drop=True)
    parts, blocks = [], {}
    for domain, file in MEDIA_FILES.items():
        m = pd.read_csv(ARTIFACTS / "features" / file, encoding="utf-8").set_index("Audio_Song")
        parts.append(m.reindex(songs.Audio_Song).reset_index(drop=True))
        blocks[domain] = list(m.columns)
    X = pd.concat(parts + [songs[META_INPUT]], axis=1)
    X["lyrics_text"] = LyricsText().transform(songs)
    return X, blocks


def engineered_transformer(blocks: dict) -> ColumnTransformer:
    """O passo que transforma `engineered_data` na matriz engenheirada. Tudo o que aprende fica aqui
    dentro, para ser ajustado só no treino de cada fold."""
    dense = [c for cols in blocks.values() for c in cols]
    return ColumnTransformer([
        ("media", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), dense),
        ("meta", Pipeline([("impute", MetadataImputer()), ("numeric", FunctionTransformer(numeric_part)),
                           ("scale", StandardScaler())]), META_INPUT),
        ("tags", Pipeline([("impute", MetadataImputer()), ("encode", TagEncoder())]), META_INPUT),
        ("tfidf", Pipeline([("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
                            ("svd", TruncatedSVD(TFIDF_DIM, random_state=SEED)),
                            ("scale", StandardScaler())]), "lyrics_text"),
    ])


def feature_names(ct: ColumnTransformer) -> np.ndarray:
    """Nome de cada coluna de saída de um `engineered_transformer` já ajustado."""
    names = []
    for name, step, cols in ct.transformers_:
        if name == "media":
            names += list(cols)
        elif name == "meta":
            names += list(NUMERIC)
        elif name == "tags":
            names += list(step.named_steps["encode"].feature_names_)
        elif name == "tfidf":
            names += [f"tfidf_svd_{i:02d}" for i in range(TFIDF_DIM)]
    return np.array(names, dtype=object)


def feature_blocks(names) -> pd.Series:
    """O bloco de origem de cada coluna (áudio, letras, capas, metadados, tags, conteúdo das letras)."""
    domain_of = {c: d for d, f in MEDIA_FILES.items()
                 for c in pd.read_csv(ARTIFACTS / "features" / f, nrows=0, encoding="utf-8").columns}
    return pd.Series([domain_of.get(n) or ("metadados" if n in NUMERIC else "tags" if "=" in n
                      else "letras (TF-IDF)" if n.startswith("tfidf_svd") else "?") for n in names], index=names)


# ---------------------------------------------------------------------------------------------------
# Filtro: ε² de Kruskal–Wallis, a medida das tabelas "features que mais separam" da 10.1 (notas, 2.3.2.3)

def kruskal_scores(X, y) -> tuple[np.ndarray, np.ndarray]:
    """`score_func` para `SelectKBest`: o ε² e o p-value de Kruskal–Wallis de cada coluna contra a classe.

    Por ranks, por isso os valores extremos não pesam mais do que o seu lugar na ordem. Uma coluna
    constante no treino recebe ε² = 0."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    groups = [y == c for c in np.unique(y)]
    n, k = len(y), len(groups)
    scores, pvalues = np.zeros(X.shape[1]), np.ones(X.shape[1])
    for j in range(X.shape[1]):
        col = X[:, j]
        if np.ptp(col) == 0:
            continue
        H, p = stats.kruskal(*[col[g] for g in groups])
        scores[j], pvalues[j] = (H - k + 1) / (n - k), p
    return scores, pvalues


# ---------------------------------------------------------------------------------------------------
# Embedded: a ordem por que as features entram numa regressão logística com penalização L1

def l1_logistic(C: float) -> LogisticRegression:
    """Regressão logística multinomial com L1. Antes da 1.8 do scikit-learn, `l1_ratio` sem
    `penalty="elasticnet"` era ignorado em silêncio (ficava L2); a 1.8 tornou `penalty` obsoleto."""
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    l1 = {"l1_ratio": 1.0} if (major, minor) >= (1, 8) else {"penalty": "l1"}
    return LogisticRegression(solver="saga", C=C, max_iter=5000, tol=1e-3, random_state=SEED, **l1)


class L1PathSelector(SelectorMixin, BaseEstimator):
    """Seleção embedded: as `k` features que entram primeiro no caminho de regularização L1.

    Com C pequeno (penalização forte) todos os coeficientes são 0; à medida que C cresce, as
    features entram no modelo uma a uma. A ordem de entrada é a importância. Empates (entram no
    mesmo C) desfazem-se pelo |coeficiente| nesse C.

    **Escala robusta** (valores extremos, 11.1): antes da regressão, as colunas contínuas passam a
    quantis em [0, 1] (`QuantileTransformer`), e as binárias (0/1) ficam como estão. Assim os extremos
    não decidem a escala nem têm alavanca sobre os coeficientes, e contínuas e tags ficam na mesma
    escala, que é o que a penalização L1 assume.
    """

    def __init__(self, k: int = 16, Cs=tuple(np.logspace(-3, 1, 25))):
        self.k = k
        self.Cs = Cs

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.binary_ = np.all(np.isin(X, (0.0, 1.0)), axis=0)
        self.quantile_ = QuantileTransformer(n_quantiles=min(1000, len(X)), random_state=SEED)
        if (~self.binary_).any():
            self.quantile_.fit(X[:, ~self.binary_])
        Xr = self._robust(X)
        entry = np.full(X.shape[1], np.inf)
        size = np.zeros(X.shape[1])
        # warm start: cada C parte da solução do anterior. Nos 2048 vetores das capas: 74 s em vez de 331 s,
        # com a mesma ordem nas 16 primeiras (31 das 32), a menos da tolerância de convergência
        model = l1_logistic(min(self.Cs)).set_params(warm_start=True)
        for i, C in enumerate(sorted(self.Cs)):
            w = np.abs(model.set_params(C=C).fit(Xr, y).coef_).sum(axis=0)
            new = (w > 0) & np.isinf(entry)
            entry[new], size[new] = i, w[new]
            if np.isfinite(entry).all():
                break
        self.entry_ = entry
        # ordem: quem entra primeiro; no mesmo C, maior |coef|; as que nunca entram ficam no fim
        self.ranking_ = np.lexsort((-size, entry))
        return self

    def _robust(self, X):
        X = X.copy()
        if (~self.binary_).any():
            X[:, ~self.binary_] = self.quantile_.transform(X[:, ~self.binary_])
        return X

    def _get_support_mask(self):
        mask = np.zeros(len(self.entry_), dtype=bool)
        mask[self.ranking_[: self.k]] = True
        return mask


# ---------------------------------------------------------------------------------------------------
# Wrapper: seleção sequencial para a frente com o próprio kNN

def wrapper_order(X, y, splits, knn, k: int, n_jobs: int = -1) -> tuple[list, list]:
    """Seleção sequencial para a frente (*forward*): começa vazia e junta, em cada passo, a feature que
    mais sobe o macro F1 do `knn` na validação cruzada `splits` (folds artist-disjoint, já calculados).

    Devolve `(ordem, score)`: os índices das colunas pela ordem em que entraram, e o macro F1 médio
    depois de cada entrada. Implementada à mão (em vez do `SequentialFeatureSelector`) para guardar a
    ordem e a curva, que são a evidência da 11.1 e do custo da 11.3."""
    from joblib import Parallel, delayed
    from sklearn.base import clone
    from sklearn.metrics import f1_score

    X, y = np.asarray(X, dtype=float), np.asarray(y)

    def cv_f1(cols):
        f1 = []
        for tr, te in splits:
            m = clone(knn).fit(X[np.ix_(tr, cols)], y[tr])
            f1.append(f1_score(y[te], m.predict(X[np.ix_(te, cols)]), average="macro"))
        return float(np.mean(f1))

    chosen, curve = [], []
    left = list(range(X.shape[1]))
    for _ in range(k):
        scores = Parallel(n_jobs=n_jobs)(delayed(cv_f1)(chosen + [j]) for j in left)
        best = int(np.argmax(scores))                  # empate: a primeira coluna (ordem fixa)
        chosen.append(left.pop(best))
        curve.append(scores[best])
    return chosen, curve

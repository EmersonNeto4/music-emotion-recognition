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

**As outras linhas da 12** (11.4): `learned_data` + `learned_transformer` (os vetores pré-treinados
dos três domínios, 4480 colunas) e `both_data` + `both_transformer` (as engenheiradas ao lado das
aprendidas). Cada domínio é padronizado e recebe um peso fixo na distância (`EqualWeight`, decisão #58):
nas aprendidas, o mesmo em cada domínio; em "both", metade para cada família (as engenheiradas e as
aprendidas), e a metade das aprendidas repartida pelos três domínios. **As colunas da 12** saem de
`reducer(kind, dim)`: o embedded, o PCA ou a LDA com *shrinkage* (`lda`, decisão #59; no máximo 3
dimensões). O transformador de cada célula sai de `representation_transformer(row, kind, ...)`: nas
células "selected" não há peso por bloco (#58), porque as poucas colunas escolhidas devem pesar o mesmo
cada uma, e não consoante o tamanho do domínio de onde vêm.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectorMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler

from .config import ARTIFACTS, SEED
from .imputation import NUMERIC, TAGS, MetadataImputer, numeric_part
from .lyrics import LyricsText
from .pretrained import load_learned
from .tags import TagEncoder

# Dimensões-alvo da 11 e da 12 (proposta, decisão #54): quatro valores, um deles 3 (o máximo da LDA).
DIMS = (3, 8, 16, 32)

MEDIA_FILES = {"áudio": "audio_engineered.csv", "letras": "lyrics_engineered.csv", "capas": "cover_engineered.csv"}
META_INPUT = NUMERIC + TAGS
TFIDF_DIM = 22                      # tantas como as features engenheiradas das letras
TFIDF_PARAMS = dict(min_df=5, stop_words=None, sublinear_tf=True)   # os do 10b; sem lista de stopwords (decisão 60)
LEARNED = ("audio", "lyrics", "covers")   # os vetores da linha "learned" (as tags AudioSet do PANNs ficam de fora)


def engineered_data(songs: pd.DataFrame, media: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """`(X, blocos)`: as colunas de entrada do `engineered_transformer`, uma linha por música de `songs`
    (pela mesma ordem, índice reiniciado), e `{domínio: [colunas densas]}`.

    As matrizes da 10.1 vêm de `artifacts/features/` (não aprendem nada). Os metadados entram como
    texto, como o `MetadataImputer` os espera. O texto da letra é pré-calculado (`LyricsText` não aprende
    nada), para o TF-IDF não ler os ficheiros em cada ajuste.

    `media` (opcional): `{domínio: matriz da 10.1 indexada por Audio_Song}` a usar em vez dos ficheiros de
    `artifacts/features/`, com as mesmas colunas (as músicas repostas do teto da 13, `ecac.balancing`)."""
    songs = songs.reset_index(drop=True)
    parts, blocks = [], {}
    for domain, file in MEDIA_FILES.items():
        m = (media[domain] if media and domain in media
             else pd.read_csv(ARTIFACTS / "features" / file, encoding="utf-8").set_index("Audio_Song"))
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


def learned_data(songs: pd.DataFrame, domains=LEARNED) -> tuple[pd.DataFrame, dict]:
    """`(X, blocos)`: os vetores pré-treinados (10.2) de `domains`, lado a lado, uma linha por música de
    `songs` (pela mesma ordem, índice reiniciado), e `{domínio: [colunas]}`. As colunas levam o prefixo do
    domínio (`audio_0`, `lyrics_0`, …). Uma música sem capa fica com o bloco das capas em NA."""
    parts, blocks = [], {}
    for domain in domains:
        m = load_learned(domain, songs).add_prefix(f"{domain}_").reset_index(drop=True)
        parts.append(m)
        blocks[domain] = list(m.columns)
    return pd.concat(parts, axis=1), blocks


class EqualWeight(TransformerMixin, BaseEstimator):
    """Multiplica o bloco inteiro por uma constante, ajustada no treino, para que a soma das variâncias das
    suas colunas seja `share` (por omissão 1). Postos lado a lado, blocos com o mesmo `share` pesam o mesmo
    na distância euclidiana do kNN, tenham 384 colunas ou 2048 (decisão #58; notas, 13.8: "the block with
    the larger numbers" domina). As colunas constantes não contam, porque têm variância 0."""

    def __init__(self, share: float = 1.0):
        self.share = share

    def fit(self, X, y=None):
        total = float(np.asarray(X, dtype=float).var(axis=0).sum())
        self.scale_ = np.sqrt(self.share / total) if total > 0 else 1.0
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) * self.scale_


def _learned_branch(weight: bool, share: float = 1.0) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    return Pipeline(steps + ([("weight", EqualWeight(share))] if weight else []))


def learned_transformer(blocks: dict, weight: bool = True) -> ColumnTransformer:
    """O passo que transforma `learned_data` na matriz aprendida: em cada domínio, mediana do treino nas
    linhas em falta (músicas sem capa), padronização e, com `weight`, o mesmo peso por domínio (#58)."""
    return ColumnTransformer([(d, _learned_branch(weight), cols) for d, cols in blocks.items()])


BOTH_WEIGHTS = ("family", "domain", None)


def both_transformer(eng_blocks: dict, learned_blocks: dict, weight: str | None = "family") -> ColumnTransformer:
    """A linha "both" da 12: o conjunto engenheirado (um bloco) ao lado dos vetores aprendidos (um bloco
    por domínio). `weight`:

    - `"family"` (#58): metade da distância para cada família, as engenheiradas e as aprendidas; cada um
      dos três domínios aprendidos fica com 1/6;
    - `"domain"`: os quatro blocos pesam o mesmo, e as aprendidas ficam com 3/4;
    - `None`: cada coluna padronizada vale o mesmo, e as ~4480 colunas aprendidas abafam as ~220
      engenheiradas."""
    if weight not in BOTH_WEIGHTS:
        raise ValueError(f"weight tem de ser um de {BOTH_WEIGHTS}")
    eng_cols = [c for cols in eng_blocks.values() for c in cols] + META_INPUT + ["lyrics_text"]
    eng_steps = [("eng", engineered_transformer(eng_blocks))] + ([("weight", EqualWeight())] if weight else [])
    share = 1.0 / len(learned_blocks) if weight == "family" else 1.0
    return ColumnTransformer([("engineered", Pipeline(eng_steps), eng_cols)] +
                             [(d, _learned_branch(weight is not None, share), cols)
                              for d, cols in learned_blocks.items()])


ROWS = ("engineered", "learned", "both")


def representation_transformer(row: str, kind: str, eng_blocks: dict | None = None,
                               learned_blocks: dict | None = None):
    """O passo de representação de uma célula da 12 (linha `row` × redução `kind`).

    O peso por bloco (#58) só entra antes do PCA e da LDA, que combinam todas as colunas e onde o tamanho de
    cada domínio pesaria. Nas células `"selected"`, cada coluna fica padronizada sozinha: o embedded escolhe
    as mesmas colunas com e sem peso (ordena-as depois de as passar a quantis), mas com peso uma coluna das
    letras valeria ~2,3× uma das capas na distância (√(2048/384)) só por vir de um domínio mais pequeno."""
    if row not in ROWS:
        raise ValueError(f"linha desconhecida: {row}")
    weighted = kind != "selected"
    if row == "engineered":
        return engineered_transformer(eng_blocks)
    if row == "learned":
        return learned_transformer(learned_blocks, weight=weighted)
    return both_transformer(eng_blocks, learned_blocks, weight="family" if weighted else None)


def both_data(songs: pd.DataFrame, media: dict | None = None) -> tuple[pd.DataFrame, dict, dict]:
    """`(X, blocos engenheirados, blocos aprendidos)` para o `both_transformer` (`media`: ver `engineered_data`)."""
    Xe, eng_blocks = engineered_data(songs, media)
    Xl, learned_blocks = learned_data(songs)
    return pd.concat([Xe, Xl], axis=1), eng_blocks, learned_blocks


# ---------------------------------------------------------------------------------------------------
# Transformação (11.4): PCA e LDA

def lda(n_components: int = 3) -> LinearDiscriminantAnalysis:
    """LDA como redução (notas, 10.7), com covariância por *shrinkage* de Ledoit–Wolf (decisão #59).
    Com 4 classes dá no máximo 3 direções. Nas aprendidas há mais colunas do que músicas de treino, e a
    covariância dentro das classes estimada sem regularizar é singular: a LDA separa na perfeição as
    músicas em que foi ajustada e mal as outras (11.4)."""
    return LinearDiscriminantAnalysis(n_components=n_components, solver="eigen", shrinkage="auto")


def reducer(kind: str, dim: int, memory=None):
    """O passo de redução de uma célula da 12: `"selected"` (o embedded, #56), `"pca"` ou `"lda"`.
    A LDA não passa de 3 (C − 1 com quatro classes). Vai a seguir a `representation_transformer(row, kind)`.
    `memory` só serve ao embedded: o caminho L1 é calculado uma vez e partilhado pelas dimensões."""
    if kind == "selected":
        return L1PathSelector(k=dim, memory=memory)
    if kind == "pca":
        # SVD completo: exato, e as componentes de 3, 8 e 16 são as primeiras das de 32 (o aleatorizado,
        # que o scikit-learn escolheria nestas dimensões, é aproximado)
        return PCA(n_components=dim, svd_solver="full")
    if kind == "lda":
        if dim > 3:
            raise ValueError("a LDA com 4 classes dá no máximo 3 dimensões")
        return lda(dim)
    raise ValueError(f"redução desconhecida: {kind}")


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
# Cache dos passos do pipeline, segura com processos em paralelo no Windows

class SafeMemory:
    """Para o `memory=` de um `Pipeline`: a cache do joblib numa pasta, mas tolerante a acessos simultâneos.

    Dentro do `GridSearchCV` (n_jobs=-1), vários processos ajustam o mesmo passo no mesmo fold ao mesmo
    tempo. No Windows, um pode tentar ler o `output.pkl` que outro ainda está a escrever, e o joblib
    levanta `PermissionError` (aconteceu no notebook 11). Aqui, uma leitura/escrita falhada espera e
    tenta de novo; à quinta, calcula o passo sem cache. O resultado é sempre o mesmo, só o tempo muda."""

    def __init__(self, location):
        self.location = str(location)

    def cache(self, func, **kwargs):
        from joblib import Memory
        return _RetryCached(Memory(self.location, verbose=0).cache(func, **kwargs), func)


class _RetryCached:
    def __init__(self, cached, func):
        self.cached, self.func = cached, func

    def __call__(self, *args, **kwargs):
        import pickle
        import time
        for attempt in range(5):
            try:
                return self.cached(*args, **kwargs)
            except (PermissionError, EOFError, pickle.UnpicklingError):
                time.sleep(0.2 * (attempt + 1))
        return self.func(*args, **kwargs)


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


def l1_path_order(X, y, Cs) -> tuple[np.ndarray, np.ndarray]:
    """O caminho de regularização L1 de `L1PathSelector`: `(entrada, ordem)`. `entrada[j]` é o índice
    do primeiro C (por ordem crescente) em que a coluna j tem coeficiente diferente de 0 (`inf` se nunca
    entra); `ordem` são as colunas da primeira a entrar para a última.

    Não depende de quantas colunas se vão guardar: é por isso que é uma função à parte, que a cache de
    `L1PathSelector(memory=...)` calcula uma vez e serve às quatro dimensões da 12 (12.7)."""
    X = np.asarray(X, dtype=float)
    binary = np.all(np.isin(X, (0.0, 1.0)), axis=0)
    if (~binary).any():
        quantile = QuantileTransformer(n_quantiles=min(1000, len(X)), random_state=SEED)
        X = X.copy()
        X[:, ~binary] = quantile.fit_transform(X[:, ~binary])
    entry = np.full(X.shape[1], np.inf)
    size = np.zeros(X.shape[1])
    # warm start: cada C parte da solução do anterior. Nos 2048 vetores das capas: 74 s em vez de 331 s,
    # com a mesma ordem nas 16 primeiras (31 das 32), a menos da tolerância de convergência
    model = l1_logistic(min(Cs)).set_params(warm_start=True)
    for i, C in enumerate(sorted(Cs)):
        w = np.abs(model.set_params(C=C).fit(X, y).coef_).sum(axis=0)
        new = (w > 0) & np.isinf(entry)
        entry[new], size[new] = i, w[new]
        if np.isfinite(entry).all():
            break
    # ordem: quem entra primeiro; no mesmo C, maior |coef|; as que nunca entram ficam no fim
    return entry, np.lexsort((-size, entry))


class L1PathSelector(SelectorMixin, BaseEstimator):
    """Seleção embedded: as `k` features que entram primeiro no caminho de regularização L1.

    Com C pequeno (penalização forte) todos os coeficientes são 0; à medida que C cresce, as
    features entram no modelo uma a uma. A ordem de entrada é a importância. Empates (entram no
    mesmo C) desfazem-se pelo |coeficiente| nesse C.

    **Escala robusta** (valores extremos, 11.1): antes da regressão, as colunas contínuas passam a
    quantis em [0, 1] (`QuantileTransformer`), e as binárias (0/1) ficam como estão. Assim os extremos
    não decidem a escala nem têm alavanca sobre os coeficientes, e contínuas e tags ficam na mesma
    escala, que é o que a penalização L1 assume.

    **`memory`** (uma pasta, ou um objeto com `.cache`, como `SafeMemory`): guarda o caminho
    (`l1_path_order`) em disco, pela matriz e pelos `Cs`, e não pelo `k`. A cache do `Pipeline` distingue
    os passos pelos parâmetros, e sem isto cada dimensão da 12 voltaria a calcular o mesmo caminho.
    """

    def __init__(self, k: int = 16, Cs=tuple(np.logspace(-3, 1, 25)), memory=None):
        self.k = k
        self.Cs = Cs
        self.memory = memory

    def fit(self, X, y):
        order = l1_path_order
        if self.memory is not None:
            mem = SafeMemory(self.memory) if isinstance(self.memory, (str, Path)) else self.memory
            order = mem.cache(l1_path_order)
        self.entry_, self.ranking_ = order(np.asarray(X, dtype=float), np.asarray(y), tuple(self.Cs))
        return self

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

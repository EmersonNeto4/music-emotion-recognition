"""Detetores de outliers de 4.4, partilhados entre `05_outliers_media.ipynb` (onde foram
escolhidos) e `07_cleaning_eval.ipynb` (onde são avaliados contra o `truth/`, secção 6).

São os critérios do notebook 05 (Martim), com os mesmos parâmetros: z-score (3), z-score
modificado de Iglewicz & Hoaglin (3,5) e cercas de Tukey (1,5·IQR) por coluna (notas, 4.2.1);
DBSCAN (`eps` 0,6, `min_samples` 6) no espaço `SPACE` padronizado (decisões #28, #33).

Média, desvio, mediana, MAD, quartis e padronização **aprendem-se dos dados**: passar só dev.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .cleaning import parse_year

SPACE = ["Duration", "Year", "ActualYear"]   # espaço multivariado de 4.4.2 (decisão #28)
EPS = 0.6
MIN_SAMPLES = 2 * len(SPACE)                  # regra prática: 2 × nº de dimensões


def numeric_view(df: pd.DataFrame) -> pd.DataFrame:
    """As quatro colunas numéricas de 4.4 como números (o ano das datas; texto ilegível → NA).

    Recebe o metadata como texto. Em 4.4 recebe-o já reparado (`fix_errors`); para ver o que
    os critérios apanhariam antes da limpeza (4.4.6, 6.1), passar `sentinels_to_na(df)`.
    """
    return pd.DataFrame({
        "Duration": pd.to_numeric(df.Duration, errors="coerce"),
        "Year": parse_year(df.Year),
        "LowestYear": parse_year(df.LowestYear),
        "ActualYear": pd.to_numeric(df.ActualYear, errors="coerce"),
    }, index=df.index)


def z_score(s: pd.Series) -> pd.Series:
    """|x − média| / desvio. Ponto de rutura zero (notas, 4.2.1)."""
    return (s - s.mean()).abs() / s.std()


def modified_z(s: pd.Series) -> pd.Series:
    """|x − mediana| / (1,4826·MAD) (Iglewicz & Hoaglin; notas, 4.2.1). MAD = 0 → tudo 0."""
    dev = (s - s.median()).abs()
    mad = dev.median()
    return dev / (1.4826 * mad) if mad else pd.Series(0.0, index=s.index)


def tukey_score(s: pd.Series) -> pd.Series:
    """Distância à cerca mais próxima em unidades de IQR: > 1,5 ⇔ fora das cercas de Tukey."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return np.maximum(q1 - s, s - q3) / iqr


# {critério: (pontuação, limiar)}; assinalado ⇔ pontuação > limiar (o ponto de operação de 4.4.1)
CRITERIA = {"z-score": (z_score, 3.0), "z mod. (MAD)": (modified_z, 3.5), "Tukey": (tukey_score, 1.5)}


def univariate_scores(num: pd.DataFrame, criterion: str) -> pd.DataFrame:
    """Pontuação de `criterion` por célula, calculada só sobre os valores observados (NA → NA)."""
    score, _ = CRITERIA[criterion]
    return num.apply(lambda s: score(s.dropna()).reindex(s.index))


def univariate_flags(num: pd.DataFrame) -> dict:
    """{critério: DataFrame booleano célula a célula}, como `flags` em 4.4.1. NA nunca é outlier."""
    out = {}
    for name, (_, limit) in CRITERIA.items():
        out[name] = univariate_scores(num, name).gt(limit).fillna(False).astype(bool)
    return out


def dbscan_labels(num: pd.DataFrame, eps: float = EPS) -> pd.Series:
    """Rótulos do DBSCAN (4.4.2) nas linhas completas em `SPACE` (−1 = ruído); as outras ficam NA.

    Com `eps` = 0,40 o cluster 1 é o grupo antigo de 4.4.3 (43 músicas de 1955–1977 em dev).
    """
    full = num[SPACE].dropna()
    X = StandardScaler().fit_transform(full)
    labels = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit(X).labels_
    return pd.Series(labels, index=full.index).reindex(num.index)


def dbscan_noise(num: pd.DataFrame, eps: float = EPS) -> pd.Series:
    """Ruído do DBSCAN (4.4.2) nas linhas completas em `SPACE`; as outras ficam False (invisíveis)."""
    return dbscan_labels(num, eps).eq(-1)


def kdistance(num: pd.DataFrame) -> pd.Series:
    """Distância ao `MIN_SAMPLES`º vizinho no espaço padronizado: a pontuação contínua por trás do
    `eps` do DBSCAN (o ponto é núcleo ⇔ kdistance ≤ eps). Linhas incompletas → NA.

    Conta o próprio ponto como vizinho, como `NearestNeighbors` em 4.4.2.
    """
    full = num[SPACE].dropna()
    X = StandardScaler().fit_transform(full)
    dist, _ = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X).kneighbors(X)
    return pd.Series(dist[:, -1], index=full.index).reindex(num.index)

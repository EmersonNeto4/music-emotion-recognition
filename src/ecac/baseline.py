"""Pipeline de base (enunciado, 7.1) e as suas entradas. Partilhado com a secção 9 (passo "raw").

7.1 pede "the numeric columns of metadata.csv as read, median imputation, no scaling, kNN, five-fold
cross-validation stratified by class, on the 914 songs outside the test partition". Sobre os dados
**danificados**: nenhuma regra de 4.1–4.5 se aplica aqui, a limpeza entra só na Exp. 2.

Colunas (decisão #45): as 4 medições numéricas que ficam como features (#9). `Duration` e `ActualYear`
estão escritas como números; `Year` e `LowestYear` estão escritas como **datas** (`DD/MM/YYYY`,
`YYYY-??-??`), e delas lê-se só o ano (`parse_year`), sem corrigir nada. Sentinelas (−1, 0, 9999),
minutos, milissegundos e anos impossíveis ficam como estão; o que não se lê como número fica NA e é
imputado pela mediana, dentro do fold.
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .cleaning import parse_year
from .config import ARTIFACTS
from .data import load_metadata, split_test
from .duplicates import build_groups, cover_md5

RAW_NUMERIC = ["Duration", "Year", "LowestYear", "ActualYear"]
_DATE_COLUMNS = ["Year", "LowestYear"]


def load_raw_dev() -> pd.DataFrame:
    """As 914 músicas de dev tal como estão: só saem as 18 linhas repetidas por inteiro (decisão #10).

    Nenhuma outra regra de 4.1 se aplica (versões de músicas de teste e gravações repetidas ficam:
    retirá-las é limpeza, e a limpeza é o passo seguinte da Exp. 2). Tudo como texto, como
    `load_metadata`.
    """
    dev, _ = split_test(load_metadata())
    return dev.drop_duplicates().reset_index(drop=True)


def raw_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """As 4 colunas de `RAW_NUMERIC` como números, sem nenhuma regra de limpeza.

    `Duration`/`ActualYear`: `pd.to_numeric`; vazio ou ilegível (`195?`) → NA.
    `Year`/`LowestYear`: o ano da data (`parse_year`); vazio ou ano com `?` → NA.
    """
    out = pd.DataFrame(index=df.index)
    for c in RAW_NUMERIC:
        s = df[c].astype(str).str.strip()
        out[c] = parse_year(s) if c in _DATE_COLUMNS else pd.to_numeric(s, errors="coerce")
    return out


def baseline_pipeline(k: int = 5) -> Pipeline:
    """Imputação pela mediana (ajustada no fold) e kNN, sem escala (7.1). O passo final chama-se
    "knn", como `ecac.evaluation.KNN_GRID` exige."""
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("knn", KNeighborsClassifier(n_neighbors=k))])


def raw_groups(df: pd.DataFrame) -> pd.Series:
    """Grupo da CV artist-disjoint para as músicas de `df` (dev cru), com a definição de 4.1/4.5:
    artista ∪ gravação ∪ canção ∪ capa (decisões #16, #31, #37), via `build_groups`.

    O `group` de `metadata_dedup.csv` só existe para as 896 músicas que ficam depois de 4.1; aqui
    aplica-se a mesma regra às 914. Os pares vêm de `artifacts/duplicate_pairs.csv`
    (`notebooks/03_duplicates.ipynb`); só contam os pares com as duas músicas em `df`.
    Devolve uma Series alinhada com `df.index`.
    """
    path = ARTIFACTS / "duplicate_pairs.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe: correr notebooks/03_duplicates.ipynb")
    pairs = pd.read_csv(path, dtype={"Audio_Song_a": str, "Audio_Song_b": str})
    ids = set(df.Audio_Song)
    pairs = pairs[pairs.Audio_Song_a.isin(ids) & pairs.Audio_Song_b.isin(ids)]
    group = build_groups(df, pairs, covers=cover_md5(df.Audio_Song))
    return df.Audio_Song.map(group).rename("group")

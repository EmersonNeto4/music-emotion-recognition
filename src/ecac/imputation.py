"""Imputação dos metadados (4.2.2): um método por coluna, escolhido pelo mecanismo de falta (4.2.1).

`MetadataImputer` é um transformador do scikit-learn. O que aprende (medianas, mapa estilo → género)
aprende-o no `fit`, que dentro de `ecac.evaluation.evaluate` só vê o treino de cada fold. Nunca
ajustar fora do pipeline (regra 2). Antes de imputar aplicam-se as regras de 4.3
(`ecac.cleaning.fix_errors`): os erros reparam-se ou passam a em falta, e só depois se imputam.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .cleaning import fix_errors, parse_year

DATES = ["Year", "LowestYear", "ActualYear"]
NUMERIC = DATES + ["Duration"]
TAGS = ["Genres", "GenreWeights", "Styles", "StyleWeights"]


def split_tags(s: pd.Series) -> pd.Series:
    """Lista de tags por linha; NA → lista vazia."""
    return s.fillna("").str.split(",").apply(lambda items: [t.strip() for t in items if t.strip()])


def fill_dates(X: pd.DataFrame) -> pd.DataFrame:
    """Regra (não aprende nada): uma data em falta herda o ano das outras.

    Em dev o ano de `Year` é o de `ActualYear` em 92 % das músicas. `LowestYear` é a primeira
    edição, por isso herda o menor dos dois.
    """
    X = X.copy()
    X["ActualYear"] = X.ActualYear.fillna(X.Year)
    X["Year"] = X.Year.fillna(X.ActualYear)
    X["LowestYear"] = X.LowestYear.fillna(X[["Year", "ActualYear"]].min(axis=1))
    return X


def numeric_part(X: pd.DataFrame) -> pd.DataFrame:
    """As colunas numéricas (`NUMERIC`) da saída do `MetadataImputer`, para um `FunctionTransformer`.

    Uma função com nome, e não uma `lambda`, para o pipeline poder ser guardado em ficheiro (16).
    """
    return X[NUMERIC]


class MetadataImputer(BaseEstimator, TransformerMixin):
    """Imputa as 8 colunas de metadados que ficam como features (decisão #9).

    Recebe o metadata como texto (`load_clean_metadata`). Devolve as datas e a `Duration` como
    números sem NA e as colunas de tags como listas (codificadas em 10.5).
    - datas: regra entre irmãs (`fill_dates`); as que não têm nenhuma data → mediana do treino;
    - `Duration`: mediana do treino (o ano quase não a prevê: Spearman 0,19 em dev);
    - `Genres`: o género mais frequente dos seus `Styles`, aprendido no treino; sem `Styles` → vazio;
    - `Styles` e os pesos: não se imputam (lista vazia). Não há coluna irmã que os revele.
    """

    def fit(self, X, y=None):
        X = self._prepare(X)
        self.medians_ = X[NUMERIC].median()
        pairs = X[["Styles", "Genres"]].explode("Styles").explode("Genres").dropna()
        counts = pairs.value_counts().rename("n").reset_index()
        # Empates resolvidos pela ordem alfabética, para o resultado não depender da ordem das linhas
        counts = counts.sort_values(["Styles", "n", "Genres"], ascending=[True, False, True])
        self.style_to_genre_ = counts.drop_duplicates("Styles").set_index("Styles").Genres
        return self

    def transform(self, X):
        X = self._prepare(X)
        X[NUMERIC] = X[NUMERIC].fillna(self.medians_)
        X["Genres"] = [genres or self._guess_genre(styles) for genres, styles in zip(X.Genres, X.Styles)]
        return X

    def _guess_genre(self, styles: list) -> list:
        votes = self.style_to_genre_.reindex(styles).dropna().value_counts()
        return [sorted(votes[votes == votes.max()].index)[0]] if len(votes) else []

    @staticmethod
    def _prepare(X: pd.DataFrame) -> pd.DataFrame:
        """Regras sem ajuste: sentinelas e erros (4.3), ano das datas, números, datas entre irmãs, listas."""
        X = fix_errors(X)[NUMERIC + TAGS]
        out = pd.DataFrame({"Year": parse_year(X.Year), "LowestYear": parse_year(X.LowestYear),
                            "ActualYear": pd.to_numeric(X.ActualYear, errors="coerce"),
                            "Duration": pd.to_numeric(X.Duration, errors="coerce")}, index=X.index)
        out = fill_dates(out)
        for c in TAGS:
            out[c] = split_tags(X[c])
        return out

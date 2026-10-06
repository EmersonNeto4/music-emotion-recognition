"""Leitura das tabelas e separação da partição de teste (enunciado, secção 1).

A separação é a PRIMEIRA coisa a fazer. Nada é ajustado nas músicas de teste:
nem scaler, nem imputação, nem vocabulário, nem seleção, nem hiperparâmetros.
"""
import pandas as pd

from .config import ECAC


def load_metadata(path=None) -> pd.DataFrame:
    """metadata.csv tal como está (com os defeitos). Não limpa nada."""
    return pd.read_csv(path or ECAC / "metadata.csv", dtype={"AllMusic Id": str})


def load_av(path=None) -> pd.DataFrame:
    """Valência/arousal: são o ALVO em forma contínua, nunca uma entrada."""
    return pd.read_csv(path or ECAC / "av_values.csv")


def test_ids(path=None) -> set:
    return set(pd.read_csv(path or ECAC / "test_songs.csv")["Audio_Song"])


def split_test(df: pd.DataFrame, id_col: str = "Audio_Song"):
    """Devolve (dev, test). dev = as ~914 músicas onde tudo é ajustado."""
    ids = test_ids()
    is_test = df[id_col].isin(ids)
    return df.loc[~is_test].copy(), df.loc[is_test].copy()

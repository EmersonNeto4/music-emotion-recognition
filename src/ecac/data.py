"""Leitura das tabelas e separação da partição de teste (enunciado, secção 1).

A separação é a PRIMEIRA coisa a fazer. Nada é ajustado nas músicas de teste:
nem scaler, nem imputação, nem vocabulário, nem seleção, nem hiperparâmetros.
"""
import pandas as pd

from .config import ARTIFACTS, ECAC


def load_metadata(path=None) -> pd.DataFrame:
    """metadata.csv tal como está (com os defeitos), tudo como texto. Não limpa nada.

    O ficheiro está alinhado em colunas: os campos levam espaços à direita e o separador
    é ", ". Sem `skipinitialspace` o pandas não reconhece as aspas das listas de tags
    (há um espaço antes delas) e parte-as nas vírgulas.

    Só se tira esse padding (rstrip em cada célula e nos nomes das colunas). Não se
    convertem tipos nem se interpretam vazios como NA: sentinelas, datas em formato
    errado e células vazias ficam visíveis para 2.1, 3 e 4.3. Custo: um espaço no fim
    de um valor que fosse ele próprio um defeito não se distingue do padding.
    """
    df = pd.read_csv(path or ECAC / "metadata.csv", skipinitialspace=True,
                     dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()
    return df.apply(lambda col: col.str.rstrip())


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


def load_clean_metadata(path=None) -> pd.DataFrame:
    """Metadados depois de 4.1: sem duplicados, com `group` (grupo da CV artist-disjoint).

    Lê `artifacts/metadata_dedup.csv`, escrito por `notebooks/03_duplicates.ipynb`. Tudo como
    texto, como em `load_metadata`; só `group` é inteiro. Contém dev **e** teste: separar com
    `split_test` antes de qualquer análise.
    """
    path = path or ARTIFACTS / "metadata_dedup.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe: correr notebooks/03_duplicates.ipynb")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df.assign(group=df.group.astype(int))

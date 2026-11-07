"""Leitura das tabelas e separação da partição de teste (enunciado, secção 1).

A separação é a PRIMEIRA coisa a fazer. Nada é ajustado nas músicas de teste:
nem scaler, nem imputação, nem vocabulário, nem seleção, nem hiperparâmetros.
"""
import pandas as pd

from .config import ARTIFACTS, ECAC


def load_metadata(path=None) -> pd.DataFrame:
    """metadata.csv tal como está (com os defeitos), tudo como texto. Não limpa nada.

    Não se convertem tipos, não se interpretam vazios como NA e não se tiram espaços:
    sentinelas, datas em formato errado, células vazias e espaços a mais nas pontas
    (há-os em `Artist` e `Title`) ficam visíveis para 2.1, 3, 4.1.5 e 4.3.
    """
    return pd.read_csv(path or ECAC / "metadata.csv", dtype=str, keep_default_na=False)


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


def load_cleaned_dataset(imputed: bool = False, path=None) -> pd.DataFrame:
    """O dataset limpo de 4.6: decisões de 4.1 a 4.5 aplicadas a dev e ao teste, com as mesmas regras.

    - `imputed=False` (`artifacts/metadata_clean.csv`): regras aplicadas, valores em falta mantidos
      (célula vazia). **É este que as experiências usam**, com `ecac.imputation.MetadataImputer`
      dentro do pipeline, reajustado em cada fold (regra 2). Tudo como texto, como `load_metadata`.
    - `imputed=True` (`artifacts/metadata_clean_imputed.csv`): o imputer ajustado nas músicas de dev
      e aplicado a dev e ao teste (4.6.1). Datas e `Duration` como números; tags como texto.
      Não usar dentro de uma CV: as músicas de validação teriam entrado nas medianas.

    Escritos por `notebooks/06_clean_dataset.ipynb`. Contêm dev **e** teste: separar com `split_test`.
    """
    from .imputation import NUMERIC
    name = "metadata_clean_imputed.csv" if imputed else "metadata_clean.csv"
    path = path or ARTIFACTS / name
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe: correr notebooks/06_clean_dataset.ipynb")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df.assign(group=df.group.astype(int))
    return df.astype({c: float for c in NUMERIC}) if imputed else df

"""Regras de limpeza dos metadados (secções 4.2 e 4.3).

Só regras fixas: nada aqui é ajustado aos dados. Por isso aplicam-se da mesma forma a dev e ao
teste (4.6.1) sem violar a regra do teste. As regras foram escolhidas olhando só para dev
(evidência em `notebooks/04_missing_errors.ipynb`).
"""
import pandas as pd

# Códigos que querem dizer "desconhecido" (4.3.1). Em 4.2 contam como valores em falta.
# Critério: valor exato, repetido muito mais vezes do que os vizinhos, fora do domínio da coluna.
# Não entram aqui os erros que são valores verdadeiros mal escritos (minutos ou milissegundos em
# Duration, anos futuros): esses são de 4.3.
SENTINELS = {
    "Duration": [0, -1, 9999],      # segundos > 0; em dev nada entre 0 e 2,5
    "ActualYear": [0, 9999],        # quatro dígitos, não futuro
    "AllMusic Id": ["not_found"],
}


def sentinel_mask(df: pd.DataFrame) -> pd.DataFrame:
    """True onde a célula tem uma sentinela de SENTINELS. Colunas sem sentinelas: tudo False.

    Os números comparam-se pelo valor (`"0"`, `"0.0"` e `"-0"` são o mesmo código), o texto
    pela string exata.
    """
    mask = pd.DataFrame(False, index=df.index, columns=df.columns)
    for col, codes in SENTINELS.items():
        if col not in df:
            continue
        text = [c for c in codes if isinstance(c, str)]
        numbers = [c for c in codes if not isinstance(c, str)]
        mask[col] = df[col].isin(text) | pd.to_numeric(df[col], errors="coerce").isin(numbers)
    return mask


def missing_mask(df: pd.DataFrame) -> pd.DataFrame:
    """Em falta = célula vazia ou sentinela. É a definição usada em 4.2."""
    return df.astype(str).eq("") | sentinel_mask(df)


def sentinels_to_na(df: pd.DataFrame) -> pd.DataFrame:
    """Cópia de `df` com vazios e sentinelas como NA. Os outros valores ficam intocados (texto)."""
    return df.mask(missing_mask(df))


def parse_year(s: pd.Series) -> pd.Series:
    """Ano (float) de uma data em `YYYY-MM-DD` ou `DD/MM/YYYY`, com `??` nos campos desconhecidos.

    `Year` e `LowestYear` têm os dois formatos misturados (3.2); o ano é a única parte comum.
    Um ano com dígitos desconhecidos (`199?`) fica NA: não há quatro dígitos para ler.
    """
    return pd.to_numeric(s.str.extract(r"(\d{4})", expand=False), errors="coerce")

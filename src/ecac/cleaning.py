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

# Limites de domínio (4.3). Vêm do dataset e do calendário, não da distribuição dos valores.
YEAR_MAX = 2026         # ano de publicação do dataset: um ano depois disto ainda não aconteceu
DURATION_MIN = 30       # s: cada música tem um excerto de 30 s, a faixa completa não pode ser mais curta
DURATION_MAX = 4800     # s: 80 min, um CD inteiro; nenhuma faixa ocupa mais
TAG_WEIGHTS = {"Genres": "GenreWeights", "Styles": "StyleWeights",
               "Themes": "ThemeWeights", "MoodsAll": "MoodsAllWeights"}

# Regras de 4.3: {regra: (secção, ação)}. As ações estão em `fix_errors` (decisões #24–#26).
ERROR_RULES = {
    "Duration < 30 s": ("4.3.1", "minutos: × 60"),
    "Duration > 4800 s": ("4.3.1", "milissegundos: ÷ 1000"),
    "ActualYear no futuro": ("4.3.1", "em falta"),
    "ActualYear ilegível": ("4.3.1", "em falta"),
    "Year ilegível": ("4.3.1", "em falta"),
    "LowestYear ilegível": ("4.3.1", "em falta"),
    "Year fora do formato YYYY-MM-DD": ("4.3.1", "nenhuma: o ano lê-se dos dois formatos"),
    "LowestYear fora do formato DD/MM/YYYY": ("4.3.1", "nenhuma: o ano lê-se dos dois formatos"),
    "Artist com espaços nas pontas": ("4.3.1", "tirar os espaços"),
    "Title com espaços nas pontas": ("4.3.1", "tirar os espaços"),
    "LowestYear depois de ActualYear": ("4.3.2", "ActualYear em falta"),
    "LowestYear depois de Year": ("4.3.2", "—"),
    "nº Genres ≠ nº GenreWeights": ("4.3.2", "pesos em falta"),
    "nº Styles ≠ nº StyleWeights": ("4.3.2", "pesos em falta"),
    "nº Themes ≠ nº ThemeWeights": ("4.3.2", "nenhuma: coluna descartada (#9)"),
    "nº MoodsAll ≠ nº MoodsAllWeights": ("4.3.2", "nenhuma: coluna descartada (#9)"),
    "nº AppearancesTrackIDs ≠ nº AppearancesAlbumIDs": ("4.3.2", "—"),
    "num_Genres ≠ nº Genres": ("4.3.2", "nenhuma: coluna descartada (#9)"),
    "num_MoodsAll ≠ nº MoodsAll": ("4.3.2", "nenhuma: coluna descartada (#9)"),
    "Sample = 0 com excerto": ("4.3.2", "nenhuma: coluna descartada (#9)"),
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


def _n_items(s: pd.Series) -> pd.Series:
    """Nº de itens de uma lista separada por vírgulas (vazio/NA → 0)."""
    return s.fillna("").str.split(",").apply(lambda items: sum(bool(t.strip()) for t in items))


def error_masks(df: pd.DataFrame) -> pd.DataFrame:
    """Uma coluna booleana por regra de ERROR_RULES: True onde a linha viola a regra (4.3).

    Só regras, sem estatística. As sentinelas já contam como em falta (4.2), por isso não voltam a
    contar aqui. Colunas que não existem em `df` não violam nada (ex.: a aplicação de 16 só recebe
    alguns campos).
    """
    d = sentinels_to_na(df)
    col = lambda c: d[c] if c in d else pd.Series(pd.NA, index=d.index, dtype="str")
    dur = pd.to_numeric(col("Duration"), errors="coerce")
    actual = pd.to_numeric(col("ActualYear"), errors="coerce")
    year, lowest = parse_year(col("Year")), parse_year(col("LowestYear"))
    unreadable = lambda raw, parsed: raw.notna() & parsed.isna()
    m = {
        "Duration < 30 s": dur < DURATION_MIN,
        "Duration > 4800 s": dur > DURATION_MAX,
        "ActualYear no futuro": actual > YEAR_MAX,
        "ActualYear ilegível": unreadable(col("ActualYear"), actual),
        "Year ilegível": unreadable(col("Year"), year),
        "LowestYear ilegível": unreadable(col("LowestYear"), lowest),
        "Year fora do formato YYYY-MM-DD":
            col("Year").notna() & ~col("Year").fillna("").str.fullmatch(r"\d{4}-(\d{2}|\?\?)-(\d{2}|\?\?)"),
        "LowestYear fora do formato DD/MM/YYYY":
            col("LowestYear").notna() & ~col("LowestYear").fillna("").str.fullmatch(r"\d{2}/\d{2}/\d{4}"),
        # Um nome publicado não começa nem acaba em espaço (ex.: "ABC " e "ABC" são o mesmo artista)
        "Artist com espaços nas pontas": col("Artist").notna() & col("Artist").ne(col("Artist").str.strip()),
        "Title com espaços nas pontas": col("Title").notna() & col("Title").ne(col("Title").str.strip()),
        # O dicionário diz que LowestYear nunca é depois de ActualYear (anos futuros já contam acima)
        "LowestYear depois de ActualYear": lowest > actual.where(actual <= YEAR_MAX),
        # A primeira edição não pode ser depois de uma edição
        "LowestYear depois de Year": lowest > year,
        "nº AppearancesTrackIDs ≠ nº AppearancesAlbumIDs":
            _count_mismatch(col("AppearancesTrackIDs"), col("AppearancesAlbumIDs")),
        "num_Genres ≠ nº Genres":
            col("num_Genres").notna() & (pd.to_numeric(col("num_Genres"), errors="coerce") != _n_items(col("Genres"))),
        "num_MoodsAll ≠ nº MoodsAll":
            col("num_MoodsAll").notna() & (pd.to_numeric(col("num_MoodsAll"), errors="coerce") != _n_items(col("MoodsAll"))),
        # Todas as 1323 músicas têm excerto (2.2, decisão #22): "sem sample" é impossível
        "Sample = 0 com excerto": pd.to_numeric(col("Sample"), errors="coerce").eq(0),
    }
    for tags, weights in TAG_WEIGHTS.items():
        m[f"nº {tags} ≠ nº {weights}"] = _count_mismatch(col(tags), col(weights))
    return pd.DataFrame(m, index=d.index)[list(ERROR_RULES)].fillna(False).astype(bool)


def _count_mismatch(a: pd.Series, b: pd.Series) -> pd.Series:
    """As duas listas estão preenchidas e têm nº de itens diferente (o dicionário diz "same number")."""
    na, nb = _n_items(a), _n_items(b)
    return (na > 0) & (nb > 0) & (na != nb)


def fix_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica as ações de ERROR_RULES às colunas que ficam como features. Devolve texto, como
    `load_metadata`, com NA nos vazios, nas sentinelas e nos valores apagados.

    - `Duration` em minutos (< 30) × 60 e em milissegundos (> 4800) ÷ 1000 (decisão #24);
    - `ActualYear` futuro, ilegível ou anterior a `LowestYear` → NA (#26); a regra das datas irmãs
      (`ecac.imputation.fill_dates`) recupera-o do `Year` quando existe;
    - `Year`/`LowestYear` ilegíveis → NA;
    - pesos com nº de itens diferente das tags → NA; as tags ficam (#25);
    - `Artist`/`Title` sem espaços nas pontas (não são features; a chave de artista de 4.1.5 já os ignora).
    Só regras: aplica-se igual a dev e ao teste (4.6.1).
    """
    m = error_masks(df)
    d = sentinels_to_na(df)
    dur = pd.to_numeric(d.Duration, errors="coerce")
    d.loc[m["Duration < 30 s"], "Duration"] = (dur * 60).round(3).astype(str)
    d.loc[m["Duration > 4800 s"], "Duration"] = (dur / 1000).round(3).astype(str)
    d.loc[m["ActualYear no futuro"] | m["ActualYear ilegível"] | m["LowestYear depois de ActualYear"],
          "ActualYear"] = pd.NA
    d.loc[m["Year ilegível"], "Year"] = pd.NA
    d.loc[m["LowestYear ilegível"], "LowestYear"] = pd.NA
    for tags in ("Genres", "Styles"):
        d.loc[m[f"nº {tags} ≠ nº {TAG_WEIGHTS[tags]}"], TAG_WEIGHTS[tags]] = pd.NA
    for c in ("Artist", "Title"):
        if c in d:
            d[c] = d[c].str.strip()
    return d

"""Tabelas do relatório (LaTeX) a partir das tabelas que os notebooks já escrevem em `reports/tables/`.

O relatório só mostra números que vêm do código (CLAUDE.md): em vez de os copiar à mão, cada tabela é
convertida de `reports/tables/<nome>.csv` para `reports/tables/<nome>.tex` e incluída no relatório com
`\\tabela{<nome>}`. As tabelas usadas no relatório estão listadas em `report/tabelas.py`.
"""
import re

import pandas as pd

from .config import TABLES

_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                  "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
_UNICODE_MATH = {"±": r"$\pm$", "→": r"$\to$", "≥": r"$\geq$", "≤": r"$\leq$", "≠": r"$\neq$", "−": r"$-$", "×": r"$\times$",
                 "ρ": r"$\rho$", "ε": r"$\varepsilon$", "²": r"\textsuperscript{2}", "∪": r"$\cup$"}
_NUMBER = re.compile(r"^-?\d+\.\d+$")
# Número de secção no início do texto ("4.2 em falta", "4.4/4.5 outliers"): fica com ponto, não é um decimal.
_SECTION = re.compile(r"(?:^|(?<=/))[1-9]\d?(?:\.\d{1,2})+(?=/|\s+[A-Za-zÀ-ú])")


def _cell(value: str, decimals: int) -> str:
    """Um valor de célula em LaTeX: arredonda números longos, vírgula decimal (PT), escapa o resto."""
    s = str(value)
    if _NUMBER.match(s):
        s = f"{float(s):.{decimals}f}"
    s = _SECTION.sub(lambda m: m.group().replace(".", "\0"), s)
    s = re.sub(r"(?<=\d)\.(?=\d)", ",", s).replace("\0", ".")    # 0.289 → 0,289 (também em "0.289 ± 0.021")
    s = "".join(_LATEX_SPECIAL.get(ch, ch) for ch in s)
    return "".join(_UNICODE_MATH.get(ch, ch) for ch in s)


def csv_to_tex(name: str, columns=None, rename: dict | None = None, decimals: int = 3,
               align: str | None = None, query: str | None = None) -> str:
    """Converte `reports/tables/<name>.csv` num `tabular` com booktabs em `reports/tables/<name>.tex`.

    `columns`: as colunas a mostrar, por ordem (por omissão, todas); `rename`: novos cabeçalhos;
    `decimals`: casas para os números com mais casas do que isto; `align`: a especificação de colunas
    do LaTeX (por omissão, a primeira à esquerda e as outras à direita); `query`: as linhas a mostrar, como
    em `DataFrame.query`, sobre os nomes originais das colunas (os valores são texto, como no CSV). Devolve o
    texto escrito.
    Só escreve o `tabular`: a legenda e o `\\label` ficam no relatório, junto da frase que lê a tabela.
    """
    df = pd.read_csv(TABLES / f"{name}.csv", dtype=str, keep_default_na=False)
    df = df.rename(columns=lambda c: "" if c.startswith("Unnamed") else c)
    if query is not None:
        df = df.query(query)
    if columns is not None:
        df = df[list(columns)]
    if rename:
        df = df.rename(columns=rename)
    align = align or "l" + "r" * (df.shape[1] - 1)
    rows = [" & ".join(_cell(c, decimals) for c in df.columns) + r" \\"]
    rows += [" & ".join(_cell(v, decimals) for v in r) + r" \\" for r in df.itertuples(index=False)]
    tex = "\n".join([f"% gerado por ecac.report.csv_to_tex a partir de reports/tables/{name}.csv: não editar à mão",
                     rf"\begin{{tabular}}{{{align}}}", r"\toprule", rows[0], r"\midrule", *rows[1:],
                     r"\bottomrule", r"\end{tabular}", ""])
    (TABLES / f"{name}.tex").write_text(tex, encoding="utf-8", newline="\n")
    return tex

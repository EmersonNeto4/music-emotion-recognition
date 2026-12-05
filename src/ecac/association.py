"""Medidas de associação entre duas variáveis (notas das teóricas, cap. 2.3 e 2.6).

As funções seguem as definições e os nomes de `references/Classnotes/02_exploratory_data_analysis.ipynb`.
Escolher a medida pelo tipo das duas variáveis (notas, 2.3.3.6 e 2.3.4):

- numérica × numérica: Spearman ρ (`scipy.stats.spearmanr`); com um terceiro fator fixo, `partial_spearman`;
- numérica × categórica: `correlation_ratio` (η²) ou, com grupos não normais, `kruskal_epsilon2` (ε²);
- categórica × categórica: `cramers_v` com a correção de Bergsma (simétrica) e `theils_u` (direcional);
- lista de tags × categórica: `tag_association`, um χ² por tag com a correção de Holm.

Usos no projeto: 3.3 (cada coluna contra o quadrante, só em dev), 10.1 (cada feature contra a
valência e o arousal, nas músicas de treino) e 11.1 (o método filter, que nas experiências tem de ser
ajustado dentro de cada fold). Nenhuma destas funções guarda estado: o que se calcula depende só
dos dados que se lhes passam, por isso é a quem chama que cabe passar apenas dados de treino.
"""
import numpy as np
import pandas as pd
from scipy import stats


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """η² = SS_between / SS_total: a parte da variância dos valores explicada pelos grupos (notas, 2.3.2.1).

    Vai de 0 (todas as médias iguais) a 1 (sem variação dentro dos grupos); √η² está na escala de uma
    correlação. Só compara médias: dois grupos com a mesma média e dispersões diferentes dão η² = 0.
    """
    d = pd.DataFrame({"g": categories, "y": values}).dropna()
    grand = d["y"].mean()
    between = d.groupby("g", observed=True)["y"].agg(["size", "mean"]).eval("size * (mean - @grand) ** 2").sum()
    total = ((d["y"] - grand) ** 2).sum()
    return between / total if total > 0 else 0.0


def kruskal_epsilon2(categories: pd.Series, values: pd.Series) -> tuple[float, float, float]:
    """Kruskal–Wallis H, o seu p-value e o efeito ε² = (H − k + 1) / (n − k) (notas, 2.3.2.3).

    Versão por ranks da ANOVA, para grupos não normais ou com valores extremos. ε² lê-se como η²:
    a parte da variação dos ranks explicada pelos grupos. Devolve NaN se algum grupo tiver menos de
    5 valores, porque a aproximação por χ² de H deixa de valer.
    """
    d = pd.DataFrame({"g": categories, "y": values}).dropna()
    groups = [g["y"].to_numpy() for _, g in d.groupby("g", observed=True)]
    if len(groups) < 2 or min(len(g) for g in groups) < 5:
        return np.nan, np.nan, np.nan
    H, p = stats.kruskal(*groups)
    k, n = len(groups), len(d)
    return float(H), float(p), float((H - k + 1) / (n - k))


def cramers_v(x: pd.Series, y: pd.Series, bias_corrected: bool = True) -> float:
    """V de Cramér entre duas variáveis categóricas, por omissão com a correção de Bergsma (notas, 2.3.3.3).

    Sem correção, V é enviesado para cima em tabelas esparsas: uma coluna com um valor por linha (um
    identificador) dá V = 1 sem dizer nada sobre o alvo. A correção subtrai o φ² que a independência
    produziria sozinha, e o mesmo identificador passa a dar V ≈ 0.
    """
    tab = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    n = tab.values.sum()
    J, K = tab.shape
    phi2 = chi2 / n
    if bias_corrected:
        phi2 = max(0.0, phi2 - (J - 1) * (K - 1) / (n - 1))
        J = J - (J - 1) ** 2 / (n - 1)
        K = K - (K - 1) ** 2 / (n - 1)
    denom = min(J - 1, K - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0


def theils_u(x: pd.Series, y: pd.Series) -> float:
    """U(y | x): a fração da entropia de y que conhecer x remove (notas, 2.3.3.5).

    Direcional (U(y|x) ≠ U(x|y)). Atenção: uma coluna com um valor por linha dá U = 1, porque conhecer
    o identificador "explica" tudo; para identificadores usar `cramers_v` corrigido.
    """
    d = pd.DataFrame({"x": x, "y": y}).dropna()

    def entropy(p):
        p = p[p > 0]
        return -(p * np.log(p)).sum()

    H_y = entropy(d["y"].value_counts(normalize=True).to_numpy())
    if H_y == 0:
        return 1.0
    H_y_given_x = sum(len(g) / len(d) * entropy(g["y"].value_counts(normalize=True).to_numpy())
                      for _, g in d.groupby("x", observed=True))
    return float((H_y - H_y_given_x) / H_y)


def partial_spearman(x: pd.Series, y: pd.Series, z: pd.Series) -> tuple[float, float]:
    """ρ de Spearman entre `x` e `y` com `z` fixo, e o seu p (t com n − 3 graus de liberdade).

    Correlação de Pearson entre os resíduos das ordens de `x` e de `y`, cada uma regredida
    linearmente na ordem de `z`. Serve quando um terceiro fator está associado aos dois e pode
    criar ou esconder a associação (um confounder; notas, 2.3.5). Em 10.1: a valência e o arousal
    têm ρ ≈ 0,6 em dev, por isso uma feature de arousal parece também de valência; com o outro eixo
    fixo, vê-se a que eixo pertence. Linhas com NA em qualquer das três ficam de fora.
    """
    d = pd.DataFrame({"x": x, "y": y, "z": z}).dropna()
    r = d.rank()
    resid = lambda a: a - np.polyval(np.polyfit(r.z, a, 1), r.z)
    rho = float(np.corrcoef(resid(r.x), resid(r.y))[0, 1])
    df = len(d) - 3
    t = rho * np.sqrt(df / max(1 - rho ** 2, 1e-12))
    return rho, float(2 * stats.t.sf(abs(t), df))


def holm(pvalues, alpha: float) -> np.ndarray:
    """Correção de Holm–Bonferroni para m testes: rejeita p_(i) enquanto p_(i) ≤ α / (m − i).

    Controla a probabilidade de pelo menos um falso positivo entre os m testes, como Bonferroni, mas
    rejeita mais. Devolve um vetor booleano na ordem de `pvalues`.
    """
    p = np.asarray(pvalues, dtype=float)
    reject = np.zeros(len(p), dtype=bool)
    for i, j in enumerate(np.argsort(p)):
        if p[j] > alpha / (len(p) - i):
            break
        reject[j] = True
    return reject


def tag_association(items: pd.Series, y: pd.Series, min_count: int = 20, alpha: float = 0.01) -> pd.DataFrame:
    """Um teste χ² por tag (presença × y) numa coluna de listas, com a correção de Holm.

    `items` tem uma lista de tags por linha (NaN = coluna vazia nessa linha); só entram as linhas com
    lista. Testam-se as tags presentes em pelo menos `min_count` linhas: abaixo disso as células
    esperadas ficam pequenas e o χ² deixa de ser fiável (notas, 2.3.3.2). Devolve uma linha por tag com
    o V corrigido, o p-value, se é significativa (Holm, `alpha`) e o nível de y mais sobre-representado
    entre as linhas com a tag (maior razão entre a proporção com a tag e a proporção global: com
    classes desequilibradas, o nível mais frequente seria quase sempre a classe maior), ordenada por V.
    """
    has = items.notna()
    lists, target = items[has], y[has]
    counts = lists.explode().value_counts()
    base = target.value_counts(normalize=True)
    rows = []
    for tag in counts[counts >= min_count].index:
        present = lists.apply(lambda tags, t=tag: t in tags)
        p = stats.chi2_contingency(pd.crosstab(present, target), correction=False)[1]
        lift = target[present].value_counts(normalize=True).div(base).dropna()
        rows.append({"tag": tag, "n": int(counts[tag]), "V": cramers_v(present, target), "p": p,
                     "nível sobre-representado": lift.idxmax()})
    out = pd.DataFrame(rows, columns=["tag", "n", "V", "p", "nível sobre-representado"])
    out["significativa"] = holm(out["p"], alpha) if len(out) else []
    return out.sort_values("V", ascending=False).reset_index(drop=True)

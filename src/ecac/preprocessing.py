"""Experiência 2 (secção 9): o efeito de cada passo do pré-processamento, um de cada vez.

O enunciado (9) pede o pipeline da 7 com um passo acrescentado de cada vez — `raw`; `cleaned`;
`cleaned` e imputado por coluna; `cleaned`, imputado e escalado — e depois (9.4) a limpeza
repetida uma vez por família de defeitos da secção 4. Cada condição é o melhor que o pipeline
consegue, com os hiperparâmetros escolhidos dentro de cada fold (`ecac.evaluation.evaluate`,
`KNN_GRID`), no protocolo artist-disjoint (decisão #47).

**As duas primeiras condições não correm sobre as mesmas linhas.** `raw` tem 914 músicas e
`cleaned` tem 896: tirar duplicados *é* parte da limpeza, por isso a diferença entre os dois
scores mistura "menos 18 linhas" com "valores corrigidos". É inevitável e fica dito na leitura
da 9.1; a 9.4 separa as duas coisas, medindo a família 4.1 (só linhas) à parte das outras.

**As famílias não são independentes** (ver 9.3): `ecac.cleaning.fix_errors` começa por
`sentinels_to_na`, logo a família 4.3 inclui sempre a 4.2. Não é um defeito da implementação, é
uma obrigação do domínio — em dev há 88 sentinelas na `Duration` (60 a `0`, 21 a `-1`, 7 a
`9999`) e, se a regra de unidades de 4.3 corresse primeiro, `9999` viraria `9,999 s`, uma
duração plausível, e a sentinela ficava escondida em vez de marcada como ausente. Por isso a
4.3 é reportada com a diferença para a 4.2, e não só para o `raw`.
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .baseline import load_raw_dev, raw_groups, raw_numeric
from .cleaning import fix_errors, sentinels_to_na
from .data import load_cleaned_dataset, split_test
from .imputation import NUMERIC, TAGS, MetadataImputer, numeric_part

STEPS = ("raw", "cleaned", "imputed", "scaled")

# Famílias de defeitos da secção 4 (9.4). "base" diz contra o que se lê a diferença.
FAMILIES = {
    "4.1 duplicados": "raw",
    "4.2 valores em falta": "raw",
    "4.3 erros": "4.2 valores em falta",
    "4.4/4.5 outliers e media": "raw",
}

# Colunas de texto que o MetadataImputer precisa de ver (ele próprio seleciona o que usa).
_IMPUTER_INPUT = NUMERIC + TAGS


def _target(df: pd.DataFrame):
    """`Quadrant` como alvo. Nunca entra como feature (regra 4)."""
    return df.Quadrant.to_numpy()


def step_data(step: str):
    """`(X, y, groups)` de um dos passos de `STEPS`.

    - `raw`: as 914 músicas de dev tal como estão, as 4 colunas da decisão #45;
    - os restantes: as 896 do dataset limpo de 4.6, **as mesmas 4 colunas lidas da mesma
      maneira** — o que muda do `raw` para o `cleaned` são as regras de 4.1–4.5, não o parsing.

    `imputed` e `scaled` devolvem as colunas em texto, porque é isso que o `MetadataImputer`
    recebe; a conversão para número acontece dentro do pipeline.
    """
    if step not in STEPS:
        raise ValueError(f"passo desconhecido: {step}")
    if step == "raw":
        df = load_raw_dev()
        return raw_numeric(df), _target(df), raw_groups(df).to_numpy()

    dev, _ = split_test(load_cleaned_dataset())
    dev = dev.reset_index(drop=True)
    X = raw_numeric(dev) if step == "cleaned" else dev[_IMPUTER_INPUT].copy()
    return X, _target(dev), dev.group.to_numpy()


def step_pipeline(step: str) -> Pipeline:
    """O pipeline de cada passo. O passo final chama-se sempre "knn" (`KNN_GRID`).

    - `raw` e `cleaned`: mediana global e kNN, como a 7.1 define;
    - `imputed`: a mediana global dá lugar à **imputação por coluna** de 4.2.2
      (`MetadataImputer`: regra das datas irmãs, mediana do treino, estilo → género);
    - `scaled`: acrescenta a padronização.

    Tudo o que aprende (medianas, mapa estilo → género, média e desvio) está dentro do
    pipeline e é reajustado em cada fold (regra 2).
    """
    if step in ("raw", "cleaned"):
        return Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("knn", KNeighborsClassifier())])
    passos = [("impute", MetadataImputer()),
              ("numeric", FunctionTransformer(numeric_part))]
    if step == "scaled":
        passos.append(("scale", StandardScaler()))
    return Pipeline(passos + [("knn", KNeighborsClassifier())])


def family_data(family: str):
    """`(X, y, groups)` com **só** uma família de defeitos da secção 4 aplicada ao `raw` (9.4).

    - `4.1 duplicados`: só saem linhas (as 18 que 4.1 retira além das repetidas por inteiro);
      nenhum valor muda;
    - `4.2 valores em falta`: sentinelas → NA (`sentinels_to_na`); nenhuma linha sai;
    - `4.3 erros`: `fix_errors`, que **inclui a 4.2** (ver o cabeçalho do módulo);
    - `4.4/4.5 outliers e media`: nada, pela decisão #29 — a 4.4 assinala e documenta, não
      altera dados. A condição é idêntica ao `raw` de propósito: a diferença de 0 é a resposta.
    """
    if family not in FAMILIES:
        raise ValueError(f"família desconhecida: {family}")
    raw = load_raw_dev()

    if family == "4.1 duplicados":
        ficam = set(split_test(load_cleaned_dataset())[0].Audio_Song)
        df = raw[raw.Audio_Song.isin(ficam)].reset_index(drop=True)
    elif family == "4.2 valores em falta":
        df = sentinels_to_na(raw)
    elif family == "4.3 erros":
        df = fix_errors(raw)
    else:
        df = raw

    return raw_numeric(df), _target(df), raw_groups(df).to_numpy()


def family_pipeline() -> Pipeline:
    """O pipeline da 7.1, igual para todas as famílias: só muda a entrada."""
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("knn", KNeighborsClassifier())])


def fold_table(resultados: dict) -> pd.DataFrame:
    """Macro F1 de cada fold, uma coluna por condição (para a comparação emparelhada)."""
    return pd.DataFrame({nome: r.f1 for nome, r in resultados.items()})


def paired_difference(resultados: dict, a: str, b: str) -> dict:
    """Diferença `a` − `b` fold a fold. Só é legítima se as duas condições correrem nos
    **mesmos folds**, ou seja se tiverem as mesmas linhas: `StratifiedGroupKFold` com a mesma
    semente e os mesmos grupos divide sempre igual.

    Com 5 folds não há poder para um teste; o que interessa é se o sinal é **consistente**.
    Devolve a média da diferença, o seu desvio, e em quantos folds o sinal se repete.
    """
    d = pd.Series(resultados[a].f1) - pd.Series(resultados[b].f1)
    return {"condição": a, "face a": b, "diferença média": d.mean(), "desvio da diferença": d.std(ddof=1),
            "folds a favor": f"{int((d > 0).sum())}/{len(d)}",
            "consistente": bool((d > 0).all() or (d < 0).all())}


def summarize(resultados: dict, bases: dict | None = None) -> pd.DataFrame:
    """Tabela da 9.1/9.4: uma linha por condição, com score, diferença e k escolhido.

    `resultados`: {nome da condição: `ecac.evaluation.Result`}. `bases`: {condição: condição
    contra a qual se lê a diferença}; sem ela, cada linha compara-se com a anterior.
    """
    linhas, nomes = [], list(resultados)
    for i, nome in enumerate(nomes):
        s = resultados[nome].summary()
        base = (bases or {}).get(nome, nomes[i - 1] if i else None)
        ref = resultados[base].summary()["macro_f1_mean"] if base else None
        linhas.append({
            "condição": nome,
            "macro F1": s["macro_f1_mean"],
            "desvio": s["macro_f1_std"],
            "accuracy": s["acc_mean"],
            "diferença": None if ref is None else s["macro_f1_mean"] - ref,
            "face a": base or "—",
            "k": s["params_mais_frequentes"].get("knn__n_neighbors"),
            "distância": s["params_mais_frequentes"].get("knn__metric"),
            "pesos": s["params_mais_frequentes"].get("knn__weights"),
        })
    return pd.DataFrame(linhas)

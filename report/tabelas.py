"""Gera em reports/tables/*.tex as tabelas que o relatório inclui (\\tabela{nome}).

Correr depois de os notebooks escreverem os CSV, a partir da raiz do repositório:
    python report/tabelas.py
Cada secção acrescenta aqui as suas tabelas. Uma tabela por linha: nome do CSV, colunas, cabeçalhos e,
opcionalmente, um dicionário com outros argumentos de `csv_to_tex` (ex.: `align` para colunas de texto longo).
"""
import re

from ecac.config import TABLES as TABLES_DIR
from ecac.report import csv_to_tex

TABLES = [
    # 4.6 (notebook 06; Gonçalo). A 4.2.3 e a 5 dão os números no texto (orçamento, #78)
    ("4.6.2_custo", ["o que faz", "valores mexidos (dev)"], {"valores mexidos (dev)": "valores em dev"},
     {"query": "`valores mexidos (dev)` != '0' and decisão != '#27'", "align": "lr"}),
    # ↑ no texto: as linhas retiradas (4.1), as decisões sem valores e a #27 (Artist/Title não são features)
    # 6 (notebook 07; Gonçalo)
    ("6.1_detetores", ["detetor", "assinala", "no truth", "fora do truth", "precisão (contra o truth)"],
     {"precisão (contra o truth)": "precisão"}),
    # 10.2 letras (notebook 10b; Gonçalo)
    ("10.2_letras_knn", ["representação", "colunas", "macro F1", "± (folds)", "accuracy"], {"± (folds)": "±"}),
    # 10.2–10.3 áudio (notebook 10a; Martim). As mesmas colunas da tabela das letras, para se lerem lado a lado.
    # Sem a coluna do tempo: a mesma extração deu 2133 s e 814 s em duas corridas (revisão do #75), mede a máquina.
    ("10.2_audio_knn", ["representação", "colunas", "macro F1", "± (folds)", "accuracy"], {"± (folds)": "±"}),
    # Colunas explícitas: o CSV tem também as medianas das 22 melhores (comparação justa, revisão do #75),
    # que ficam para o defesa.md — na tabela do relatório não cabem no orçamento de 0,3 p.
    ("10.3_audio_eixos",
     ["representação", "colunas comparadas", "associadas à valência", "associadas ao arousal",
      "a nenhum eixo", "máx. |ρ parcial| valência", "máx. |ρ parcial| arousal"],
     {"colunas comparadas": "colunas", "associadas à valência": "valência", "associadas ao arousal": "arousal",
      "a nenhum eixo": "nenhum", "máx. |ρ parcial| valência": "máx. |ρ| val.",
      "máx. |ρ parcial| arousal": "máx. |ρ| aro."}),
    # 12 (notebook 12; todos, corre Emerson)
    ("12_grelha_relatorio", None, {"dimensão 3": "3", "dimensão 8": "8", "dimensão 16": "16", "dimensão 32": "32"},
     {"align": "llrrrr"}),
    # 13 (notebook 13; Gonçalo)
    ("13.1_condicoes", ["condição", "macro F1", "± (folds)", "recall Q1", "recall Q2", "recall Q3", "recall Q4",
                        "F1 Q2", "F1 Q4"],
     {"± (folds)": "±", "recall Q1": "rec. Q1", "recall Q2": "rec. Q2", "recall Q3": "rec. Q3", "recall Q4": "rec. Q4"},
     {"query": "not condição.str.contains('diagnóstico')"}),   # os diagnósticos ficam no notebook (orçamento, #78)
    # 7–8 (notebook 08)
    ("7.2_baseline", ["pipeline", "macro F1", "accuracy"], None),
    ("8.1_protocolos", ["protocolo", "macro F1", "accuracy"], None),
    # 9 (notebook 09; Martim)
    ("9_experiencia2", ["condição", "macro F1", "desvio", "accuracy", "diferença", "face a", "k"],
     {"desvio": "±", "diferença": "dif.", "face a": "face a"}, {"align": "lrrrrlr"}),
    # 14 (notebook 14; Martim). A 14.1 é exigida pelo enunciado (17): nomes abreviados e \footnotesize.
    ("14.1_experiencias", None, None, {"align": "lllrrrll"}),
    ("14_classes", None, {"prev. Q1": "Q1", "prev. Q2": "Q2", "prev. Q3": "Q3", "prev. Q4": "Q4"},
     {"align": "lrrrrrlll"}),
    # 16 (16_deployment/demo_16_3.py; Martim). A 16.3 é um output sugerido pelo enunciado: dez músicas,
    # duas previsões cada. A coluna das colunas iguais é o que torna isto uma prova e não uma
    # coincidência; o "idêntica" e os "ficheiros" ficam só no CSV e no defesa.md (orçamento, #78).
    ("16.3_dez_musicas",
     ["música", "quadrante real", "previsão (notebook)", "confiança (notebook)",
      "previsão (aplicação)", "confiança (aplicação)", "colunas iguais"],
     {"quadrante real": "real", "previsão (notebook)": "prev. nb", "confiança (notebook)": "conf. nb",
      "previsão (aplicação)": "prev. app", "confiança (aplicação)": "conf. app",
      "colunas iguais": "colunas"}),
]

if __name__ == "__main__":
    for name, columns, rename, *extra in TABLES:
        csv_to_tex(name, columns=columns, rename=rename, **(extra[0] if extra else {}))
        print("escrita:", f"reports/tables/{name}.tex")
    # Os números das decisões (docs/decisoes.md) não aparecem no relatório: tira-se o "(47)" da coluna "mantida".
    exp = TABLES_DIR / "14.1_experiencias.tex"
    exp.write_text(re.sub(r" \(\d+\)", "", exp.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")

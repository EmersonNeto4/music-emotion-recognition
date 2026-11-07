"""Gera em reports/tables/*.tex as tabelas que o relatório inclui (\\tabela{nome}).

Correr depois de os notebooks escreverem os CSV, a partir da raiz do repositório:
    python report/tabelas.py
Cada secção acrescenta aqui as suas tabelas. Uma tabela por linha: nome do CSV, colunas, cabeçalhos.
"""
from ecac.report import csv_to_tex

TABLES = [
    # 7–8 (notebook 08)
    ("7.2_baseline", ["pipeline", "macro F1", "accuracy"], None),
    ("8.1_protocolos", ["protocolo", "macro F1", "accuracy"], None),
]

if __name__ == "__main__":
    for name, columns, rename in TABLES:
        csv_to_tex(name, columns=columns, rename=rename)
        print("escrita:", f"reports/tables/{name}.tex")

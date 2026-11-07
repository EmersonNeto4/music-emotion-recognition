"""Caminhos e constantes partilhados. Importar daqui em vez de escrever caminhos à mão."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ECAC_DATA", ROOT / "data"))

ECAC = DATA / "merge_ecac"          # tabelas danificadas (trabalho)
ORIGINAL = DATA / "merge_original"  # só para 13 (teto)
TRUTH = DATA / "truth"              # só para 6 (avaliação da limpeza)
AUDIO = DATA / "audio"
LYRICS = DATA / "lyrics"
COVERS = DATA / "album_covers"
EXTERNAL = DATA / "external"         # recursos de fora do dataset (léxico de Warriner, 10.1); não versionado

ARTIFACTS = ROOT / "artifacts"      # matrizes de features, modelos (não versionado)
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"

SEED = 42
CLASSES = ["Q1", "Q2", "Q3", "Q4"]

for _p in (ARTIFACTS, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

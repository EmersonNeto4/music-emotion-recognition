"""Representações aprendidas (10.2): os vetores dos modelos pré-treinados do professor
(`references/ECAC_pretrained_extractors/`), congelados.

Os vetores são extraídos **uma só vez, numa só máquina** (decisão #51), com o comando do README
dos extratores, para `artifacts/features/pretrained/`:

    python -m ecac_extractors extract --media <pasta de dados> --out artifacts/features/pretrained --audio-tags

O modelo não ajusta nada às músicas (o mesmo ficheiro dá sempre o mesmo vetor), por isso a
extração cobre todos os ficheiros, teste incluído (10.6). As pastas de media têm mais ficheiros do
que o dataset (as músicas retiradas para desequilibrar as classes): `load_learned` só devolve as
linhas das músicas pedidas, e as outras nunca são lidas.

Os ficheiros chegam aos outros pelo Drive do grupo (não vão para o git). Depois de os copiar para
`artifacts/features/pretrained/`, confirmar que são os mesmos:

    python -m ecac.pretrained
"""
from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd

from .config import ARTIFACTS, ROOT

PRETRAINED = ARTIFACTS / "features" / "pretrained"
EXTRACTORS = ROOT / "references" / "ECAC_pretrained_extractors"

# SHA-256 da extração de referência (máquina do Emerson, 2026-11-22; decisão #51). Ficam no git para
# a referência não vir da mesma cópia que se quer verificar.
SHA256 = {
    "audio_panns.csv": "85b6fdbfebbf37781b4c0a539425150f0f0674ad16ae499733900daa7ea46252",
    "audio_panns_tags.csv": "dd624df78a26be672c27b42986aea1fb209e3f997048a7b7047651d1f7f31c92",
    "lyrics_sbert.csv": "4106e9722b1255a3d79c3301c15d10835cc5d9e6c35b3fab2fcbebc9169dc3b4",
    "covers_resnet50.csv": "a3008a22c4a0c938a6be18afe1ad92ae696e29c4293e5a5d6bbbaebc496e392a",
    "models_used.json": "fb70ae80095f4c866149340de303563ed527b4460742297ec905086fa3b660ce",
}

# domínio -> (ficheiro, coluna do id no CSV, coluna do dataset que lhe corresponde)
FILES = {
    "audio": ("audio_panns.csv", "Audio_Song", "Audio_Song"),
    "audio_tags": ("audio_panns_tags.csv", "Audio_Song", "Audio_Song"),
    "lyrics": ("lyrics_sbert.csv", "Lyric_Song", "Lyric_Song"),
    "covers": ("covers_resnet50.csv", "Audio_Song", "Audio_Song"),
}


def load_learned(domain: str, songs: pd.DataFrame) -> pd.DataFrame:
    """Matriz aprendida de `domain` para as músicas de `songs`, indexada por `Audio_Song`, pela ordem
    de `songs`. Uma música sem vetor (ex.: sem capa) fica com a linha toda em NA."""
    file, id_col, key = FILES[domain]
    raw = pd.read_csv(PRETRAINED / file, encoding="utf-8")
    if raw[id_col].duplicated().any():
        raise ValueError(f"{file}: ids repetidos")
    raw = raw.set_index(id_col)
    out = raw.reindex(songs[key].to_numpy())
    out.index = pd.Index(songs["Audio_Song"].to_numpy(), name="Audio_Song")
    return out


def models_used() -> dict:
    """O `models_used.json` da extração: modelo, versão exata, parâmetros, bibliotecas, falhas (10.2, 10.4)."""
    return json.loads((PRETRAINED / "models_used.json").read_text(encoding="utf-8"))


def extractors():
    """Importa o pacote `ecac_extractors` a partir de `references/` (não é instalado no ambiente)."""
    if str(EXTRACTORS) not in sys.path:
        sys.path.insert(0, str(EXTRACTORS))
    import ecac_extractors
    return ecac_extractors


def verify(folder=PRETRAINED) -> bool:
    """Compara o SHA-256 de cada ficheiro com `SHA256`. Imprime uma linha por ficheiro; True se todos batem."""
    ok = True
    for name, expected in SHA256.items():
        path = folder / name
        if not path.exists():
            print(f"FALTA     {name}")
            ok = False
            continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        same = h.hexdigest() == expected
        ok &= same
        print(f"{'OK' if same else 'DIFERENTE':<9} {name}")
    print("todos iguais à extração de referência" if ok else "há ficheiros em falta ou diferentes: voltar a copiar do Drive")
    return ok


if __name__ == "__main__":
    sys.exit(0 if verify() else 1)

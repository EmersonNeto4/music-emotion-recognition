"""Verifica se a cópia local de `data/` é igual à do enunciado (infra).

Uma cópia incompleta muda resultados sem dar erro (ex.: a 2.2 viu "281 músicas sem áudio" numa
cópia a que faltavam ficheiros). Correr uma vez depois de copiar os dados:

    python -m ecac.check_data                      # impressão digital por pasta vs REFERENCE
    python -m ecac.check_data --zip <dataset.zip>  # ficheiro a ficheiro (tamanho e CRC-32) vs o zip

Só se leem bytes: o conteúdo de `truth/` não é interpretado (regra 5).
"""
import argparse
import hashlib
import sys
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

from .config import DATA

# Pastas do zip que vão para data/ (ver data/README.md)
ZIP_PREFIXES = ("build/MERGE_ECAC/", "dataset/")
# Ficheiros que não vêm do zip: o README do repositório e lixo de sistema
IGNORED = {"README.md", "Thumbs.db", "desktop.ini"}

# {pasta: (nº de ficheiros, impressão)}, calculado numa cópia verificada ficheiro a ficheiro contra
# o dataset.zip do enunciado (6463 ficheiros, todos iguais; 2026-10-24).
REFERENCE = {
    ".": (1, "82a33d387490"),                   # IMBALANCE.md
    "album_covers": (1, "02e41110bf34"),        # manifest.csv
    "album_covers/Q1": (489, "c7377efaee7a"),
    "album_covers/Q2": (609, "9f5bdd9dffce"),
    "album_covers/Q3": (452, "9b8e233e42e4"),
    "album_covers/Q4": (469, "cd577dc8f3da"),
    "audio/Q1": (525, "0683019f6186"),
    "audio/Q2": (673, "968291d5574b"),
    "audio/Q3": (500, "71e221594dde"),
    "audio/Q4": (518, "8581250356a4"),
    "lyrics/Q1": (525, "846dc4092bf9"),
    "lyrics/Q2": (673, "44d168337bfe"),
    "lyrics/Q3": (500, "8b8c843a715a"),
    "lyrics/Q4": (518, "2d78e86b4e48"),
    "merge_ecac": (4, "0630e7f4c274"),
    "merge_original": (2, "3d3a4654d676"),
    "truth": (4, "f926c0882ffa"),
}


def local_files(root: Path = DATA) -> list:
    """Ficheiros da cópia, ordenados pelo caminho relativo (a ordem de rglob muda entre sistemas)."""
    files = [p for p in root.rglob("*")
             if p.is_file() and not p.name.startswith(".") and p.name not in IGNORED]
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def fingerprints(root: Path = DATA) -> dict:
    """{pasta: (nº de ficheiros, impressão)}. A impressão muda se faltar, sobrar ou mudar um ficheiro."""
    groups = defaultdict(list)
    for p in local_files(root):
        groups[p.parent.relative_to(root).as_posix()].append(p)
    out = {}
    for folder, files in sorted(groups.items()):
        h = hashlib.sha256()
        for p in files:
            h.update(p.relative_to(root).as_posix().encode("utf-8"))
            h.update(hashlib.md5(p.read_bytes()).digest())
        out[folder] = (len(files), h.hexdigest()[:12])
    return out


def compare_zip(zip_path: Path, root: Path = DATA) -> dict:
    """Compara cada ficheiro com o zip (tamanho e CRC-32). Devolve as listas 'em falta', 'diferentes', 'a mais'."""
    expected = {}
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or name.startswith("__MACOSX/") or Path(name).name.startswith("."):
                continue
            for prefix in ZIP_PREFIXES:
                if name.startswith(prefix):
                    expected[name[len(prefix):]] = (info.file_size, info.CRC)
    local = {p.relative_to(root).as_posix(): p for p in local_files(root)}
    different = [rel for rel, (size, crc) in sorted(expected.items()) if rel in local and
                 (local[rel].stat().st_size != size or zlib.crc32(local[rel].read_bytes()) != crc)]
    return {"em falta": sorted(set(expected) - set(local)), "diferentes": different,
            "a mais": sorted(set(local) - set(expected))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verifica a cópia local de data/.")
    parser.add_argument("--zip", type=Path, help="dataset.zip do enunciado (verificação ficheiro a ficheiro)")
    args = parser.parse_args(argv)
    print(f"Dados em {DATA}")
    if args.zip:
        problems = compare_zip(args.zip)
        for kind, files in problems.items():
            shown = ", ".join(files[:10]) + (" ..." if len(files) > 10 else "")
            print(f"{kind}: {len(files)}" + (f" ({shown})" if files else ""))
        ok = not any(problems.values())
    else:
        found = fingerprints()
        ok = found == REFERENCE
        for folder in sorted(set(REFERENCE) | set(found)):
            exp, got = REFERENCE.get(folder, (0, "-")), found.get(folder, (0, "-"))
            print(f"{'OK' if exp == got else 'DIFERENTE':9s} {folder:22s} "
                  f"esperado {exp[0]:4d} ficheiros {exp[1]} | encontrado {got[0]:4d} ficheiros {got[1]}")
    print("Cópia igual à do enunciado." if ok else "A cópia NÃO é igual: voltar a copiar as pastas assinaladas.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

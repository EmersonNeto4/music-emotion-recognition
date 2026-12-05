"""Entrega final: executa os notebooks, verifica os números, faz os PDFs e monta o pacote.

Correr da raiz do repositório, no ambiente do `requirements-lock.txt` (igual em Windows e macOS):

    python tools/entrega.py correr              # todos, por ordem de dependência; retoma onde parou
    python tools/entrega.py correr --so 04,13   # só estes
    python tools/entrega.py verificar           # tabelas contra o git, e notebooks executados sem erros
    python tools/entrega.py pdf                 # entrega/notebooks/*.ipynb → entrega/pdf/*.pdf
    python tools/entrega.py montar --simular    # o que entra no pacote e quanto pesa, sem escrever
    python tools/entrega.py montar              # entrega/ecac_entrega/ e o .zip

Os notebooks de `notebooks/` nunca são alterados: a versão com outputs vai para `entrega/notebooks/`, fora
do git (o `nbstripout` tirava-lhe os outputs). O dataset, o léxico de Warriner (#40) e `artifacts/` não entram.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "entrega"
NB_OUT, PDF_OUT, LOGS, STATE = OUT / "notebooks", OUT / "pdf", OUT / "logs", OUT / "estado.json"
PACK = OUT / "ecac_entrega"

# Ordem de dependência. O 13 e o 15 só precisam do 06 e da 10: vão antes do 11 e do 12 para se saber cedo se os
# números que vieram do macOS se repetem aqui. O 11 vai antes do 12 (12.4 lê a 11.4) e o 14 é o último (lê 8, 9, 12, 13).
ORDER = ["01_data_understanding", "02_eda", "03_duplicates", "04_missing_errors", "05_outliers_media",
         "06_clean_dataset", "07_cleaning_eval", "08_baseline_protocol", "09_preprocessing", "10b_features_lyrics",
         "10c_features_cover", "10a_features_audio", "13_balancing", "15_interpretation", "11_selection_transform",
         "12_grid", "14_final_test"]

# O que pode mudar entre corridas sem mudar um resultado: tempos medidos e o commit da grelha.
VOLATILE = re.compile(r"tempo|seconds|fit_s|predict_s|ms_per_song|\bms por\b|um ajuste|^commit$|^dirty$", re.I)

# O que entra no pacote, tirado do git (nunca da pasta de trabalho), e o que nunca pode entrar.
VERSIONED = ["src", "16_deployment", "tests", "tools", "reports", "report", "docs/decisoes.md",
             "docs/2.3_leakage_suspeitos.md", "references/ECAC_pretrained_extractors", "notebooks/README.md",
             "data/README.md", "requirements.txt", "requirements-lock.txt", "pyproject.toml"]
FORBIDDEN = re.compile(r"\.(mp3|wav|zip|npy|npz|pkl)$|warriner.*\.csv$|(^|/)(truth|merge_ecac|merge_original|"
                       r"album_covers|lyrics|audio|external|artifacts|__pycache__)/|metadata(_\w+)?\.csv$", re.I)

PRINT_CSS = """<style>
@page { size: A4; margin: 12mm; }
@media print {
  body, .jp-Notebook { font-size: 10px; padding: 0 !important; margin: 0 !important; }
  pre, .highlight pre, .jp-OutputArea-output pre { white-space: pre-wrap !important; overflow-wrap: anywhere !important; }
  .jp-OutputArea-output, .jp-RenderedHTMLCommon, .highlight { overflow: visible !important; }
  table.dataframe { font-size: 9px !important; table-layout: auto; max-width: 100%; }
  table.dataframe td, table.dataframe th { white-space: normal !important; overflow-wrap: anywhere; padding: 2px 4px !important; max-width: none !important; }
  img { max-width: 100% !important; break-inside: avoid; }
}
</style></head>"""


def git(*args, binary=False):
    r = subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=ROOT, capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode("utf-8").strip()


def keep_awake():
    """Impede o Windows de suspender enquanto este processo viver. No macOS: `caffeinate -i python tools/entrega.py …`."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def read_nb(text: str) -> dict:
    return json.loads(text)


def code_cells(nb: dict) -> list[dict]:
    return [c for c in nb["cells"] if c["cell_type"] == "code"]


def sources(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in code_cells(nb)]


def head_nb(name: str) -> dict:
    return read_nb(git("show", f"HEAD:notebooks/{name}.ipynb", binary=True).decode("utf-8"))


def still_valid(name: str, commit: str | None) -> bool:
    """O que correu em `commit` ainda vale para HEAD? Sim, se `src/` e as células de código não mudaram
    (corrigir uma leitura em Markdown não obriga a correr de novo)."""
    if not commit or not (NB_OUT / f"{name}.ipynb").exists():
        return False
    if git("diff", "--name-only", commit, "HEAD", "--", "src"):
        return False
    old = read_nb(git("show", f"{commit}:notebooks/{name}.ipynb", binary=True).decode("utf-8"))
    return sources(old) == sources(head_nb(name))


# ---------------------------------------------------------------- correr
def run(only: list[str] | None, resume_grid: bool) -> None:
    for d in (NB_OUT, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    if git("status", "--porcelain", "--", "src", "notebooks"):
        sys.exit("src/ ou notebooks/ têm alterações por guardar: o que se entrega tem de ser o que está no git")
    commit = git("rev-parse", "HEAD")
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    names = [n for n in ORDER if only is None or n.split("_")[0] in only]
    keep_awake()
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONHASHSEED": "0"}
    for name in names:
        # sem --so, salta-se o que já correu com este código (é assim que se retoma depois de uma falha)
        if only is None and still_valid(name, state.get(name, {}).get("commit")):
            print(f"{name}: já executado com este código", flush=True)
            continue
        src, tmp = ROOT / "notebooks" / f"{name}.ipynb", None
        if name == "12_grid" and resume_grid:      # só para uma grelha que caiu a meio: o próprio notebook confirma o commit
            text = src.read_text(encoding="utf-8")
            assert text.count("RESUME = False  ") == 1
            tmp = src.with_name("12_grid_retomar.ipynb")
            tmp.write_text(text.replace("RESUME = False  ", "RESUME = True  "), encoding="utf-8")
        print(f"{time.strftime('%H:%M')} {name} …", end=" ", flush=True)
        t0 = time.time()
        with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
            rc = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                                 "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3",
                                 "--output-dir", str(NB_OUT), "--output", f"{name}.ipynb", str(tmp or src)],
                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if tmp:
            tmp.unlink()
        minutes = (time.time() - t0) / 60
        if rc:
            sys.exit(f"FALHOU ao fim de {minutes:.1f} min: ver {LOGS / f'{name}.log'}. Corrigir e voltar a correr o "
                     "mesmo comando: os que já acabaram saltam-se.")
        state[name] = {"commit": commit, "minutos": round(minutes, 1), "fim": time.strftime("%Y-%m-%d %H:%M")}
        STATE.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"ok, {minutes:.1f} min", flush=True)


# ---------------------------------------------------------------- verificar
def compare_csv(old: str, new: str) -> tuple[str, list[str]]:
    """('igual' | 'só tempos' | 'arredondamento' | 'DIFERENTE', as células que diferem)."""
    a, b = (pd.read_csv(io.StringIO(t), dtype=str, keep_default_na=False) for t in (old, new))
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return "DIFERENTE", [f"forma ou colunas: {a.shape} → {b.shape}"]
    worst, cells = "igual", []
    rank = ["igual", "só tempos", "arredondamento", "DIFERENTE"]
    for i, j in zip(*np.where(a.to_numpy() != b.to_numpy())):
        x, y, col, row = a.iat[i, j], b.iat[i, j], a.columns[j], a.iat[i, 0]
        if VOLATILE.search(col) or VOLATILE.search(row):
            kind = "só tempos"
        else:
            try:
                kind = "arredondamento" if np.isclose(float(x), float(y), rtol=1e-6, atol=1e-9) else "DIFERENTE"
            except ValueError:
                kind = "DIFERENTE"
        if kind == "DIFERENTE":
            cells.append(f"{row} · {col}: {x} → {y}")
        worst = max(worst, kind, key=rank.index)
    return worst, cells


def verify() -> bool:
    ok = True
    print("== Tabelas contra o git (HEAD)")
    count = {}
    for p in sorted((ROOT / "reports" / "tables").glob("*.csv")):
        rel = p.relative_to(ROOT).as_posix()
        try:
            old = git("show", f"HEAD:{rel}", binary=True).decode("utf-8")
        except subprocess.CalledProcessError:
            print(f"  NOVA       {p.name}")
            continue
        kind, cells = compare_csv(old, p.read_text(encoding="utf-8"))
        count[kind] = count.get(kind, 0) + 1
        if kind != "igual":
            print(f"  {kind:14s} {p.name}")
        for c in cells[:12]:
            print(f"       {c[:200]}")
        ok &= kind != "DIFERENTE"
    print("  ", count)

    print("== Notebooks executados")
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    for name in ORDER:
        p = NB_OUT / f"{name}.ipynb"
        if not p.exists():
            print(f"  FALTA      {name}")
            ok = False
            continue
        nb = read_nb(p.read_text(encoding="utf-8"))
        cells = [c for c in code_cells(nb) if "".join(c["source"]).strip()]
        errors = sum(o["output_type"] == "error" for c in cells for o in c["outputs"])
        in_order = [c["execution_count"] for c in cells] == list(range(1, len(cells) + 1))
        same = ([s.replace("RESUME = True  ", "RESUME = False  ") for s in sources(nb)] == sources(head_nb(name))
                and still_valid(name, state.get(name, {}).get("commit")))
        good = not errors and in_order and same
        ok &= good
        print(f"  {'ok' if good else 'PROBLEMA':10s} {name}: {len(cells)} células, {errors} erros, "
              f"{'por ordem' if in_order else 'FORA DE ORDEM'}, código {'igual ao git' if same else 'DIFERENTE DO GIT'}"
              + (f", {n} «(a validar)»" if (n := sum("".join(c["source"]).count("(a validar") for c in head_nb(name)["cells"])) else ""))
    print("TUDO BEM" if ok else "HÁ DIFERENÇAS A EXPLICAR")
    return ok


# ---------------------------------------------------------------- leituras e PDFs
def refresh_markdown(name: str) -> dict:
    """O notebook executado com as células de texto do git. Serve para corrigir uma leitura sem voltar a correr
    horas de código; recusa se alguma célula de código for diferente da que correu."""
    done, head = read_nb((NB_OUT / f"{name}.ipynb").read_text(encoding="utf-8")), head_nb(name)
    if [s.replace("RESUME = True  ", "RESUME = False  ") for s in sources(done)] != sources(head):
        sys.exit(f"{name}: o código no git não é o que foi executado; é preciso voltar a correr")
    for new, old in zip(code_cells(head), code_cells(done)):
        new["source"], new["outputs"], new["execution_count"] = old["source"], old["outputs"], old["execution_count"]
    head["metadata"] = done["metadata"]
    return head


def chrome() -> str:
    candidates = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    found = next((c for c in candidates if Path(c).exists()), None) or shutil.which("google-chrome")
    return found or sys.exit("não encontrei o Chrome nem o Edge")


def to_pdf(only: list[str] | None) -> None:
    import pymupdf
    html_dir = OUT / "html"
    for d in (PDF_OUT, html_dir):
        d.mkdir(parents=True, exist_ok=True)
    for name in ORDER:
        if (only and name.split("_")[0] not in only) or not (NB_OUT / f"{name}.ipynb").exists():
            continue
        (NB_OUT / f"{name}.ipynb").write_text(json.dumps(refresh_markdown(name), ensure_ascii=False, indent=1) + "\n",
                                              encoding="utf-8", newline="\n")
        subprocess.run([sys.executable, "-m", "nbconvert", "--to", "html", "--output-dir", str(html_dir),
                        str(NB_OUT / f"{name}.ipynb")], check=True, capture_output=True)
        html, pdf = html_dir / f"{name}.html", PDF_OUT / f"{name}.pdf"
        html.write_text(html.read_text(encoding="utf-8").replace("</head>", PRINT_CSS, 1), encoding="utf-8")
        pdf.unlink(missing_ok=True)
        # o tempo virtual dá ao MathJax (que vem da internet) tempo de desenhar as fórmulas antes de imprimir
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", f"--user-data-dir={OUT / 'chrome'}",
                        "--no-pdf-header-footer", "--virtual-time-budget=60000", f"--print-to-pdf={pdf}",
                        html.as_uri()], check=True, capture_output=True, timeout=300)
        doc = pymupdf.open(pdf)
        images = sum(len(p.get_images()) for p in doc)
        expected = sum("image/png" in o.get("data", {}) for c in code_cells(read_nb((NB_OUT / f"{name}.ipynb").read_text(encoding="utf-8")))
                       for o in c["outputs"])
        print(f"{name}: {len(doc)} páginas, {images} imagens (o notebook tem {expected}), {pdf.stat().st_size / 1e6:.1f} MB"
              + ("  <-- VER" if images < expected else ""), flush=True)


# ---------------------------------------------------------------- montar
LEIA_ME = """# Entrega ECAC 2026/27: Music Emotion Recognition

Emerson Neto, Gonçalo Bento, Martim Soares. Código do commit `{commit}`.

| pasta ou ficheiro | o que é |
|---|---|
| `relatorio.pdf` | o relatório (fontes em `report/`) |
| `notebooks/` | os 17 notebooks executados, com os outputs guardados |
| `notebooks_pdf/` | os mesmos notebooks em PDF |
| `src/ecac/` | o código partilhado que os notebooks importam |
| `16_deployment/` | a aplicação da secção 16, com o pipeline ajustado (`model.joblib`) |
| `reports/` | as tabelas e as figuras que os notebooks escrevem e o relatório usa |
| `docs/decisoes.md` | as decisões numeradas que o relatório cita (por exemplo, #67) |
| `references/ECAC_pretrained_extractors/` | os extratores dados pelo professor (10.2), sem alterações |

O dataset não vai incluído: copiá-lo para `data/` (ver `data/README.md`) ou apontar a variável `ECAC_DATA`.

## Instalar (Python 3.14)

    python -m venv .venv
    .venv\\Scripts\\activate            (macOS: source .venv/bin/activate)
    pip install -r requirements-lock.txt
    pip install -e .
    python -m ecac.check_data

## Ordem de execução

1. Vetores pré-treinados da 10.2 (uma vez, cerca de 50 min), na pasta `references/ECAC_pretrained_extractors/`:
   `python -m ecac_extractors extract --media <pasta de dados> --out <raiz>/artifacts/features/pretrained --audio-tags`
2. Os notebooks, por esta ordem (`python tools/entrega.py correr`, num clone com git, ou um a um):
   {order}.
   O 12 é o mais longo (cerca de 5 h). Duração de cada um na nossa máquina: {times}.
3. O léxico de Warriner (10b) descarrega-se sozinho na primeira corrida: não tem licença para ser redistribuído.

## Aplicação (secção 16)

    cd 16_deployment
    streamlit run app.py --server.address 127.0.0.1

O `model.joblib` é o estimador que o notebook 14 ajustou. `python demo_16_3.py` repete as dez músicas da 16.3
(precisa dos notebooks 06, 10 e 14 já corridos). Ver `16_deployment/README.md`.
"""


def assemble(simulate: bool) -> None:
    report_pdf, model = ROOT / "report" / "build" / "main.pdf", ROOT / "16_deployment" / "model.joblib"
    plan: dict[str, bytes | Path] = {}
    files = git("ls-tree", "-r", "--name-only", "HEAD", "--", *VERSIONED).splitlines()
    archive = zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", "HEAD", "--", *VERSIONED, binary=True)))
    for f in files:
        plan[f] = archive.read(f)
    # tabelas e figuras: as desta corrida, que são as que os notebooks executados mostram
    for f in [f for f in files if f.startswith("reports/")]:
        plan[f] = ROOT / f
    for name in ORDER:
        plan[f"notebooks/{name}.ipynb"] = NB_OUT / f"{name}.ipynb"
        plan[f"notebooks_pdf/{name}.pdf"] = PDF_OUT / f"{name}.pdf"
    plan["16_deployment/model.joblib"], plan["relatorio.pdf"] = model, report_pdf
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    plan["LEIA-ME.md"] = LEIA_ME.format(
        commit=git("rev-parse", "--short", "HEAD"), order=", ".join(n.split("_")[0] for n in ORDER),
        times=", ".join(f"{n.split('_')[0]} {state[n]['minutos']:.0f} min" for n in ORDER if n in state) or "por medir"
    ).encode("utf-8")

    bad = [f for f in plan if FORBIDDEN.search(f) and not f.startswith(("src/", "references/ECAC_pretrained_extractors/"))]
    missing = [f for f, v in plan.items() if isinstance(v, Path) and not v.exists()]
    sizes: dict[str, int] = {}
    for f, v in plan.items():
        if f not in missing:
            sizes[f.split("/")[0]] = sizes.get(f.split("/")[0], 0) + (v.stat().st_size if isinstance(v, Path) else len(v))
    for k, v in sorted(sizes.items(), key=lambda kv: -kv[1]):
        print(f"  {v / 1e6:7.2f} MB  {k}")
    print(f"  {sum(sizes.values()) / 1e6:7.2f} MB  total, {len(plan) - len(missing)} ficheiros")
    if bad:
        sys.exit(f"NÃO PODEM ENTRAR: {bad}")
    if missing:
        print(f"em falta: {len(missing)}: {missing[:6]}{' …' if len(missing) > 6 else ''}")
    if simulate:
        return
    if missing:
        sys.exit("pacote incompleto: nada foi escrito")
    if PACK.exists():
        shutil.rmtree(PACK)
    for f, v in plan.items():
        target = PACK / f
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(v.read_bytes() if isinstance(v, Path) else v)
    zip_path = shutil.make_archive(str(PACK), "zip", OUT, PACK.name)
    print(f"escrito: {zip_path} ({Path(zip_path).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")      # o terminal do Windows é cp1252
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("passo", choices=["correr", "verificar", "pdf", "montar"])
    ap.add_argument("--so", help="prefixos separados por vírgulas, por exemplo 04,10a")
    ap.add_argument("--retomar-12", action="store_true", help="a grelha caiu a meio: RESUME = True no 12")
    ap.add_argument("--simular", action="store_true", help="montar: só mostrar o conteúdo e o tamanho")
    args = ap.parse_args()
    only = args.so.split(",") if args.so else None
    if args.passo == "correr":
        run(only, args.retomar_12)
    elif args.passo == "verificar":
        sys.exit(0 if verify() else 1)
    elif args.passo == "pdf":
        to_pdf(only)
    else:
        assemble(args.simular)

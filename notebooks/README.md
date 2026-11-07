# Notebooks

Um notebook por bloco do enunciado, numerado. **Um único dono por notebook** (evita conflitos
de merge, que em `.ipynb` são dolorosos). Quem não é dono abre um issue ou um PR pequeno.

| notebook | secções | dono (proposta) |
|---|---|---|
| `01_data_understanding.ipynb` | 1, 2 | Emerson |
| `02_eda.ipynb` | 3 | Emerson |
| `03_duplicates.ipynb` | 4.1 | Emerson |
| `04_missing_errors.ipynb` | 4.2, 4.3 | Gonçalo |
| `05_outliers_media.ipynb` | 4.4, 4.5 | Martim |
| `06_clean_dataset.ipynb` | 4.6, 5 | Gonçalo |
| `07_cleaning_eval.ipynb` | 6 | Gonçalo |
| `08_baseline_protocol.ipynb` | 7, 8 (Exp. 1) | Emerson |
| `09_preprocessing.ipynb` | 9 (Exp. 2) | Martim |
| `10a_features_audio.ipynb` | 10.1/10.2 áudio | Martim |
| `10b_features_lyrics.ipynb` | 10.1/10.2 letras, 10.5 | Gonçalo |
| `10c_features_cover.ipynb` | 10.1/10.2 capas | Emerson |
| `11_selection_transform.ipynb` | 11 | Emerson |
| `12_grid.ipynb` | 12 (Exp. 3, 4) | todos (corre Emerson) |
| `13_balancing.ipynb` | 13 (Exp. 5) | Gonçalo |
| `14_final_test.ipynb` | 14 | Martim |
| `15_interpretation.ipynb` | 15 | Gonçalo |
| `16_deployment/` | 16 | Martim |

## Regras
- Código reutilizado por mais de um notebook vai para `src/ecac/` e é importado.
- Notebooks escrevem resultados intermédios em `artifacts/` (ignorado pelo git) e figuras
  finais em `reports/figures/`. O notebook seguinte **lê** de lá; não volta a recalcular —
  mas confirma primeiro que o que está lá foi produzido pelo código atual, e não por uma
  versão anterior (ver `CLAUDE.md`, "`artifacts/` é estado local").
- Primeira célula de cada notebook:
  ```python
  %load_ext autoreload
  %autoreload 2
  from ecac.config import *
  import numpy as np; np.random.seed(SEED)
  ```
- Antes de abrir PR: `Kernel → Restart & Run All` tem de correr sem erros. **Se o notebook
  escrever caches em `artifacts/`, tirá-las de sítio antes de correr**: senão o ramo `else`
  que as calcula nunca é executado e um erro lá dentro só aparece a quem clonar de raiz.

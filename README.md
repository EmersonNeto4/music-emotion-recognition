# Music Emotion Recognition: feature engineering for a fixed kNN

Predicting the **emotion quadrant** of a song (Q1–Q4 of Russell's valence–arousal plane) from its
**audio** (30 s clip), **lyrics**, **album cover** and **metadata**, on a deliberately corrupted version
of the MERGE Bimodal Complete dataset (1323 songs). The classifier is fixed (**kNN**): the whole project
is what comes before it (cleaning, representations, feature selection and transformation, balancing),
with every decision tested as a controlled experiment that changes one thing at a time.

Group project for **Feature Engineering for Machine Learning (ECAC)**, BSc in Artificial Intelligence and
Data Science (LIACD), University of Coimbra, 2026/27.

**Result:** on the 409 held-out test songs, macro F1 **0.758** (accuracy 0.829; 95% bootstrap CI
[0.708, 0.804]) with engineered features → LDA (3 components) → kNN (*k* = 21). The test set was
split off before any analysis and used once, in section 14.

## Authors

- **Emerson Neto** ([@EmersonNeto4](https://github.com/EmersonNeto4))
- **Gonçalo Bento** ([@bentoagoncalo-lgtm](https://github.com/bentoagoncalo-lgtm))
- **Martim Soares** ([@martimsoares9](https://github.com/martimsoares9))

### What I did

Each notebook follows one section of the project brief and has an owner (`notebooks/README.md`).
Mine were:

- `01_data_understanding`, `02_eda`, `03_duplicates`: understanding the corrupted data, exploratory
  analysis and duplicate detection.
- `08_baseline_protocol`: the evaluation protocol (grouped cross-validation, everything fitted inside
  each fold) and the baseline, Experiment 1.
- `10c_features_cover`: hand-crafted and pretrained (ResNet-50) features from the album covers.
- `11_selection_transform`: feature selection (filter, wrapper and embedded methods, with the selector
  inside each fold) and transformation.
- `12_grid`: the final grid of representations × transformations (Experiments 3 and 4), which I ran
  for the group.
- Shared code in `src/ecac/` and the report, together with Gonçalo and Martim.

Gonçalo owned missing values and errors, the clean dataset, cleaning evaluation, lyrics features,
balancing and interpretation; Martim owned outliers and media checks, preprocessing, audio features,
the final test and the deployment app.

## Pipeline

```text
 metadata.csv ─┐
 audio (mp3) ──┤   cleaning          representations            selection /        fixed
 lyrics (txt) ─┼─▶ duplicates,  ─▶  hand-crafted + pretrained ─▶ transformation ─▶  kNN  ─▶ Q1..Q4
 covers (jpg) ─┘   missing,         (CNN14, MiniLM, ResNet-50)   (filters, PCA,
                   outliers                                       LDA), balancing
        everything fitted inside each CV fold (src/ecac/evaluation.py) · test set untouched until §14
```

A Streamlit app (`16_deployment/`) loads the final model and predicts the quadrant of a new song.

## Stack

Python 3.14 · scikit-learn · imbalanced-learn · pandas · librosa · NLTK · scikit-image / Pillow ·
PyTorch (pretrained extractors) · sentence-transformers · Streamlit · Jupyter · LaTeX.

## Repository structure

```text
src/ecac/          shared code: config, data loading, test split, evaluation protocol, features
notebooks/         one notebook per section of the brief (01–15); map in notebooks/README.md
16_deployment/     Streamlit app for section 16 (adapted from the course's base app, see Credits)
reports/           final figures and tables
report/            the report (LaTeX)
docs/              decision log, leakage list (2.3), defence notes, README.pt.md (original README)
references/ECAC_pretrained_extractors/   pretrained feature extractors provided by the course (see Credits)
tests/             tests of the evaluation protocol and of the deployment app
data/              local dataset, not versioned (see data/README.md)
```

## How to run

```bash
python -m venv .venv               # Python 3.14
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .                   # makes `import ecac` available to the notebooks
```

1. **Get the data.** The dataset is not in the repository (CC BY-NC 4.0, several GB of audio). The
   corrupted version was distributed with the course. Put it in `data/` as described in
   [data/README.md](data/README.md), or point the `ECAC_DATA` environment variable to it, and check the
   copy with `python -m ecac.check_data`.
2. **Run the notebooks in order** (`01` → `15`). The pretrained extractors download their weights
   (about 520 MB) to `~/.cache/ecac_extractors` on first use.
3. **Deployment app:** inside `16_deployment/`, run `python student_pipeline.py` once to train and save
   the model, then `streamlit run app.py --server.address 127.0.0.1` (details in `16_deployment/README.md`).
4. **Report:** `report/main.tex`, compiled with `latexmk` (see `report/README.md`).

## Credits

- **Dataset:** MERGE Bimodal Complete (Louro et al., 2024), CC BY-NC 4.0,
  <https://doi.org/10.5281/zenodo.13939205>. The course used a corrupted version of it for this project.
  Not redistributed here.
- **Pretrained extractors** (`references/ECAC_pretrained_extractors/`): written and provided by the ECAC
  teaching staff and kept unchanged because `src/ecac/pretrained.py` imports them. They wrap
  CNN14 from PANNs (Kong et al., MIT licence, see `ecac_extractors/PANNS_LICENSE.txt`),
  `sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0) and torchvision's ResNet-50 (BSD-3-Clause).
- **Deployment app:** `16_deployment/app.py` and `contract.py` are adapted from the base Streamlit app
  provided by the teaching staff. `student_pipeline.py` started as a copy of the course's template and
  was rewritten by the group.
- Project brief, slides and class notes: ECAC teaching staff, University of Coimbra (not included).

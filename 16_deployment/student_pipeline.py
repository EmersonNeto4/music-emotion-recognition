"""O pipeline final do projeto, ligado à aplicação base da secção 16.

Cópia alterada de `references/base_app/student_pipeline.py` (a original não se edita). O que mudou
face ao protótipo, e porquê, está na 16.2 do relatório e no `docs/defesa.md`:

1. **Caminhos por `ecac.config`** em vez da árvore `dataset/build/MERGE_ECAC/...` que a app esperava:
   é onde os nossos dados estão, e cumpre a regra multiplataforma (os dados podem até estar noutra
   pasta, via `ECAC_DATA`).
2. **As quatro funções de features delegam em `ecac.serving`**, que calcula as 80 colunas de uma
   música com os mesmos nomes da matriz de treino. A app liga as features ao modelo **por nome**
   (`row.get(name, np.nan)`), por isso um nome trocado não dá erro: dá uma previsão diferente.
3. **O `feature_row` passa o `Title` às letras.** A `title_mentions` conta o título dentro da letra e
   sem ele fica a 0 em todas as músicas, sem aviso. O contrato da app deixa mudar o corpo do
   `feature_row`, e é isso que se faz.
4. **O `train` não ajusta nas linhas cruas.** O da app ficava com as 18 cópias exactas (#10), as 17
   que partilham gravação ou canção com o teste (#14) e os erros que a 4.3 repara. A 16.3 pede
   previsões *idênticas* às do notebook, o que obriga ao mesmo modelo: por omissão usa-se o
   estimador que o notebook 14 gravou, e só se o ficheiro não existir é que se reajusta a partir das
   nossas regras.

Nada aqui ajusta nada: tudo o que aprende dos dados está dentro do pipeline guardado (regra 2).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ecac import serving
from ecac.config import ARTIFACTS, AUDIO, COVERS, ECAC, LYRICS
from ecac.data import load_cleaned_dataset, split_test
from ecac.grid import LDA_DIM, cell_pipeline
from ecac.selection import engineered_data

QUADRANTS = ("Q1", "Q2", "Q3", "Q4")

_HERE = Path(__file__).resolve().parent
METADATA_CSV = ECAC / "metadata.csv"          # o `contract.load_examples` lê isto
TEST_CSV = ECAC / "test_songs.csv"
MODEL_PATH = _HERE / "model.joblib"
NOTEBOOK_BUNDLE = ARTIFACTS / "14_modelo_final.joblib"

# os hiperparâmetros escolhidos **uma vez** nos folds do protocolo da 8, em dev (14.2). Só se usam no
# caminho de reajuste, quando o ficheiro do notebook não existe.
FINAL_PARAMS = {"knn__n_neighbors": 21, "knn__metric": "euclidean", "knn__weights": "uniform"}


def _media(folder: Path, song_id, suffix: str) -> Path | None:
    """Ficheiro desta música em Q1..Q4, ou None. A pasta `Q?` nunca se lê como informação (#5)."""
    song_id = "" if song_id is None else str(song_id).strip()
    if not song_id:
        return None
    hits = sorted(folder.glob(f"Q?/{song_id}{suffix}"))
    return hits[0] if hits else None


# === STUDENT: as quatro funções de features. Delegam na `ecac.serving`, que é código partilhado e
# testável fora da app; aqui ficam só as assinaturas que o `feature_row` chama.
def metadata_features(metadata: dict | None) -> dict:
    """As 8 colunas de metadados que entram como features (#9), em texto e já com as regras de 4.3.

    Escolhidas por lista do que entra: o menu da app manda a linha inteira do `metadata.csv`,
    incluindo `MoodsAll`, `Moods`, `Themes` e `Relevance` — as colunas de fuga que a decisão 9 tirou.
    """
    return serving.metadata_row(metadata)


def audio_features(audio_path=None) -> dict:
    """As 22 features de áudio da 10.1. Lê sempre a 22 050 Hz mono (#48)."""
    return serving.audio_row(audio_path)


def lyric_features(lyrics_path=None, title: str = "") -> dict:
    """As 22 features das letras da 10.1, mais o `lyrics_text` do TF-IDF. Precisa do título."""
    return serving.lyrics_row(lyrics_path, title)


def cover_features(cover_path=None) -> dict:
    """As 27 features das capas da 10.1."""
    return serving.cover_features_row(cover_path)


def feature_row(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    """Uma música, nas 80 colunas de entrada do pipeline.

    O corpo muda face ao protótipo para passar o `Title` às letras; os argumentos são os da app.
    """
    return serving.song_features(metadata, audio_path, lyrics_path, cover_path)


# === STUDENT: o modelo. É o pipeline da decisão 67 (engenheiradas → LDA a 3 → kNN), com a imputação,
# a padronização, o vocabulário do TF-IDF, as tags e a LDA lá dentro.
def make_pipeline(blocks: dict | None = None):
    """O pipeline da #67. `blocks` é `{domínio: [colunas]}`, como o `engineered_data` o devolve."""
    if blocks is None:
        _, blocks = engineered_data(load_cleaned_dataset().head(1))
    pipe = cell_pipeline("engineered", "lda", LDA_DIM, blocks)
    pipe.set_params(**FINAL_PARAMS)
    return pipe


def train(metadata_csv=None, test_csv=None, model_path=None) -> Path:
    """Grava `model.joblib`. Os argumentos são os da app; o corpo é nosso.

    **Por omissão copia o estimador que o notebook 14 gravou.** A 16.3 pede que cada transformação
    corra outra vez "with the same fitted parameters": com o ficheiro do notebook isso é verdade por
    construção, e não uma coincidência entre dois ajustes que teríamos de esperar que batesse.

    Sem esse ficheiro (quem clona o repositório não tem `artifacts/`, que não é versionado), reajusta
    a partir das nossas 896 músicas limpas, com os hiperparâmetros da 14.2. Dá o mesmo modelo desde
    que o ambiente seja o do `requirements-lock.txt`.
    """
    model_path = Path(model_path or MODEL_PATH)
    if NOTEBOOK_BUNDLE.is_file():
        shutil.copyfile(NOTEBOOK_BUNDLE, model_path)
        bundle = joblib.load(model_path)
        print(f"copiado de {NOTEBOOK_BUNDLE} ({len(bundle['columns'])} colunas, "
              f"scikit-learn {bundle.get('sklearn', '?')})")
        return model_path

    songs = load_cleaned_dataset()
    dev, test = split_test(songs)
    X_all, blocks = engineered_data(songs)
    is_test = songs.Audio_Song.isin(set(test.Audio_Song)).to_numpy()
    X_dev, y_dev = X_all[~is_test].reset_index(drop=True), dev.Quadrant.to_numpy()
    pipe = make_pipeline(blocks).fit(X_dev, y_dev)
    joblib.dump({"pipeline": pipe, "columns": list(X_dev.columns),
                 "classes": list(pipe.classes_)}, model_path)
    print(f"reajustado nas {len(y_dev)} músicas limpas ({X_dev.shape[1]} colunas)")
    return model_path


def predict(metadata, audio_path=None, lyrics_path=None, cover_path=None, model_path=None) -> dict:
    """Carrega o modelo guardado e pontua uma música. Não ajusta nada."""
    model_path = Path(model_path or MODEL_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Não há modelo em {model_path}. Corre primeiro `python student_pipeline.py`."
        )
    bundle = joblib.load(model_path)
    pipe, columns = bundle["pipeline"], list(bundle["columns"])
    row = feature_row(metadata, audio_path, lyrics_path, cover_path)
    serving.check_columns(row, columns)       # falha aqui, com o nome da coluna, e não com uma previsão errada
    vector = pd.DataFrame([{c: row.get(c, np.nan) for c in columns}])
    quadrant = str(pipe.predict(vector)[0])
    probabilities = {q: 0.0 for q in QUADRANTS}
    for nome, p in zip(pipe.classes_, pipe.predict_proba(vector)[0]):
        if str(nome) in probabilities:
            probabilities[str(nome)] = float(p)
    return {"quadrant": quadrant, "probabilities": probabilities}


def song_media(audio_song: str, lyric_song: str | None = None) -> dict:
    """Caminhos dos três ficheiros de uma música do dataset, para a demonstração da 16.3."""
    return {"audio_path": _media(AUDIO, audio_song, ".mp3"),
            "lyrics_path": _media(LYRICS, lyric_song or audio_song, ".txt"),
            "cover_path": _media(COVERS, audio_song, ".jpg")}


if __name__ == "__main__":
    # Treinar o módulo importado, e não este: uma classe definida aqui ficaria gravada como
    # __main__.X e a página não a conseguiria abrir (aviso do README da app).
    import student_pipeline

    print(f"escrito {student_pipeline.train()}")

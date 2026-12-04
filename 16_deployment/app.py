"""Collect a song and call student_pipeline.predict. This file never fits a model.
"""

from __future__ import annotations

import tempfile
import traceback
from pathlib import Path

import pandas as pd
import streamlit as st

import contract

st.set_page_config(page_title="Song quadrant", layout="wide")
st.title("Song Quadrant Prediction")
st.write(
    "This application collects a song's metadata, plus an audio file, a lyrics file and a cover, "
    "and predicts the **emotion quadrant** of Russell's circumplex that the song belongs to."
)

# O que cada quadrante quer dizer. A definição dos eixos é a do `DATA_DICTIONARY.md` do dataset; os
# adjectivos são **exemplos** do que costuma cair em cada quadrante, e vão marcados como tal porque o
# modelo prevê o quadrante e não a palavra. Sem isto a página devolve "Q1" e mais nada, o que não é
# uma resposta para quem não conhece o plano de Russell.
QUADRANT_MEANING = {
    "Q1": ("high arousal, positive valence", "energetic and upbeat — e.g. happy, excited"),
    "Q2": ("high arousal, negative valence", "energetic and dark — e.g. angry, tense"),
    "Q3": ("low arousal, negative valence", "subdued and dark — e.g. sad, melancholic"),
    "Q4": ("low arousal, positive valence", "subdued and warm — e.g. calm, tender"),
}

with st.expander("What do Q1 to Q4 mean?"):
    st.write(
        "Russell's circumplex places an emotion on two axes: **arousal** (how much energy) and "
        "**valence** (how positive). The four quadrants are the four combinations. The adjectives "
        "are examples of what tends to fall in each quadrant, not the model's output — the model "
        "predicts the quadrant."
    )
    st.dataframe(
        pd.DataFrame(
            [{"quadrant": q, "axes": axes, "typically": example}
             for q, (axes, example) in QUADRANT_MEANING.items()]
        ),
        hide_index=True,
        width="stretch",
    )

def _save_upload(uploaded, directory: Path, prefix: str) -> Path:
    original = Path(uploaded.name).name or prefix
    target = directory / f"{prefix}_{original}"
    target.write_bytes(uploaded.getvalue())
    return target



def _show_prediction(payload: dict) -> None:
    error = payload.get("error")
    if error:
        st.error("predict raised an exception.")
        st.code(error)
    else:
        result = payload["result"]
        quadrant_text = contract.quadrant_text(result)
        probabilities = contract.probability_dict(result.get("probabilities"))
        # o quadrante com o que ele quer dizer ao lado: "Q1" sozinho não é uma resposta
        significado = QUADRANT_MEANING.get(quadrant_text)
        st.metric("Predicted Quadrant", quadrant_text,
                  help="Russell's circumplex: see 'What do Q1 to Q4 mean?' above.")
        if significado:
            axes, exemplo = significado
            st.markdown(f"**{quadrant_text} — {axes}.** Typically {exemplo}.")
        st.write("Prediction probabilities")
        if probabilities is None:
            st.write("not returned")
        else:
            slots = st.columns(len(probabilities))
            for slot, (name, value) in zip(slots, probabilities.items()):
                share = min(max(float(value), 0.0), 1.0)
                slot.metric(name, f"{share:.0%}")
                slot.progress(share)
                slot.caption(QUADRANT_MEANING[name][0] if name in QUADRANT_MEANING else "")
                if name == quadrant_text:
                    slot.caption("**predicted**")
        extra = {key: value for key, value in result.items() if key not in ("quadrant", "probabilities")}
        if extra:
            st.write("Also returned")
            st.json(_jsonable(extra))
    supplied, absent = payload["supplied"], payload["absent"]
    left, right = st.columns(2)
    with left:
        st.write("Supplied")
        st.dataframe(pd.DataFrame(supplied, columns=["input", "value"]), hide_index=True, width="stretch")
    with right:
        st.write("Absent")
        st.dataframe(pd.DataFrame({"input": absent}), hide_index=True, width="stretch")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _apply_observation(examples: pd.DataFrame, labels: list[str], choice: str) -> None:
    """Write the chosen song into the fields before those widgets are created."""
    if st.session_state.get("_applied_observation") == choice:
        return
    st.session_state["_applied_observation"] = choice
    if choice == contract.TYPE_FIELDS:
        filled = {field: "" for field in contract.METADATA_FIELDS}
    else:
        filled = examples.iloc[labels.index(choice)].to_dict()
    for field in contract.METADATA_FIELDS:
        st.session_state[f"meta_{field}"] = "" if filled.get(field) is None else str(filled.get(field, ""))


examples = contract.load_examples()
labels = contract.observation_labels(examples)
choice = st.selectbox(
    "Observation",
    [contract.TYPE_FIELDS, *labels],
    key="observation",
)
st.caption(
    "Choose a song to test the model. The boxes are the only fields you edit; they are the "
    "metadata columns the model uses. The rest of that song's row is sent as well, except the "
    "quadrant. The audio, lyrics and cover are files you upload — without them the prediction "
    "still runs, from the metadata alone, and it can differ."
)
_apply_observation(examples, labels, choice)

with st.form("predict_song"):
    values = {}
    left, right = st.columns(2)
    for index, field in enumerate(contract.METADATA_FIELDS):
        column = left if index % 2 == 0 else right
        with column:
            values[field] = st.text_input(field, key=f"meta_{field}")
    audio_col, lyrics_col, cover_col = st.columns(3)
    with audio_col:
        audio_file = st.file_uploader("Audio file", type=["mp3"], key="audio_file")
    with lyrics_col:
        lyrics_file = st.file_uploader("Lyrics file", type=["txt"], key="lyrics_file")
    with cover_col:
        cover_file = st.file_uploader("Cover image", type=["jpg", "jpeg", "png"], key="cover_file")
    submitted = st.form_submit_button("Predict")

if submitted:
    with tempfile.TemporaryDirectory(prefix="ecac-song-") as temporary:
        directory = Path(temporary)
        audio_path = _save_upload(audio_file, directory, "audio") if audio_file is not None else None
        lyrics_path = _save_upload(lyrics_file, directory, "lyrics") if lyrics_file is not None else None
        cover_path = _save_upload(cover_file, directory, "cover") if cover_file is not None else None
        record = {} if choice == contract.TYPE_FIELDS else examples.iloc[labels.index(choice)].to_dict()
        metadata = contract.prediction_metadata(record, values)
        labels_for_files = {
            "audio file": audio_file.name if audio_file is not None else None,
            "lyrics file": lyrics_file.name if lyrics_file is not None else None,
            "cover image": cover_file.name if cover_file is not None else None,
        }
        supplied, absent = contract.receipt(metadata, audio_path, lyrics_path, cover_path, labels_for_files)
        try:
            result = contract.predict(metadata, audio_path, lyrics_path, cover_path)
            error = None
        except Exception:
            result = None
            error = traceback.format_exc()
    st.session_state["prediction"] = {
        "result": result,
        "error": error,
        "supplied": supplied,
        "absent": absent,
    }

if "prediction" in st.session_state:
    _show_prediction(st.session_state["prediction"])

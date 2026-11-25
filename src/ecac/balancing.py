"""Secção 13 (Exp. 5): balanceamento de classes.

Duas peças, usadas pelo notebook 13:

**O teto** ("*the training data with the subsampled classes restored from merge_original/ and cleaned like
the rest*"). As músicas repostas são as linhas do `merge_original/metadata.csv` cujo id não está no
dataset danificado (893: Q2 505, Q4 388, como no `IMBALANCE.md`). Do original só se usam essas linhas: os
valores das músicas que já estão no dataset nunca são lidos (seria usar o original como verdade sobre a
limpeza, que é o papel do `truth/` na secção 6). As repostas passam pelas regras da limpeza:

- **4.1** (`clean_restored`): sai a que partilha gravação ou canção com uma música de **teste** (decisão
  #14: nenhuma versão de uma música de teste no treino); a que é a mesma gravação de uma música de **dev**
  (#17); as repetidas entre si (#10, e #17 entre repostas: fica a mais completa);
- **4.2/4.3**: `fix_errors` e as 8 colunas da #9, como no notebook 06; a imputação fica no pipeline.

Depois, `restored_links` diz a que grupos de dev cada reposta está ligada (mesmo artista, gravação, canção
ou capa: as regras do grupo da CV da 4.1, sem mudar os grupos de dev). É o `links` do
`ecac.evaluation.evaluate(..., extra=...)`, que as põe só no treino de cada fold, e só quando nenhum desses
grupos está na validação. Nada é reposto no teste.

**O outro remédio** (`PriorKNN`): o kNN com os votos corrigidos pelas proporções das classes no treino.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from .cleaning import fix_errors
from .config import DATA
from .data import load_metadata
from .duplicates import _completeness, build_groups, cover_md5, find_pairs
from .imputation import NUMERIC, TAGS

ORIGINAL = DATA / "merge_original" / "metadata.csv"
ID_COLS = ["Audio_Song", "Lyric_Song", "Quadrant", "Artist", "Title"]   # as do notebook 06, sem o `group`
FIRM = ("same_recording", "same_song")


def restored_metadata() -> pd.DataFrame:
    """As linhas do `merge_original/` que não estão no dataset danificado, tal como estão (texto)."""
    original = load_metadata(ORIGINAL)
    return original[~original.Audio_Song.isin(set(load_metadata().Audio_Song))].reset_index(drop=True)


def clean_restored(restored: pd.DataFrame, songs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """As repostas limpas "like the rest": `(limpas, saídas, pares)`.

    `songs` é o dataset limpo (dev e teste, `ecac.data.load_cleaned_dataset`), contra o qual se procuram as
    versões e as gravações repetidas. `saídas` diz que reposta saiu e porquê; `pares` são os pares
    candidatos da 4.1 (reutilizados por `restored_links`)."""
    from .data import test_ids
    uniq = restored.drop_duplicates().reset_index(drop=True)                   # #10: linhas idênticas
    test = set(test_ids())
    combo = pd.concat([
        songs[["Audio_Song", "Lyric_Song", "Artist", "Title"]].assign(
            part=np.where(songs.Audio_Song.isin(test), "test", "dev")),
        uniq[["Audio_Song", "Lyric_Song", "Artist", "Title"]].assign(part="restored"),
    ], ignore_index=True)
    pairs = find_pairs(combo)
    firm = pairs[pairs.kind.isin(FIRM)]

    out = {}
    for r in firm.itertuples():
        parts = {r.part_a, r.part_b}
        if "restored" not in parts:
            continue
        mine, other = ((r.Audio_Song_a, r.Audio_Song_b) if r.part_a == "restored"
                       else (r.Audio_Song_b, r.Audio_Song_a))
        if parts == {"restored", "test"}:
            out.setdefault(mine, ("versão de uma música de teste (#14)", other))
        elif parts == {"restored", "dev"} and r.kind == "same_recording":
            out.setdefault(mine, ("mesma gravação que uma música de dev (#17)", other))
    by_id = uniq.set_index("Audio_Song")
    for r in firm[(firm.part_a == "restored") & (firm.part_b == "restored")
                  & (firm.kind == "same_recording")].itertuples():
        a, b = r.Audio_Song_a, r.Audio_Song_b
        if a in out or b in out:
            continue
        keep, drop = sorted([a, b], key=lambda x: (-_completeness(by_id.loc[x]), x))
        out[drop] = ("mesma gravação que outra reposta (#17)", keep)
    dropped = pd.DataFrame([(k, *v) for k, v in out.items()], columns=["Audio_Song", "porquê", "gémea"])

    kept = uniq[~uniq.Audio_Song.isin(dropped.Audio_Song)]
    clean = fix_errors(kept)[ID_COLS + NUMERIC + TAGS].fillna("").reset_index(drop=True)
    return clean, dropped, pairs


def restored_links(restored: pd.DataFrame, dev: pd.DataFrame, pairs: pd.DataFrame) -> list[frozenset]:
    """Para cada reposta (pela ordem de `restored`), o conjunto dos grupos de dev a que está ligada.

    Os grupos calculam-se com as regras da 4.1 (`build_groups`: artista normalizado, gravação, canção,
    capa) sobre dev e repostas juntos; cada reposta fica ligada a todos os grupos de dev do seu componente.
    Os grupos de dev não mudam: se uma reposta ligar dois grupos de dev, fica ligada aos dois, e sai do
    treino quando qualquer um deles está na validação."""
    cols = ["Audio_Song", "Artist"]
    combo = pd.concat([dev[cols], restored[cols]], ignore_index=True)
    ids = set(combo.Audio_Song)
    sub = pairs[pairs.Audio_Song_a.isin(ids) & pairs.Audio_Song_b.isin(ids)]
    comp = build_groups(combo, sub, covers=cover_md5(combo.Audio_Song))
    dev_groups = dev.set_index("Audio_Song").group
    by_comp = dev_groups.groupby(comp.reindex(dev_groups.index).to_numpy()).agg(lambda g: frozenset(g.tolist()))
    return [by_comp.get(comp[a], frozenset()) for a in restored.Audio_Song]


def restored_media(restored: pd.DataFrame, n_jobs: int = -1) -> dict:
    """As matrizes da 10.1 das repostas, com as mesmas funções (nada é ajustado): `{domínio: matriz
    indexada por Audio_Song}`, os domínios de `ecac.selection.MEDIA_FILES`, para `engineered_data(media=)`.
    O áudio é o mais lento (~1 s por música em paralelo)."""
    from .audio import audio_feature_matrix
    from .covers import cover_feature_matrix
    from .lyrics import lyric_feature_matrix
    audio = audio_feature_matrix(restored.Audio_Song, n_jobs=n_jobs)
    audio = audio.set_index("Audio_Song") if "Audio_Song" in audio.columns else audio
    covers = cover_feature_matrix(restored.Audio_Song)
    covers = covers.set_index("Audio_Song") if "Audio_Song" in covers.columns else covers
    return {"áudio": audio, "letras": lyric_feature_matrix(restored), "capas": covers}


class PriorKNN(KNeighborsClassifier):
    """kNN com os votos corrigidos pelas proporções das classes no treino (o "outro remédio" da 13).

    A fração de votos de cada classe entre os vizinhos é dividida pela proporção dessa classe no treino do
    fold, e ganha a maior: um vizinho de Q4 vale tanto como um de Q1. Não cria nem apaga músicas; o que
    aprende (as proporções) aprende no `fit`, só com o treino. Os hiperparâmetros são os do
    `KNeighborsClassifier`, por isso a `KNN_GRID` serve sem mudanças (o passo continua a chamar-se `knn`)."""

    def fit(self, X, y):
        super().fit(X, y)
        counts = pd.Series(np.asarray(y)).value_counts().reindex(self.classes_, fill_value=0).to_numpy()
        self.prior_ = counts / counts.sum()
        return self

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X) / self.prior_, axis=1)]

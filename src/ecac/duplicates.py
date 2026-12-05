"""Deteção de duplicados e grupos de canções (enunciado, secção 4.1).

Três níveis, do mais ao menos "o mesmo":

1. **linha repetida**: todas as colunas iguais (4.1.1);
2. **mesma gravação**: o ficheiro de áudio tem os mesmos bytes (MD5), mesmo com IDs diferentes;
3. **mesma canção**: a letra é (quase) a mesma, mesmo que a gravação seja outra
   (remaster, edit, cover de outro artista).

Nada aqui aprende dos dados: são regras fixas e comparações par a par. Por isso pode correr
sobre dev + teste juntos (4.1.4 pede exatamente isso); o `Quadrant` nunca é usado.
"""
import hashlib
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import sparse

from .config import AUDIO, COVERS, LYRICS

# Limiares da regra "mesma canção" (ver `same_song`). Escolhidos olhando para a lista de
# pares da letra, não calibrados com verdade: ver docs/decisoes.md.
JACCARD_SAME = 0.5      # letra tão parecida que é a mesma, seja qual for o título
JACCARD_WEAK = 0.3      # letra parecida; só conta se o título-base também for igual
MIN_SHARED = 10         # shingles em comum mínimos (letras curtas dão Jaccard ruidoso)


# --------------------------------------------------------------------------- áudio (só como pista)
def audio_profile(path) -> np.ndarray:
    """64 números por faixa: média e desvio de chroma (12) e de MFCC (20), a 22.05 kHz.

    Serve para a *pista* de 4.1.2, não como critério: capta o timbre do género, não a
    identidade da gravação (ver docs/decisoes.md, #11).
    """
    import librosa
    y, sr = librosa.load(path, sr=22050, mono=True)
    ch = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=2048)
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=2048)
    return np.concatenate([ch.mean(1), ch.std(1), mf.mean(1), mf.std(1)])


def audio_profiles(audio_ids, n_jobs: int = 4) -> pd.DataFrame:
    """`audio_profile` de cada `Audio_Song` com mp3 (as outras ficam de fora)."""
    from joblib import Parallel, delayed
    paths = {a: _find(AUDIO, a, "mp3") for a in audio_ids}
    paths = {a: p for a, p in paths.items() if p is not None}
    rows = Parallel(n_jobs=n_jobs)(delayed(audio_profile)(p) for p in paths.values())
    return pd.DataFrame(np.vstack(rows), index=list(paths))


# --------------------------------------------------------------------------- texto
def normalize_text(s: str) -> str:
    """Minúsculas, sem acentos, '&' → 'and', só letras/dígitos, espaços colapsados."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def title_base(title: str) -> str:
    """Título sem o que descreve a *versão*: '(Remastered)', '[Album Edit]', ' - Live'."""
    t = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", title)
    t = re.split(r"\s+-\s+", t)[0]
    return normalize_text(t)


def artist_key(artist: str) -> str:
    """Chave do artista: só diferenças de maiúsculas, acentos, pontuação e espaços, e o artigo
    invertido no fim ('Heptones, The' → 'the heptones'; decisão #37).

    Só se desfaz a inversão de ', The': é a única que aparece no dataset (`Cure, The`,
    `Heptones, The`, `Verve, The`). As outras vírgulas fazem parte do nome e ficam
    (`Earth, Wind & Fire`, `Harry Connick, Jr.`, `10,000 Things`).
    """
    inverted = re.fullmatch(r"(.+?),\s*the", artist.strip(), flags=re.IGNORECASE)
    return normalize_text(f"the {inverted.group(1)}" if inverted else artist)


def merge_artist_keys(keys) -> dict:
    """Junta chaves em que uma é o prefixo da outra, com ≥ 2 palavras ('hank ballard' e
    'hank ballard and the midnighters'). Devolve {chave: chave canónica (a mais curta)}.

    Regra deliberadamente simples: neste dataset dispara 4 vezes e as 4 foram revistas à mão
    (docs/decisoes.md). Noutro dataset poderia juntar artistas diferentes.
    """
    keys = sorted(set(keys), key=lambda k: (len(k), k))
    canon = {k: k for k in keys}
    for i, short in enumerate(keys):
        ts = short.split()
        if len(ts) < 2:
            continue
        for long in keys[i + 1:]:
            if long.split()[:len(ts)] == ts and canon[long] == long:
                canon[long] = canon[short]
    return canon


# --------------------------------------------------------------------------- media
def _find(root, stem, ext):
    hits = sorted(root.glob(f"Q?/{stem}.{ext}"))   # sorted: a ordem do glob difere entre SO
    return hits[0] if hits else None


def audio_md5(audio_ids) -> pd.Series:
    """MD5 do mp3 de cada `Audio_Song`; NaN se a música não tem ficheiro."""
    out = {}
    for a in audio_ids:
        p = _find(AUDIO, a, "mp3")
        out[a] = hashlib.md5(p.read_bytes()).hexdigest() if p else np.nan
    return pd.Series(out, name="md5")


def cover_md5(audio_ids) -> pd.Series:
    """MD5 do jpg da capa de cada `Audio_Song`; NaN se a música não tem capa (4.5.1)."""
    out = {}
    for a in audio_ids:
        p = _find(COVERS, a, "jpg")
        out[a] = hashlib.md5(p.read_bytes()).hexdigest() if p else np.nan
    return pd.Series(out, name="cover_md5")


def lyric_shingles(text: str, n: int = 3) -> set:
    w = re.findall(r"[a-z0-9']+", unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def lyric_pairs(lyric_ids, min_jaccard=JACCARD_WEAK, min_shared=MIN_SHARED) -> pd.DataFrame:
    """Pares de letras com Jaccard de shingles de 3 palavras ≥ `min_jaccard`.

    Matriz esparsa letras × shingles: o produto X·Xᵀ dá, de uma vez, os shingles em comum de
    todos os pares (sem comparar 1323² conjuntos). Colunas: a, b (posições em `lyric_ids`),
    shared, jaccard.
    """
    sets, pos = [], []
    for i, lid in enumerate(lyric_ids):
        p = _find(LYRICS, lid, "txt")
        if p is not None:
            sets.append(lyric_shingles(p.read_text(encoding="utf-8", errors="replace")))
            pos.append(i)
    vocab, r, c = {}, [], []
    for row, s in enumerate(sets):
        for g in s:
            r.append(row)
            c.append(vocab.setdefault(g, len(vocab)))
    X = sparse.csr_matrix((np.ones(len(r), dtype=np.int32), (r, c)), shape=(len(sets), len(vocab)))
    inter = (X @ X.T).tocoo()
    size = np.asarray(X.sum(1)).ravel()
    m = inter.row < inter.col
    a, b, k = inter.row[m], inter.col[m], inter.data[m]
    jac = k / (size[a] + size[b] - k)
    keep = (jac >= min_jaccard) & (k >= min_shared)
    pos = np.array(pos)
    return pd.DataFrame({"a": pos[a[keep]], "b": pos[b[keep]], "shared": k[keep], "jaccard": jac[keep]})


def same_song(jaccard: float, title_a: str, title_b: str) -> bool:
    """Regra 'mesma canção': letra quase igual, ou parecida com o mesmo título-base."""
    if jaccard >= JACCARD_SAME:
        return True
    return jaccard >= JACCARD_WEAK and title_base(title_a) != "" and title_base(title_a) == title_base(title_b)


# --------------------------------------------------------------------------- pares e grupos
def find_pairs(songs: pd.DataFrame) -> pd.DataFrame:
    """Pares candidatos entre músicas distintas (uma linha por `Audio_Song`).

    `songs` precisa de: Audio_Song, Lyric_Song, Artist, Title, part ('dev'|'test').
    Devolve um par por linha com as evidências lado a lado e `kind`:
    'same_recording' (MD5 igual) > 'same_song' (regra same_song) > 'artist_title_only'.
    """
    s = songs.reset_index(drop=True)
    md5 = audio_md5(s.Audio_Song).reindex(s.Audio_Song).to_numpy()
    cand = {}

    lp = lyric_pairs(s.Lyric_Song.tolist())
    for a, b, j in zip(lp.a, lp.b, lp.jaccard):
        cand[(a, b)] = j
    for _, idx in pd.Series(range(len(s))).groupby(md5).groups.items():   # MD5 igual (NaN fica fora)
        idx = list(idx)
        for i, a in enumerate(idx):
            for b in idx[i + 1:]:
                cand.setdefault((a, b), 0.0)
    ak = s.Artist.map(artist_key)
    tk = s.Title.map(normalize_text)
    for _, idx in pd.Series(range(len(s))).groupby([ak, tk]).groups.items():
        idx = list(idx)
        for i, a in enumerate(idx):
            for b in idx[i + 1:]:
                cand.setdefault((a, b), 0.0)

    rows = []
    jac_known = {k: v for k, v in cand.items()}
    for (a, b), j in jac_known.items():
        md5_eq = isinstance(md5[a], str) and md5[a] == md5[b]
        song = same_song(j, s.Title[a], s.Title[b])
        kind = "same_recording" if md5_eq else "same_song" if song else "artist_title_only"
        rows.append(dict(
            Audio_Song_a=s.Audio_Song[a], Audio_Song_b=s.Audio_Song[b],
            Artist_a=s.Artist[a], Title_a=s.Title[a], Artist_b=s.Artist[b], Title_b=s.Title[b],
            part_a=s.part[a], part_b=s.part[b], jaccard=round(j, 3), md5_equal=md5_eq,
            same_artist=ak[a] == ak[b], same_title=tk[a] == tk[b], kind=kind,
            crosses_test=s.part[a] != s.part[b]))
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["kind", "jaccard"], ascending=[True, False]).reset_index(drop=True)
    return out


def build_groups(songs: pd.DataFrame, pairs: pd.DataFrame, covers: pd.Series = None) -> pd.Series:
    """Grupo de CV por canção ∪ artista (decisão B): componentes ligados por
    (a) mesma chave de artista (com `merge_artist_keys`), (b) mesma gravação, (c) mesma canção,
    (d) mesma capa (`covers`: MD5 por `Audio_Song`, de `cover_md5`; decisão #31). Sem `covers`,
    só (a)–(c).

    Devolve uma Series `group` indexada por Audio_Song, com inteiros 0..G-1 por ordem de
    aparição (determinístico).
    """
    ids = songs.Audio_Song.tolist()
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)    # determinístico: ganha o menor id

    keys = songs.Artist.map(artist_key)
    canon = merge_artist_keys(keys)
    first = {}
    for a, k in zip(ids, keys.map(canon)):
        union(first.setdefault(k, a), a)
    for r in pairs[pairs.kind.isin(["same_recording", "same_song"])].itertuples():
        union(r.Audio_Song_a, r.Audio_Song_b)
    if covers is not None:
        same = covers.reindex(ids).dropna()
        for _, members in same.groupby(same).groups.items():   # NaN (sem capa) fica fora
            for a in members[1:]:
                union(members[0], a)

    roots = [find(i) for i in ids]
    code = {r: n for n, r in enumerate(dict.fromkeys(roots))}
    return pd.Series([code[r] for r in roots], index=ids, name="group")


# --------------------------------------------------------------------------- aplicar as regras
_EMPTY = {"", "not_found", "-1", "-1.0"}


def _completeness(row: pd.Series) -> int:
    """Nº de campos com valor (vazio, `not_found` e `-1` contam como em falta)."""
    return int((~row.astype(str).str.strip().isin(_EMPTY)).sum())


def drop_plan(songs: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Que linhas sair e porquê. `songs` tem uma linha por `Audio_Song` e a coluna `part`.

    1. Par (gravação ou canção) que atravessa a fronteira do teste → sai a linha de **dev**
       (`twin_in_test`). O teste nunca perde linhas por esta regra (4.1.4).
    2. Mesma gravação dentro da mesma partição → sai a menos completa; empate: fica o
       menor `Audio_Song` (`same_recording`).
    3. Mesma canção, outra gravação, na mesma partição → ficam as duas (partilham grupo).

    Devolve: Audio_Song, reason, twin (a linha que justifica a saída).
    """
    s = songs.set_index("Audio_Song")
    comp = s.apply(_completeness, axis=1)
    drop = {}
    firm = pairs[pairs.kind.isin(["same_recording", "same_song"])]
    for r in firm[firm.crosses_test].itertuples():
        dev, test = (r.Audio_Song_a, r.Audio_Song_b) if r.part_a == "dev" else (r.Audio_Song_b, r.Audio_Song_a)
        drop.setdefault(dev, ("twin_in_test", test))
    for r in firm[(firm.kind == "same_recording") & ~firm.crosses_test].itertuples():
        a, b = r.Audio_Song_a, r.Audio_Song_b
        if a in drop or b in drop:
            continue
        keep, out = sorted([a, b], key=lambda x: (-comp[x], x))
        drop[out] = ("same_recording", keep)
    return pd.DataFrame([(k, *v) for k, v in drop.items()], columns=["Audio_Song", "reason", "twin"])


def deduplicate(meta: pd.DataFrame, test_ids) -> dict:
    """Aplica 4.1 ao `metadata.csv` completo (dev + teste) e devolve um dicionário:

    - `clean`: músicas que ficam, as colunas originais + `group` (grupo da CV, opção B + capa, #31);
    - `exact`: linhas repetidas retiradas (nível 1);
    - `pairs`: todos os pares candidatos com as evidências;
    - `plan`: linhas retiradas por gémeo/gravação (níveis 2 e fronteira do teste).

    Sem `fit` sobre nada: regras fixas, iguais em dev e teste. O `Quadrant` não é lido.
    """
    uniq = meta.drop_duplicates()
    exact = meta[meta.duplicated(keep="first")]
    uniq = uniq.assign(part=np.where(uniq.Audio_Song.isin(set(test_ids)), "test", "dev")).reset_index(drop=True)
    pairs = find_pairs(uniq)
    plan = drop_plan(uniq, pairs)
    kept = uniq[~uniq.Audio_Song.isin(plan.Audio_Song)].reset_index(drop=True)
    group = build_groups(kept, pairs[pairs.Audio_Song_a.isin(kept.Audio_Song) & pairs.Audio_Song_b.isin(kept.Audio_Song)],
                         covers=cover_md5(kept.Audio_Song))
    clean = kept.drop(columns="part").assign(group=kept.Audio_Song.map(group).to_numpy())
    return dict(clean=clean, exact=exact, pairs=pairs, plan=plan)

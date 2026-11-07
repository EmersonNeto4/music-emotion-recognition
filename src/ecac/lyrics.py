"""Features das letras (secção 10.1, domínio letras) e o texto para o TF-IDF.

Grupos da referência [6] do enunciado (Malheiro et al., 2018): estrutura, estilo, semântica e
conteúdo. Os três primeiros são features engenheiradas que **não aprendem nada dos dados**: cada
uma calcula-se só a partir da própria letra (e do título), com regras e um léxico fixo. Por isso
podem ser calculadas uma vez para dev e teste, e a aplicação da 16 recalcula-as para uma letra
nova com este mesmo código. O conteúdo (bag of words) aprende o vocabulário: é um transformador
(`LyricsText` + `TfidfVectorizer`) que vive dentro do pipeline e é ajustado em cada fold.

Só regex e Python: sem analisadores gramaticais nem modelos para descarregar (a aplicação tem de
correr tudo). O único recurso externo é o léxico de Warriner et al. (2013), referência [4].
"""
import hashlib
import io
import re
import urllib.request
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import EXTERNAL, LYRICS
from .duplicates import title_base

# ----------------------------------------------------------------------------- léxico de Warriner
WARRINER_URL = ("https://static-content.springer.com/esm/art%3A10.3758%2Fs13428-012-0314-x/"
                "MediaObjects/13428_2012_314_MOESM1_ESM.zip")
WARRINER_SHA256 = "5a0db0437ef234219fb899caced5eb3195dbf9f84396637ab4db74c50ca441aa"
WARRINER_CSV = EXTERNAL / "BRM-emot-submit.csv"


def download_warriner() -> None:
    """Descarrega o material suplementar do artigo (Springer), verifica o SHA-256 e extrai só o CSV
    para `data/external/`. O ficheiro não vai para o git: cada um descarrega-o da fonte."""
    raw = urllib.request.urlopen(WARRINER_URL, timeout=60).read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != WARRINER_SHA256:
        raise ValueError(f"o zip descarregado não é o esperado (SHA-256 {digest})")
    WARRINER_CSV.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        WARRINER_CSV.write_bytes(z.read(WARRINER_CSV.name))   # só este ficheiro, pelo nome


@lru_cache(maxsize=1)
def load_warriner() -> pd.DataFrame:
    """Valência, arousal e dominância médios (escala 1–9) por palavra (lema), indexado pela palavra."""
    if not WARRINER_CSV.exists():
        raise FileNotFoundError(f"{WARRINER_CSV} não existe: correr ecac.lyrics.download_warriner()")
    df = pd.read_csv(WARRINER_CSV, usecols=["Word", "V.Mean.Sum", "A.Mean.Sum", "D.Mean.Sum"],
                     keep_default_na=False, encoding="utf-8")
    df.columns = ["word", "valence", "arousal", "dominance"]
    return df.assign(word=df.word.str.lower()).drop_duplicates("word").set_index("word")


def lexicon_lookup(token: str, lexicon) -> str | None:
    """A entrada do léxico para `token`: a própria palavra ou, se não existir, o lema por regras de
    sufixo simples (o léxico só tem lemas: 'loved' → 'love'). None se nenhuma existir."""
    candidates = [token]
    if token.endswith("in'"):
        token = token[:-1] + "g"                          # fallin' → falling
        candidates.append(token)
    for suffix, repl in (("ies", "y"), ("ied", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"),
                         ("ing", ""), ("ing", "e"), ("'s", ""), ("ly", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            candidates.append(token[: -len(suffix)] + repl)
    if re.search(r"(.)\1(ed|ing)$", token):              # stopped → stop, running → run
        candidates.append(re.sub(r"(.)\1(ed|ing)$", r"\1", token))
    return next((c for c in candidates if c in lexicon), None)


# ----------------------------------------------------------------------------- texto
def read_lyrics(lyric_ids) -> pd.Series:
    """Texto de cada `Lyric_Song` (utf-8). A pasta `Q?` do ficheiro **nunca** é lida como informação
    (decisão #5): procura-se o ficheiro pelo nome nas quatro pastas."""
    out = {}
    for i in lyric_ids:
        hits = sorted(LYRICS.glob(f"Q?/{i}.txt"))
        out[i] = hits[0].read_text(encoding="utf-8") if hits else ""
    return pd.Series(out, name="lyrics")


def normalize(text: str) -> str:
    """Apóstrofos e aspas curvas → retos (o `’` partia palavras, ver 6.1), quebras de linha unificadas."""
    return (text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
            .replace("\r\n", "\n").replace("\r", "\n"))


TOKEN = re.compile(r"[a-z]+(?:'[a-z]*)?")


def tokens(text: str) -> list:
    """Palavras em minúsculas; mantém contrações ("don't") e o apóstrofo final ("fallin'")."""
    return TOKEN.findall(normalize(text).lower())


def _lines(text: str) -> list:
    return [l.strip() for l in normalize(text).split("\n") if l.strip()]


def _stanzas(text: str) -> list:
    return [s.strip() for s in re.split(r"\n\s*\n", normalize(text)) if s.strip()]


def _key(s: str) -> str:
    """Forma de comparação de linhas/estrofes: sem maiúsculas, pontuação nem espaços a mais."""
    return " ".join(tokens(s))


def _mattr(words: list, window: int = 50) -> float:
    """Moving-average type-token ratio: diversidade lexical que não depende do comprimento da letra."""
    if len(words) <= window:
        return len(set(words)) / len(words) if words else np.nan
    return float(np.mean([len(set(words[i:i + window])) / window for i in range(len(words) - window + 1)]))


INTERJECTIONS = {"oh", "ooh", "oooh", "ohh", "yeah", "yea", "hey", "uh", "huh", "ah", "ahh", "la", "na",
                 "whoa", "woah", "wo", "yo", "mm", "mmm", "hmm", "ha", "da", "doo", "ay", "eh", "ow", "ooo"}
SLANG = {"gonna", "wanna", "gotta", "ain't", "y'all", "'cause", "cause", "cuz", "lemme", "gimme", "outta",
         "kinda", "ya", "imma", "tryna", "nothin'", "somethin'"}
NEGATIONS = {"not", "no", "never", "nothing", "nobody", "none", "nowhere", "neither", "nor", "without"}
FIRST = {"i", "me", "my", "mine", "myself", "i'm", "i'll", "i've", "i'd"}
SECOND = {"you", "your", "yours", "yourself", "you're", "you'll", "you've", "you'd", "ya"}

# {feature: (grupo, o que mede, como, eixo esperado)}: a tabela de 10.1 sai daqui
FEATURES = {
    "n_words": ("estrutura", "comprimento", "nº de palavras", "arousal"),
    "n_lines": ("estrutura", "comprimento", "nº de linhas não vazias", "arousal"),
    "n_stanzas": ("estrutura", "nº de secções", "blocos separados por linha em branco", "nenhum"),
    "line_repetition": ("estrutura", "repetição", "1 − linhas distintas / linhas (sem maiúsculas nem pontuação)", "arousal"),
    "chorus_ratio": ("estrutura", "refrão", "proporção de estrofes que são repetição de uma estrofe anterior", "arousal"),
    "title_mentions": ("estrutura", "título na letra", "vezes que o título-base (`title_base`) aparece no texto", "arousal"),
    "mattr": ("estilo", "diversidade lexical", "type-token ratio médio em janelas de 50 palavras", "valência"),
    "word_length": ("estilo", "complexidade do vocabulário", "nº médio de letras por palavra", "valência"),
    "exclamations": ("estilo", "ênfase", "`!` por linha", "arousal"),
    "questions": ("estilo", "interrogação", "`?` por linha", "valência"),
    "uppercase": ("estilo", "ênfase gráfica", "palavras de ≥ 2 letras toda em maiúsculas / palavras", "arousal"),
    "interjections": ("estilo", "vocalizações", "interjeições (oh, yeah, hey, la, na…) / palavras", "arousal"),
    "backing_vocals": ("estilo", "vozes de fundo", "linhas com texto entre parênteses / linhas", "arousal"),
    "slang": ("estilo", "registo informal", "contrações e calão (gonna, ain't, fallin'…) / palavras", "arousal"),
    "first_person": ("estilo", "foco no eu", "pronomes da 1.ª pessoa do singular / palavras", "valência"),
    "second_person": ("estilo", "foco no tu", "pronomes da 2.ª pessoa / palavras", "valência"),
    "valence_mean": ("semântica", "valência das palavras", "média da valência de Warriner das palavras cobertas", "valência"),
    "arousal_mean": ("semântica", "arousal das palavras", "média do arousal de Warriner das palavras cobertas", "arousal"),
    "positive_words": ("semântica", "palavras positivas", "palavras cobertas com valência ≥ 6 / cobertas", "valência"),
    "negative_words": ("semântica", "palavras negativas", "palavras cobertas com valência ≤ 4 / cobertas", "valência"),
    "intense_words": ("semântica", "palavras intensas", "palavras cobertas com arousal ≥ 6 / cobertas", "arousal"),
    "negations": ("semântica", "negação", "negações (not, never, n't…) / palavras", "valência"),
}


def lyric_features(text: str, title: str = "") -> dict:
    """As features de `FEATURES` para uma letra. Não aprende nada: igual em dev, teste e na aplicação.

    Uma letra vazia dá NA em tudo (a imputação, se houver, é do pipeline).
    """
    words, lines, stanzas = tokens(text), _lines(text), _stanzas(text)
    if not words:
        return {f: np.nan for f in FEATURES}
    n, nl = len(words), max(len(lines), 1)
    lex = load_warriner()
    hits = [lexicon_lookup(w, lex.index) for w in words]
    covered = lex.loc[[h for h in hits if h]]
    stanza_keys = [_key(s) for s in stanzas]
    tb = title_base(title) if title else ""
    joined = " ".join(words)
    out = {
        "n_words": n,
        "n_lines": len(lines),
        "n_stanzas": len(stanzas),
        "line_repetition": 1 - len({_key(l) for l in lines}) / nl,
        "chorus_ratio": sum(k in stanza_keys[:i] for i, k in enumerate(stanza_keys)) / max(len(stanzas), 1),
        "title_mentions": len(re.findall(rf"\b{re.escape(tb)}\b", joined)) if tb else 0,
        "mattr": _mattr(words),
        "word_length": float(np.mean([len(w.strip("'")) for w in words])),
        "exclamations": text.count("!") / nl,
        "questions": text.count("?") / nl,
        "uppercase": sum(len(w) >= 2 and w.isupper() for w in re.findall(r"[A-Za-z]+", text)) / n,
        "interjections": sum(w in INTERJECTIONS for w in words) / n,
        "backing_vocals": sum(bool(re.search(r"\([^)]*[A-Za-z][^)]*\)", l)) for l in lines) / nl,
        "slang": sum(w in SLANG or w.endswith("in'") for w in words) / n,
        "first_person": sum(w in FIRST for w in words) / n,
        "second_person": sum(w in SECOND for w in words) / n,
        "valence_mean": covered.valence.mean() if len(covered) else np.nan,
        "arousal_mean": covered.arousal.mean() if len(covered) else np.nan,
        "positive_words": (covered.valence >= 6).mean() if len(covered) else np.nan,
        "negative_words": (covered.valence <= 4).mean() if len(covered) else np.nan,
        "intense_words": (covered.arousal >= 6).mean() if len(covered) else np.nan,
        "negations": sum(w in NEGATIONS or w.endswith("n't") for w in words) / n,
    }
    return out


def lexicon_coverage(text: str) -> float:
    """Proporção das palavras de uma letra que o léxico cobre (diagnóstico, não feature)."""
    words = tokens(text)
    lex = load_warriner().index
    return sum(lexicon_lookup(w, lex) is not None for w in words) / len(words) if words else np.nan


def lyric_feature_matrix(songs: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por música (`Audio_Song`), as colunas de `FEATURES`. `songs` precisa de
    `Audio_Song`, `Lyric_Song` e `Title`. Nada é ajustado: pode correr em dev e teste juntos."""
    text = read_lyrics(songs.Lyric_Song)
    rows = [lyric_features(text[l], t) for l, t in zip(songs.Lyric_Song, songs.Title.fillna(""))]
    return pd.DataFrame(rows, index=pd.Index(songs.Audio_Song, name="Audio_Song"))[list(FEATURES)]


class LyricsText(BaseEstimator, TransformerMixin):
    """Primeiro passo do grupo de conteúdo: de cada linha (com `Lyric_Song`) ao texto normalizado da
    letra, para um `TfidfVectorizer` a seguir no mesmo pipeline. Não aprende nada; o vocabulário
    aprende-o o vetorizador, só no treino de cada fold (regra 2, 10.6)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        text = read_lyrics(X.Lyric_Song)
        return [normalize(text[l]).lower() for l in X.Lyric_Song]

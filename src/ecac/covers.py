"""Features engenheiradas das capas (enunciado, 10.1): cor, textura e composição.

Grupos de Machajdik & Hanbury (2010), ref. [7] do enunciado; descritores das notas, 6.4, e da Lecture 8
(slides 21–25). O grupo "conteúdo" (caras, texto) fica para a representação aprendida (10.2), que é o
que um modelo pré-treinado capta; o enunciado pede 3 dos 4 grupos.

**Tamanho (decisão #49):** as capas vão de 118 a 1200 px. GLCM, LBP e arestas dependem da escala (a
mesma capa a 1200 e a 600 px tem outra textura), por isso cada capa é redimensionada para o lado menor
ter `COVER_SIDE` px, **mantendo a proporção** (sem esticar nem cortar). Todas as features são proporções,
médias ou histogramas normalizados: nenhuma mede o número de pixels. Reduzir não deixa artefacto (de 1200 ou
de 600 px, a mesma capa dá a mesma textura); **ampliar sim**: o desfoque inventa textura (1,2 desvios-padrão).
Por isso, numa capa com o lado menor abaixo de `COVER_SIDE`, as features de textura ficam em falta (NA, a
imputar no pipeline), como no áudio nunca se reamostra para cima (#48); cor e composição ficam.

Nada aqui é ajustado aos dados: cada capa é descrita sozinha, igual em dev, no teste e na aplicação.
"""
import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import canny, graycomatrix, graycoprops, local_binary_pattern

from .config import COVERS

COVER_SIDE = 256          # px no lado menor depois de redimensionar (decisão #49)
GLCM_LEVELS = 32          # níveis de cinzento da GLCM (notas, 6.4.3: 16 ou 32)
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
LBP_P, LBP_R = 8, 1       # LBP uniforme: 8 vizinhos a 1 px → P + 2 = 10 classes
DARK, GREY, VIVID = 0.2, 0.1, 0.2   # limiares em [0, 1]: V escuro, S quase cinzento, S/V para "cor viva"
WARM_HUES = (60 / 360, 330 / 360)   # quentes: matiz < 60° (vermelho→amarelo) ou ≥ 330° (magenta-vermelho)

_LBP = [f"lbp_{i}" for i in range(LBP_P + 2)]
# {feature: (grupo, o que mede, como, eixo esperado)}: a tabela de 10.1 sai daqui
FEATURES = {
    "brightness_mean": ("cor", "brilho", "média de V (HSV), em [0, 1]", "valência"),
    "brightness_sd": ("cor", "contraste de luz", "desvio-padrão de V", "arousal"),
    "saturation_mean": ("cor", "saturação", "média de S (HSV)", "arousal"),
    "saturation_sd": ("cor", "variação da saturação", "desvio-padrão de S", "nenhum"),
    "colourfulness": ("cor", "colorido", "Hasler & Süsstrunk (2003): √(σ²rg+σ²yb) + 0,3·√(μ²rg+μ²yb), rg = R−G, yb = (R+G)/2 − B, em [0, 255]", "arousal"),
    "dark_share": ("cor", "escuridão", f"proporção de pixels com V < {DARK}", "valência"),
    "grey_share": ("cor", "ausência de cor", f"proporção de pixels com S < {GREY} (capas a preto e branco)", "arousal"),
    "warm_share": ("cor", "cores quentes", f"proporção de pixels vivos (S, V ≥ {VIVID}) com matiz < 60° ou ≥ 330°", "arousal"),
    "glcm_contrast": ("textura", "contraste local", f"GLCM em cinzento, {GLCM_LEVELS} níveis, d = 1, média dos 4 ângulos: Σ(a−b)²P", "arousal"),
    "glcm_homogeneity": ("textura", "homogeneidade", "GLCM (idem): Σ P/(1+(a−b)²)", "arousal"),
    "glcm_energy": ("textura", "ordem / repetição", "GLCM (idem): √Σ P²", "arousal"),
    "glcm_correlation": ("textura", "estrutura linear", "GLCM (idem): correlação entre níveis de pixels vizinhos", "nenhum"),
    "glcm_entropy": ("textura", "imprevisibilidade", "GLCM (idem): −Σ P log P", "arousal"),
    **{f: ("textura", "padrões locais", f"histograma normalizado do LBP uniforme (P = {LBP_P}, R = {LBP_R}), classe {i} de "
           f"{LBP_P + 2}: {'arestas, cantos e zonas planas' if i < LBP_P + 1 else 'padrões não uniformes'}", "nenhum")
       for i, f in enumerate(_LBP)},
    "edge_density": ("composição", "quantidade de detalhe", "proporção de pixels de aresta (Canny, σ = 1, em cinzento)", "arousal"),
    "centre_brightness": ("composição", "destaque do centro (luz)", "média de V no terço central − média de V no resto", "nenhum"),
    "centre_saturation": ("composição", "destaque do centro (cor)", "média de S no terço central − média de S no resto", "nenhum"),
    "asymmetry": ("composição", "assimetria esquerda–direita", "média de |cinzento − cinzento espelhado na horizontal|", "arousal"),
}


def cover_path(audio_song: str):
    """Caminho do jpg da capa de uma música, ou None se não houver (≈ 9 % das músicas; 4.5.1)."""
    hits = sorted(COVERS.glob(f"Q?/{audio_song}.jpg"))   # sorted: a ordem do glob difere entre SO
    return hits[0] if hits else None


def load_cover(path, side: int = COVER_SIDE, mode: str = "keep") -> np.ndarray:
    """A capa em RGB, float em [0, 1], com o lado menor a `side` px (LANCZOS).

    `mode`: "keep" mantém a proporção (decisão #49); "crop" corta depois um quadrado central;
    "stretch" estica para `side` × `side`. Os dois últimos existem só para a comparação de 10.1.
    """
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if mode == "stretch":
            im = im.resize((side, side), Image.LANCZOS)
        else:
            s = side / min(w, h)
            im = im.resize((max(side, round(w * s)), max(side, round(h * s))), Image.LANCZOS)
            if mode == "crop":
                w, h = im.size
                left, top = (w - side) // 2, (h - side) // 2
                im = im.crop((left, top, left + side, top + side))
        return np.asarray(im, dtype=np.float64) / 255.0


def _centre_mask(shape) -> np.ndarray:
    h, w = shape
    m = np.zeros(shape, dtype=bool)
    m[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = True
    return m


def cover_features(rgb: np.ndarray) -> dict:
    """As features de `FEATURES` para uma capa (array H × W × 3 em [0, 1], já redimensionado)."""
    hsv = rgb2hsv(rgb)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    grey = rgb2gray(rgb)
    grey8 = np.clip(np.round(grey * 255), 0, 255).astype(np.uint8)

    r, g, b = (rgb[..., i] * 255 for i in range(3))
    rg, yb = r - g, (r + g) / 2 - b
    vivid = (sat >= VIVID) & (val >= VIVID)
    warm = vivid & ((hue < WARM_HUES[0]) | (hue >= WARM_HUES[1]))

    q = (grey8 // (256 // GLCM_LEVELS)).astype(np.uint8)
    P = graycomatrix(q, distances=[1], angles=GLCM_ANGLES, levels=GLCM_LEVELS, symmetric=True, normed=True)
    glcm = {p: float(graycoprops(P, p).mean()) for p in ("contrast", "homogeneity", "energy", "correlation")}
    ent = []
    for a in range(P.shape[3]):
        m = P[:, :, 0, a]
        nz = m[m > 0]
        ent.append(float(-(nz * np.log(nz)).sum()))

    lbp = local_binary_pattern(grey8, LBP_P, LBP_R, method="uniform")
    lbp_hist = np.bincount(lbp.astype(int).ravel(), minlength=LBP_P + 2) / lbp.size

    centre = _centre_mask(grey.shape)
    out = {
        "brightness_mean": val.mean(), "brightness_sd": val.std(),
        "saturation_mean": sat.mean(), "saturation_sd": sat.std(),
        "colourfulness": np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2),
        "dark_share": (val < DARK).mean(), "grey_share": (sat < GREY).mean(), "warm_share": warm.mean(),
        "glcm_contrast": glcm["contrast"], "glcm_homogeneity": glcm["homogeneity"],
        "glcm_energy": glcm["energy"], "glcm_correlation": glcm["correlation"], "glcm_entropy": float(np.mean(ent)),
        **{f: float(v) for f, v in zip(_LBP, lbp_hist)},
        "edge_density": canny(grey, sigma=1.0).mean(),
        "centre_brightness": val[centre].mean() - val[~centre].mean(),
        "centre_saturation": sat[centre].mean() - sat[~centre].mean(),
        "asymmetry": np.abs(grey - grey[:, ::-1]).mean(),
    }
    return {f: float(out[f]) for f in FEATURES}


TEXTURE = [f for f, v in FEATURES.items() if v[0] == "textura"]


def cover_row(path, side: int = COVER_SIDE, mode: str = "keep") -> dict:
    """As features de uma capa a partir do ficheiro. Sem ficheiro: NA em tudo. Capa mais pequena do que
    `side` (teria de ser ampliada): NA nas features de textura (decisão #49)."""
    if path is None:
        return {f: np.nan for f in FEATURES}
    row = cover_features(load_cover(path, side, mode))
    with Image.open(path) as im:
        if min(im.size) < side:
            row.update({f: np.nan for f in TEXTURE})
    return row


def cover_feature_matrix(audio_songs, side: int = COVER_SIDE, mode: str = "keep") -> pd.DataFrame:
    """Uma linha por música, as colunas de `FEATURES`; NA em tudo quando a música não tem capa, e na
    textura quando a capa é mais pequena do que `side` (a imputação é do pipeline). Nada é ajustado:
    pode correr em dev e teste juntos."""
    rows = [cover_row(cover_path(a), side, mode) for a in audio_songs]
    return pd.DataFrame(rows, index=pd.Index(list(audio_songs), name="Audio_Song"))[list(FEATURES)]

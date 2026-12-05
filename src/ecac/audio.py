"""Features de áudio engenheiradas (secção 10.1, domínio áudio) e a leitura a taxa fixa.

22 features em 4 dos 8 grupos da referência [5] do enunciado (Panda et al., 2023): ritmo (5),
dinâmica (4), timbre (10) e harmonia (3). Nenhuma aprende seja o que for dos dados — cada uma
calcula-se só a partir do próprio excerto —, por isso podem ser pré-calculadas uma vez para dev
e teste sem violar a regra do teste, e a aplicação da 16 recalcula-as para uma música nova com
este mesmo código.

Os quatro grupos escolhidos, e porquê (decisão #50): o ritmo é o correlato de arousal mais
estabelecido em MER e dos poucos que se mede bem em gravação misturada (o envelope de energia
não precisa de separar fontes); a dinâmica é o descritor mais barato das notas (6.3.2); o
timbre é onde as notas dão mais ferramentas aplicáveis diretamente (6.3.2 ZCR, 6.3.3 centroide,
rolloff e entropia espectral, 6.3.4 MFCC); e a harmonia, sendo o grupo mais pequeno, é o único
que aponta à **valência** — os outros três apontam todos ao arousal.

A unidade de análise é a **música**, não a janela: cada descritor é calculado por janela e
agregado ao excerto. As notas (6.3.1) avisam que janelas da mesma gravação não são
independentes e seriam uma variável de agrupamento; agregando, os grupos da CV da secção 8
mantêm-se válidos tal como estão.

Leitura a taxa fixa.

Os excertos do corpus **não têm todos a mesma taxa de amostragem**: 32 kHz, 22,05 kHz e
44,1 kHz, e dois deles são mono. Os descritores espectrais (centroide, rolloff, planura…)
medem-se sobre a banda até à frequência de Nyquist, que é metade da taxa — 16, 11 ou 22 kHz
consoante o ficheiro. Sem uniformizar, duas músicas igualmente brilhantes dão números
diferentes só por causa de como foram codificadas, e o kNN pesa essa diferença como pesa
qualquer outra (mesma lógica da decisão #32, que tirou a duração do excerto das features).

Por isso **todo o áudio deste projeto é lido por `load_audio`**, que reamostra para
`SR` = 22 050 Hz e mistura para mono. Para baixo e nunca para cima: reamostrar para 44,1 kHz
inventaria conteúdo nas músicas que não o têm. O custo é perder o que está acima de 11 kHz —
e as notas (6.3.1) avisam que uma feature calculada no topo da banda amostrada é sempre
suspeita, porque é aí que vive o que o anti-aliasing e a compressão estragaram.

Decisão #48. O tamanho do efeito está medido em `sample_rate_bias`, que é o que produz a
tabela `reports/tables/10.1_taxa_amostragem.csv` do notebook `10a_features_audio.ipynb`.
"""
import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import AUDIO
from .duplicates import _find

SR = 22050          # taxa única de todo o projeto (decisão #48); a mais baixa do corpus
MONO = True

# Janela: 2048 amostras a 22 050 Hz = 93 ms, resolução de 10,8 Hz. O compromisso das notas
# (6.3.1): curta para o sinal ser estacionário, longa para estimar. Para timbre musical o
# habitual é 50–100 ms. Taper de Hann, que as notas (6.3.3) dão como o default que "raramente
# está errado".
N_FFT, HOP, WINDOW = 2048, 512, "hann"
FRAMES_POR_S = SR / HOP                  # 43,07 janelas por segundo
ROLLOFF = 0.85                           # o spectral edge frequency das notas (6.3.3)
N_MFCC = 4                               # os primeiros coeficientes: o envelope espectral
BPM_MIN, BPM_MAX = 30, 300               # intervalo de pulsação plausível, para a clareza do pulso

# Perfis de Krumhansl & Kessler (1982) para estimar o modo. São os pesos que ouvintes dão a
# cada grau da escala; correlacionam-se com o cromagrama médio nas 12 transposições.
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

_JANELA = f"janela de {N_FFT} amostras ({1000 * N_FFT // SR} ms), hop {HOP}, taper de Hann"

# {nome: (grupo, o que mede, como e com que parâmetros, eixo esperado)}. A tabela de 10.1 é
# gerada daqui, para a documentação não poder divergir do código.
FEATURES = {
    # ------------------------------------------------------------------ ritmo (5)
    "tempo_bpm": ("ritmo", "andamento",
                  f"estimador de tempo sobre o envelope de ataque ({_JANELA})", "arousal"),
    "onset_rate": ("ritmo", "densidade de ataques",
                   "nº de ataques detetados a dividir pela duração do excerto, em s⁻¹", "arousal"),
    "pulse_clarity": ("ritmo", "clareza do pulso",
                      f"máximo da autocorrelação normalizada do envelope de ataque, entre "
                      f"{BPM_MIN} e {BPM_MAX} BPM; 1 = pulsação perfeitamente regular", "arousal"),
    "beat_interval_sd": ("ritmo", "irregularidade da pulsação",
                         "desvio-padrão dos intervalos entre batidas, em s", "nenhum"),
    "onset_env_mean": ("ritmo", "força média dos ataques",
                       f"média do envelope de ataque (fluxo espectral, {_JANELA})", "arousal"),
    # ------------------------------------------------------------------ dinâmica (4)
    "rms_mean": ("dinâmica", "intensidade",
                 f"média do RMS por janela ({_JANELA}); notas 6.3.2", "arousal"),
    "rms_sd": ("dinâmica", "variação da intensidade", "desvio-padrão do RMS por janela", "arousal"),
    "dynamic_range_db": ("dinâmica", "amplitude dinâmica",
                         "20·log₁₀(p95/p05) do RMS por janela, em dB; separa masterização "
                         "comprimida de gravações com mais respiração", "arousal"),
    "low_energy_rate": ("dinâmica", "proporção de janelas calmas",
                        "fração de janelas com RMS abaixo do RMS médio do excerto", "valência"),
    # ------------------------------------------------------------------ timbre (10)
    "spectral_centroid_mean": ("timbre", "brilho",
                               f"média do centroide espectral ({_JANELA}), em Hz; notas 6.3.3",
                               "arousal"),
    "spectral_centroid_sd": ("timbre", "variação do brilho",
                             "desvio-padrão do centroide espectral, em Hz", "arousal"),
    "spectral_rolloff85_mean": ("timbre", "limite superior da energia",
                                f"média do spectral edge frequency a {ROLLOFF:.0%} (notas 6.3.3), "
                                f"em Hz", "arousal"),
    "spectral_flatness_mean": ("timbre", "ruidosidade",
                               "média da planura espectral (média geométrica / média aritmética "
                               "do espetro); 1 = ruído branco, 0 = tom puro", "arousal"),
    "spectral_entropy_mean": ("timbre", "concentração do espetro",
                              "média da entropia de Shannon do espetro normalizado, dividida por "
                              "log(nº de bins) (notas 6.3.3), em [0, 1]", "nenhum"),
    "zcr_mean": ("timbre", "conteúdo de alta frequência",
                 f"média da taxa de cruzamentos por zero ({_JANELA}); notas 6.3.2", "arousal"),
    **{f"mfcc{i}_mean": ("timbre", "envelope espectral",
                         f"média do coeficiente {i} de {N_MFCC} do MFCC (notas 6.3.4: 26 bandas "
                         f"mel, log, DCT; {_JANELA})", "nenhum")
       for i in range(1, N_MFCC + 1)},
    # ------------------------------------------------------------------ harmonia (3)
    "mode_major": ("harmonia", "modo maior ou menor",
                   "1 se o cromagrama médio correlaciona mais com um perfil maior de Krumhansl "
                   "& Kessler (1982) do que com um menor, nas 12 transposições; 0 caso contrário",
                   "valência"),
    "key_strength": ("harmonia", "clareza tonal",
                     "a maior dessas 12 × 2 correlações; baixa = tonalidade ambígua", "nenhum"),
    "harmonic_ratio": ("harmonia", "peso do harmónico sobre o percussivo",
                       "energia da componente harmónica a dividir pela energia total, depois de "
                       "separar harmónico de percussivo (HPSS)", "valência"),
}

GROUPS = {g: [f for f, v in FEATURES.items() if v[0] == g]
          for g in dict.fromkeys(v[0] for v in FEATURES.values())}


def audio_path(audio_song: str):
    """Caminho do mp3 de uma `Audio_Song`, ou None se não existir."""
    return _find(AUDIO, audio_song, "mp3")


def load_audio(audio_song: str, sr: int = SR):
    """Lê o excerto de uma música **sempre** a `sr` Hz e em mono (decisão #48).

    Devolve `(y, sr)` como `librosa.load`. Usar esta função e não `librosa.load` diretamente:
    é aqui que a taxa fica garantida igual para todas as músicas, o que é o que torna os
    descritores espectrais comparáveis entre si.
    """
    caminho = audio_path(audio_song)
    if caminho is None:
        raise FileNotFoundError(f"sem mp3 para {audio_song}")
    y, sr_lido = librosa.load(caminho, sr=sr, mono=MONO)
    return y, sr_lido


def spectral_descriptors(y, sr) -> dict:
    """Os três descritores que dependem da banda disponível, para medir o efeito da taxa.

    Não são a lista de features de 10.1: servem para `sample_rate_bias`, porque são os que
    mudam quando a banda muda (o centroide e o rolloff são frequências; a planura é a razão
    entre a média geométrica e a aritmética do espetro).
    """
    return {
        "centroide": float(librosa.feature.spectral_centroid(y=y, sr=sr).mean()),
        "rolloff85": float(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85).mean()),
        "planura": float(librosa.feature.spectral_flatness(y=y).mean()),
    }


def sample_rate_bias(songs: pd.Series, native_hz: pd.Series) -> pd.DataFrame:
    """Mede, música a música, quanto muda cada descritor por se ler à taxa nativa em vez de `SR`.

    Comparação **emparelhada**: a mesma música medida das duas maneiras, para que a diferença
    seja o efeito da taxa e não a diferença entre músicas. O viés é depois expresso em desvios-
    padrão entre músicas, que é a escala em que o kNN o vê depois da padronização dentro do fold
    (o critério da decisão #32).

    `songs`: `Audio_Song` a medir. `native_hz`: taxa nativa de cada uma (de `media_scan.csv`),
    indexada por `Audio_Song`. Devolve uma linha por música, com cada descritor nas duas
    condições. Só deve ser chamada sobre músicas de dev.
    """
    linhas = []
    for a in songs:
        y22, _ = load_audio(a, sr=SR)
        linha = {"Audio_Song": a, "taxa_nativa": int(native_hz[a])}
        linha |= {f"{k}_{SR}": v for k, v in spectral_descriptors(y22, SR).items()}
        if linha["taxa_nativa"] == SR:                 # reamostrar seria a identidade
            linha |= {f"{k}_nativa": linha[f"{k}_{SR}"] for k in ("centroide", "rolloff85", "planura")}
        else:
            caminho = audio_path(a)
            yn, srn = librosa.load(caminho, sr=None, mono=MONO)
            linha |= {f"{k}_nativa": v for k, v in spectral_descriptors(yn, srn).items()}
        linhas.append(linha)
    return pd.DataFrame(linhas)


def summarize_bias(bruto: pd.DataFrame) -> pd.DataFrame:
    """Resume `sample_rate_bias` por grupo de taxa nativa: viés médio, em Hz e em desvios."""
    linhas = []
    for medida in ("centroide", "rolloff85", "planura"):
        sd = bruto[f"{medida}_{SR}"].std(ddof=1)
        for taxa, g in bruto.groupby("taxa_nativa"):
            vies = g[f"{medida}_nativa"] - g[f"{medida}_{SR}"]
            linhas.append({"medida": medida, "taxa nativa (Hz)": taxa, "músicas": len(g),
                           "viés médio": vies.mean(), "viés em desvios": vies.mean() / sd,
                           "maior caso": vies.abs().max(),
                           "desvio-padrão entre músicas": sd})
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------- 10.1: as features
def _rhythm(y, sr) -> dict:
    """Ritmo: tudo sai do envelope de ataque, que não precisa de separar fontes nem notas."""
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    tempo = librosa.feature.tempo(onset_envelope=env, sr=sr, hop_length=HOP)
    ataques = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP, units="time")
    _, batidas = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP, units="time")

    # Clareza do pulso: quanto o envelope se parece consigo próprio deslocado de um período.
    ac = librosa.autocorrelate(env)
    ac = ac / (ac[0] + 1e-12)
    lo, hi = int(FRAMES_POR_S * 60 / BPM_MAX), int(FRAMES_POR_S * 60 / BPM_MIN)
    janela = ac[lo:hi + 1]

    return {"tempo_bpm": float(np.atleast_1d(tempo)[0]),
            "onset_rate": len(ataques) / (len(y) / sr),
            "pulse_clarity": float(janela.max()) if janela.size else np.nan,
            "beat_interval_sd": float(np.diff(batidas).std(ddof=1)) if len(batidas) > 2 else np.nan,
            "onset_env_mean": float(env.mean())}


def _dynamics(y) -> dict:
    """Dinâmica: estatísticas do RMS por janela (notas 6.3.2), o descritor mais barato."""
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    p05, p95 = np.percentile(rms, [5, 95])
    return {"rms_mean": float(rms.mean()),
            "rms_sd": float(rms.std(ddof=1)),
            "dynamic_range_db": float(20 * np.log10((p95 + 1e-10) / (p05 + 1e-10))),
            "low_energy_rate": float((rms < rms.mean()).mean())}


def _timbre(y, sr, S) -> dict:
    """Timbre: forma do espetro (notas 6.3.3) e envelope espectral (MFCC, notas 6.3.4).

    `S` é o espetro de magnitude, calculado uma vez e reaproveitado.
    """
    centroide = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=ROLLOFF)[0]
    planura = librosa.feature.spectral_flatness(S=S)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0]

    # Entropia espectral: o espetro de potência de cada janela lido como distribuição.
    p = S ** 2
    p = p / (p.sum(axis=0, keepdims=True) + 1e-12)
    entropia = -(p * np.log(p + 1e-12)).sum(axis=0) / np.log(p.shape[0])

    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(S ** 2), sr=sr, n_mfcc=N_MFCC)

    out = {"spectral_centroid_mean": float(centroide.mean()),
           "spectral_centroid_sd": float(centroide.std(ddof=1)),
           "spectral_rolloff85_mean": float(rolloff.mean()),
           "spectral_flatness_mean": float(planura.mean()),
           "spectral_entropy_mean": float(entropia.mean()),
           "zcr_mean": float(zcr.mean())}
    out |= {f"mfcc{i + 1}_mean": float(mfcc[i].mean()) for i in range(N_MFCC)}
    return out


def _harmony(y, sr, S) -> dict:
    """Harmonia: o único grupo que aponta à valência.

    O modo sai do método de Krumhansl & Schmuckler: correlacionar o cromagrama médio com os
    perfis maior e menor nas 12 transposições e ficar com a melhor correlação. O cromagrama é
    o de CQT, mais fiel à afinação do que o de STFT, porque é daqui que sai a aposta na valência.

    A razão harmónico/percussivo sai do HPSS aplicado ao espetro **já calculado** (e não ao
    sinal, que obrigaria a uma STFT e duas ISTFT a mais); a energia compara-se no espetro.
    """
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP).mean(axis=1)

    def melhor(perfil):
        return max(float(np.corrcoef(chroma, np.roll(perfil, k))[0, 1]) for k in range(12))

    maior, menor = melhor(KS_MAJOR), melhor(KS_MINOR)

    Sh, Sp = librosa.decompose.hpss(S)
    eh, ep = float((Sh ** 2).sum()), float((Sp ** 2).sum())

    return {"mode_major": float(maior >= menor),
            "key_strength": max(maior, menor),
            "harmonic_ratio": eh / (eh + ep + 1e-12)}


def audio_features(y, sr: int = SR) -> dict:
    """As 22 features de 10.1 de um excerto já lido a `SR` (decisão #48).

    Não aprende nada dos dados: só depende deste excerto. Por isso pode ser pré-calculada para
    dev e teste, e a aplicação da 16 chama-a tal e qual para uma música nova.
    """
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window=WINDOW))
    return _rhythm(y, sr) | _dynamics(y) | _timbre(y, sr, S) | _harmony(y, sr, S)


def audio_row(audio_song: str) -> dict:
    """Uma linha da matriz: `Audio_Song` e as 22 features."""
    y, sr = load_audio(audio_song)
    return {"Audio_Song": audio_song} | audio_features(y, sr)


def audio_feature_matrix(audio_songs, n_jobs: int = -1) -> pd.DataFrame:
    """A matriz de 10.1: uma linha por música, as colunas de `FEATURES` por esta ordem.

    Dev **e** teste: nada aqui é ajustado, logo calcular as duas partições de uma vez não toca
    na regra do teste (a 10.6 responde a isto para a secção toda).

    Em paralelo porque são ~2,7 s por música em série (59 min para 1305) contra ~1,2 s em 8
    núcleos (27 min). Cada música é independente das outras e a ordem das linhas é sempre a de
    `audio_songs`.

    **O resultado depende ligeiramente de `n_jobs`**, e é honesto dizê-lo: 20 das 22 colunas
    saem bit a bit iguais, mas o `pulse_clarity` e o `key_strength` variam até 1e-7 em termos
    relativos, porque são correlações e a ordem do somatório muda com o número de fios (o
    librosa trabalha em float32, cujo épsilon é ~1e-7). É ruído de precisão, não um efeito: não
    muda nenhuma leitura, e a matriz é escrita uma vez para `artifacts/features/` e lida por
    todos daí em diante, pelo que nada a jusante depende de quem a gerou nem com quantos
    núcleos.
    """
    songs = list(audio_songs)
    linhas = Parallel(n_jobs=n_jobs)(delayed(audio_row)(a) for a in songs)
    return pd.DataFrame(linhas)[["Audio_Song", *FEATURES]]


def feature_table() -> pd.DataFrame:
    """A tabela de documentação de 10.1, gerada de `FEATURES` para não divergir do código."""
    return pd.DataFrame([{"feature": f, "grupo": g, "o que mede": mede,
                          "como e com que parâmetros": como, "eixo esperado": eixo}
                         for f, (g, mede, como, eixo) in FEATURES.items()])

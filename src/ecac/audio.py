"""Leitura do áudio a taxa fixa (secção 10.1, domínio áudio).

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

from .config import AUDIO
from .duplicates import _find

SR = 22050          # taxa única de todo o projeto (decisão #48); a mais baixa do corpus
MONO = True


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

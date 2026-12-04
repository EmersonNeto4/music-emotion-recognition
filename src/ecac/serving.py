"""Features de **uma** música, por caminho, para a aplicação da secção 16.

O pipeline final (decisão 67) foi ajustado sobre a matriz do `ecac.selection.engineered_data`, que lê
as matrizes da 10.1 já calculadas em `artifacts/features/`. A aplicação da 16 recebe uma música de
cada vez e dá-nos **caminhos**, não ids, por isso precisa das mesmas features calculadas à unidade e
**com os mesmos nomes**: a app monta a linha com `row.get(name, np.nan)` sobre a lista de colunas
guardada no modelo, logo é pelo nome que cada feature se liga ao estimador. Um nome trocado não dá
erro — dá uma coluna em falta e uma previsão diferente, em silêncio.

Nada aqui aprende dos dados. A imputação, a padronização, o vocabulário do TF-IDF, a codificação das
tags e a LDA vivem dentro do pipeline guardado (regra 2 do `CLAUDE.md`; o README da app exige o mesmo,
para o vocabulário ficar dentro do `model.joblib`).

**Faltas** (decisão 73): um ficheiro que não chega dá `NaN` em todas as features desse domínio, com as
mesmas chaves — o número de colunas não pode mudar de música para música, e a app recusa a previsão se
mudar (`_require_stored_columns`). Quem enche os `NaN` é o imputer do pipeline, com as medianas do
treino. Não se criam indicadores de falta: a falta neste dataset depende do quadrante (decisão 39).
O `lyrics_text` é a excepção e vai a `""` e nunca a `NaN`, porque o TF-IDF rejeita `NaN`.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from .audio import FEATURES as AUDIO_FEATURES
from .audio import MONO, SR, audio_features
from .cleaning import fix_errors
from .covers import FEATURES as COVER_FEATURES
from .covers import cover_row
from .lyrics import FEATURES as LYRIC_FEATURES
from .lyrics import lyric_features, normalize
from .selection import META_INPUT

LYRICS_TEXT = "lyrics_text"

# O que o `fix_errors` precisa de ver na linha, mais o que entra como feature. O `Title` não é
# feature, mas a `title_mentions` das letras precisa dele (ver `lyrics_row`).
_META_PARA_LIMPAR = list(META_INPUT) + ["Artist", "Title"]


def _em_falta(nomes) -> dict:
    """As mesmas chaves do domínio, todas em falta."""
    return {nome: np.nan for nome in nomes}


def audio_row(path) -> dict:
    """As 22 features de áudio da 10.1, de um caminho de mp3.

    Lê **sempre** a `SR` Hz e em mono (decisão 48): ler à taxa nativa enviesa o centroide, e os
    excertos do corpus vêm em três taxas diferentes. O `ecac.audio.load_audio` não serve aqui porque
    recebe uma `Audio_Song` e na aplicação só há o caminho do ficheiro que a pessoa carregou.
    """
    if path is None:
        return _em_falta(AUDIO_FEATURES)
    y, sr = librosa.load(Path(path), sr=SR, mono=MONO)
    return audio_features(y, sr)


def lyrics_row(path, title: str = "") -> dict:
    """As 22 features das letras da 10.1, mais o `lyrics_text` que o TF-IDF lê.

    Precisa do **título**: a `title_mentions` conta o título dentro da letra e, sem ele, fica a 0 em
    todas as músicas sem que nada avise. A aplicação não o passa às funções de features, por isso é o
    corpo do `feature_row` que o vai buscar aos metadados (o contrato dela permite mudar o corpo).
    """
    if path is None:
        return {**_em_falta(LYRIC_FEATURES), LYRICS_TEXT: ""}
    texto = Path(path).read_text(encoding="utf-8")
    return {**lyric_features(texto, title), LYRICS_TEXT: normalize(texto).lower()}


def cover_features_row(path) -> dict:
    """As 27 features das capas da 10.1, de um caminho de imagem."""
    if path is None:
        return _em_falta(COVER_FEATURES)
    return cover_row(Path(path))


def metadata_row(metadata: dict | None) -> dict:
    """As 8 colunas de metadados que entram como features (decisão 9), em texto e já com as regras
    de 4.3 aplicadas (`fix_errors`).

    Duas coisas que a aplicação obriga a tratar:

    - **uma célula vazia chega como chave ausente**, e não como `""` (o `clean_metadata` dela
      apaga-a). O `MetadataImputer` espera as 8 colunas presentes, por isso repõem-se aqui as que
      faltam, como NA;
    - **escolhem-se as colunas por lista do que entra**, não do que sai. Quando se escolhe uma música
      no menu, a app manda a linha inteira do `metadata.csv` — incluindo `MoodsAll`, `Moods`,
      `Themes` e `Relevance`, as colunas de fuga que a 3.3 confirmou e a decisão 9 tirou. Uma lista
      negativa deixaria entrar qualquer coluna acrescentada no futuro.
    """
    dados = {str(k): v for k, v in (metadata or {}).items()}
    linha = {c: dados.get(c, pd.NA) for c in _META_PARA_LIMPAR}
    limpa = fix_errors(pd.DataFrame([linha], dtype="string"))
    # texto, e `""` no que falta: é a forma com que o `load_cleaned_dataset` entrega estas colunas ao
    # `MetadataImputer`, e é a que o `split_tags` espera. Devolver `pd.NA` daria o mesmo depois do
    # `to_numeric`, mas deixaria a linha da app diferente da linha do notebook — e a 16.3 compara-as.
    return {c: ("" if pd.isna(limpa.iloc[0][c]) else limpa.iloc[0][c]) for c in META_INPUT}


def song_features(metadata: dict | None, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    """As 80 colunas de entrada do pipeline final, para uma música.

    É a mesma coisa que uma linha do `engineered_data`, calculada à unidade. Os nomes e o número de
    colunas têm de bater com os que estão guardados no modelo; `ecac.serving.check_columns` verifica-o.
    """
    meta = metadata_row(metadata)
    titulo = str((metadata or {}).get("Title") or "")
    return {
        **audio_row(audio_path),
        **lyrics_row(lyrics_path, titulo),
        **cover_features_row(cover_path),
        **meta,
    }


def check_columns(row: dict, columns) -> None:
    """Rebenta com a diferença se a linha não tiver exactamente as colunas guardadas no modelo.

    Existe para falhar aqui, com o nome da coluna, em vez de falhar na aplicação com uma previsão
    diferente: um nome a mais ou a menos é o erro mais provável desta camada, e o mais silencioso.
    """
    faltam = [c for c in columns if c not in row]
    sobram = [c for c in row if c not in list(columns)]
    if faltam or sobram:
        raise ValueError(
            "A linha de features não bate com as colunas do modelo.\n"
            f"Faltam ({len(faltam)}): {faltam}\nSobram ({len(sobram)}): {sobram}"
        )

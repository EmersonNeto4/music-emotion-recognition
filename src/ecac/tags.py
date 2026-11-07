"""Codificação das colunas de tags dos metadados (secção 10.5).

Só `Genres` e `Styles` podem ser usadas (decisão #9): `Moods`, `MoodsAll` e `Themes` são proxies da
anotação de emoção (leakage, #30) e `AppearancesTrackIDs`/`AppearancesAlbumIDs` são identificadores.

Cada tag passa a uma coluna. O **vocabulário aprende-se dos dados** (que tags existem, e quais são
frequentes o suficiente), por isso o `TagEncoder` é um transformador que vive no pipeline e é
ajustado só no treino de cada fold (regra 2, 10.6). Uma tag que o treino não viu é ignorada.
Recebe a saída do `MetadataImputer` (listas) ou o metadata como texto (listas separadas por vírgulas).
"""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .imputation import split_tags

WEIGHTS = {"Genres": "GenreWeights", "Styles": "StyleWeights"}


def _as_lists(s: pd.Series) -> pd.Series:
    return s if s.map(lambda v: isinstance(v, list)).all() else split_tags(s)


class TagEncoder(BaseEstimator, TransformerMixin):
    """Uma coluna por tag frequente: `Genres=Pop/Rock`, `Styles=Club/Dance`, …

    - `min_count`: uma tag entra no vocabulário se aparece em pelo menos `min_count` músicas do
      treino. Abaixo disso não chega para o kNN ver um padrão, e o vocabulário ficaria com centenas
      de colunas quase sempre a zero (há 349 estilos em dev, 223 com menos de 5 músicas).
    - `use_weights`: False → presença (0/1); True → peso do AllMusic / 10 (escala 1–10). Uma música
      cuja lista de pesos não tem o mesmo nº de itens que a de tags (por exemplo, um género imputado
      pelos `Styles`, ou pesos apagados pela regra de 4.3) recebe 1 em cada tag presente.
    """

    def __init__(self, columns=("Genres", "Styles"), min_count: int = 5, use_weights: bool = False):
        self.columns = columns
        self.min_count = min_count
        self.use_weights = use_weights

    def fit(self, X, y=None):
        self.vocabulary_ = {}
        for c in self.columns:
            counts = Counter(t for tags in _as_lists(X[c]) for t in set(tags))
            self.vocabulary_[c] = sorted(t for t, n in counts.items() if n >= self.min_count)
        self.feature_names_ = np.array([f"{c}={t}" for c in self.columns for t in self.vocabulary_[c]], dtype=object)
        return self

    def transform(self, X):
        blocks = []
        for c in self.columns:
            vocab = {t: j for j, t in enumerate(self.vocabulary_[c])}
            tags = _as_lists(X[c])
            weights = _as_lists(X[WEIGHTS[c]]) if self.use_weights and WEIGHTS[c] in X else None
            M = np.zeros((len(X), len(vocab)))
            for i, items in enumerate(tags):
                w = weights.iloc[i] if weights is not None else []
                aligned = len(w) == len(items)
                for k, t in enumerate(items):
                    if t in vocab:
                        M[i, vocab[t]] = float(w[k]) / 10 if (self.use_weights and aligned) else 1.0
            blocks.append(M)
        return pd.DataFrame(np.hstack(blocks), index=X.index, columns=self.feature_names_)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_

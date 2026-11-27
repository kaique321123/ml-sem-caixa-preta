"""Utilitários de pré-processamento implementados do zero (sem scikit-learn)."""
import numpy as np


def train_test_split(X, y, test_size=0.2, random_state=None, stratify=None):
    """Divide X, y em treino/teste. Se `stratify` for passado (array de rótulos),
    mantém a mesma proporção de classes em treino e teste."""
    rng = np.random.default_rng(random_state)
    n = X.shape[0]

    if stratify is not None:
        stratify = np.asarray(stratify)
        train_idx_parts, test_idx_parts = [], []
        for cls in np.unique(stratify):
            idx_cls = np.where(stratify == cls)[0]
            rng.shuffle(idx_cls)
            n_test_cls = int(round(len(idx_cls) * test_size))
            test_idx_parts.append(idx_cls[:n_test_cls])
            train_idx_parts.append(idx_cls[n_test_cls:])
        train_idx = np.concatenate(train_idx_parts)
        test_idx = np.concatenate(test_idx_parts)
        rng.shuffle(train_idx)
        rng.shuffle(test_idx)
    else:
        idx = np.arange(n)
        rng.shuffle(idx)
        n_test = int(round(n * test_size))
        test_idx = idx[:n_test]
        train_idx = idx[n_test:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


class StandardScaler:
    """Padronização z-score: (x - média) / desvio-padrão, ajustada só no treino."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0  # evita divisão por zero em colunas constantes
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

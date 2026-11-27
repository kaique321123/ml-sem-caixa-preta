"""Testes unitários para pré-processamento (split estratificado e StandardScaler)."""

import numpy as np

from ml_scratch.preprocessing import StandardScaler, train_test_split


def test_train_test_split_stratified_preserves_ratio():
    X = np.arange(200, dtype=float).reshape(100, 2)
    y = np.array([0] * 80 + [1] * 20)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    assert len(X_tr) == 80 and len(X_te) == 20
    assert np.isclose(y_tr.mean(), 0.2)
    assert np.isclose(y_te.mean(), 0.2)


def test_standard_scaler_handles_constant_columns():
    X_train = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    X_test = np.array([[3.0, 5.0]])

    scaler = StandardScaler()
    Xt = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)

    assert np.allclose(Xt[:, 0].mean(), 0.0)
    assert np.allclose(Xt[:, 0].std(), 1.0)
    assert np.allclose(Xt[:, 1], 0.0)
    assert np.allclose(Xte, [[0.0, 0.0]])

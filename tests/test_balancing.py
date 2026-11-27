"""Testes unitários para oversampling aleatório e SMOTE."""

import numpy as np
import pytest

from ml_scratch.balancing import random_oversample, smote


def test_random_oversample_balances_classes():
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.array([0] * 8 + [1] * 2)

    X_res, y_res = random_oversample(X, y, random_state=42)
    assert len(y_res) == 16
    assert int((y_res == 1).sum()) == 8
    assert int((y_res == 0).sum()) == 8


def test_smote_balances_and_handles_small_k():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [10.0, 10.0], [11.0, 11.0], [12.0, 12.0], [13.0, 13.0], [14.0, 14.0]])
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])

    # k=5 é maior que len(Xm)-1=2; deve ajustar automaticamente sem falhar
    X_res, y_res = smote(X, y, k=5, random_state=0)
    assert int((y_res == 1).sum()) == 5
    assert int((y_res == 0).sum()) == 5
    # Pontos sintéticos ficam entre o mínimo (0,0) e o máximo (2,2) da classe minoritária
    assert np.all(X_res[len(X):] >= 0.0) and np.all(X_res[len(X):] <= 2.0)


def test_smote_raises_if_minority_too_small():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    y = np.array([1, 0, 0])
    with pytest.raises(ValueError):
        smote(X, y)

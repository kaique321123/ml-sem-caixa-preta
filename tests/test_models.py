"""Testes unitários para os 4 algoritmos implementados do zero."""

import numpy as np

from ml_scratch import (
    DecisionTreeScratch,
    KernelSVMScratch,
    LinearSVMScratch,
    LogisticRegressionScratch,
    NeuralNetworkScratch,
)
from ml_scratch.metrics import accuracy_score


def _make_linear_blobs(n=200, seed=42):
    rng = np.random.default_rng(seed)
    X0 = rng.normal(loc=(-2.0, -2.0), scale=0.8, size=(n // 2, 2))
    X1 = rng.normal(loc=(2.0, 2.0), scale=0.8, size=(n // 2, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    return X, y


def _make_xor(n=120, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    return X, y


def test_logistic_regression_converges_and_l2_shrinks_weights():
    X, y = _make_linear_blobs()
    m_no_reg = LogisticRegressionScratch(learning_rate=0.3, n_iter=500, l2=0.0).fit(X, y)
    m_l2 = LogisticRegressionScratch(learning_rate=0.3, n_iter=500, l2=50.0).fit(X, y)

    probs = m_no_reg.predict_proba(X)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert m_no_reg.loss_history[-1] < m_no_reg.loss_history[0]
    assert accuracy_score(y, m_no_reg.predict(X)) > 0.95
    assert np.linalg.norm(m_l2.w) < np.linalg.norm(m_no_reg.w)


def test_decision_tree_accuracy_proba_and_importances():
    X, y = _make_linear_blobs()
    tree = DecisionTreeScratch(max_depth=4, min_samples_split=2).fit(X, y)

    preds = tree.predict(X)
    probs = tree.predict_proba(X)
    assert accuracy_score(y, preds) > 0.95
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.isclose(tree.feature_importances_.sum(), 1.0)

    stump = DecisionTreeScratch(max_depth=0).fit(X, y)
    assert set(np.unique(stump.predict(X))).issubset({0, 1})


def test_linear_svm_separates_blobs():
    X, y = _make_linear_blobs()
    svm = LinearSVMScratch(learning_rate=0.05, lambda_param=0.01, n_iter=800).fit(X, y)

    assert accuracy_score(y, svm.predict(X)) > 0.95
    assert svm.loss_history[-1] < svm.loss_history[0]


def test_kernel_svm_rbf_solves_xor():
    X, y = _make_xor(n=80)
    svm = KernelSVMScratch(C=5.0, kernel="rbf", gamma=2.0, max_passes=5).fit(X, y)
    assert accuracy_score(y, svm.predict(X)) >= 0.85


def test_neural_network_solves_xor_and_reduces_loss():
    X, y = _make_xor(n=160)
    nn = NeuralNetworkScratch(n_hidden=12, learning_rate=0.5, n_iter=1500, l2=0.0, random_state=42).fit(X, y)

    probs = nn.predict_proba(X)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert nn.loss_history[-1] < nn.loss_history[0]
    assert accuracy_score(y, nn.predict(X)) >= 0.85

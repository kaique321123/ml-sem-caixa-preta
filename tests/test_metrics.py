"""Testes unitários para métricas de classificação binária e curva ROC/AUC."""

import numpy as np

from ml_scratch import metrics as m


def test_classification_metrics_exact_values():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])

    cm = m.confusion_matrix(y_true, y_pred)
    assert np.array_equal(cm, [[1, 1], [1, 1]])
    assert np.isclose(m.accuracy_score(y_true, y_pred), 0.5)
    assert np.isclose(m.precision_score(y_true, y_pred), 0.5)
    assert np.isclose(m.recall_score(y_true, y_pred), 0.5)
    assert np.isclose(m.f1_score(y_true, y_pred), 0.5)


def test_roc_auc_perfect_and_inverse():
    y_true = np.array([0, 0, 1, 1])
    perfect_scores = np.array([0.1, 0.2, 0.8, 0.9])
    inverse_scores = np.array([0.9, 0.8, 0.2, 0.1])

    fpr_p, tpr_p, _ = m.roc_curve(y_true, perfect_scores)
    fpr_i, tpr_i, _ = m.roc_curve(y_true, inverse_scores)

    assert np.isclose(m.auc_score(fpr_p, tpr_p), 1.0)
    assert np.isclose(m.auc_score(fpr_i, tpr_i), 0.0)

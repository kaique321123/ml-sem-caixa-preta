"""Métricas de avaliação implementadas do zero (sem scikit-learn)."""
import numpy as np


def confusion_matrix(y_true, y_pred):
    """Retorna [[TN, FP], [FN, TP]]."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return np.array([[tn, fp], [fn, tp]])


def accuracy_score(y_true, y_pred):
    return float(np.mean(np.asarray(y_true).astype(int) == np.asarray(y_pred).astype(int)))


def precision_score(y_true, y_pred, eps=1e-12):
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    return float(tp / (tp + fp + eps))


def recall_score(y_true, y_pred, eps=1e-12):
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    return float(tp / (tp + fn + eps))


def f1_score(y_true, y_pred, eps=1e-12):
    p = precision_score(y_true, y_pred, eps)
    r = recall_score(y_true, y_pred, eps)
    return float(2 * p * r / (p + r + eps))


def roc_curve(y_true, y_scores, n_thresholds=200):
    """Varre limiares entre 1 e 0 e calcula TPR/FPR em cada um.
    y_scores deve ser um score contínuo (ex.: probabilidade ou distância ao hiperplano)."""
    y_true = np.asarray(y_true).astype(int)
    y_scores = np.asarray(y_scores, dtype=float)

    # normaliza scores para [0, 1] para varrer limiares de forma uniforme
    lo, hi = y_scores.min(), y_scores.max()
    scores_norm = (y_scores - lo) / (hi - lo + 1e-12)

    thresholds = np.linspace(1, 0, n_thresholds)
    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    tprs, fprs = [], []
    for thr in thresholds:
        y_pred = (scores_norm >= thr).astype(int)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        tprs.append(tp / P if P > 0 else 0.0)
        fprs.append(fp / N if N > 0 else 0.0)

    return np.array(fprs), np.array(tprs), thresholds


def auc_score(fpr, tpr):
    """Área sob a curva ROC pela regra do trapézio (implementada manualmente,
    sem depender de np.trapz/np.trapezoid, cuja disponibilidade varia entre
    versões do NumPy)."""
    order = np.argsort(fpr)
    x = np.asarray(fpr)[order]
    y = np.asarray(tpr)[order]
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))

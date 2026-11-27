"""Árvore de Decisão (CART, classificação binária) implementada do zero,
usando impureza de Gini para escolher os splits."""
import numpy as np


class _Node:
    __slots__ = ("feature_idx", "threshold", "left", "right", "value", "proba")

    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, value=None, proba=None):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # classe prevista (só em folhas)
        self.proba = proba  # proporção da classe 1 na folha, usada em predict_proba


class DecisionTreeScratch:
    def __init__(self, max_depth=6, min_samples_split=2, max_thresholds=32):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        # limita candidatos a limiar por feature (via quantis) para não ficar
        # lento em features com muitos valores únicos (ex.: colunas numéricas contínuas)
        self.max_thresholds = max_thresholds
        self.root = None
        self.feature_importances_ = None
        self._n_features = None

    @staticmethod
    def _gini(y):
        m = len(y)
        if m == 0:
            return 0.0
        p1 = np.sum(y == 1) / m
        p0 = 1.0 - p1
        return 1.0 - (p0 ** 2 + p1 ** 2)

    def _candidate_thresholds(self, col):
        uniq = np.unique(col)
        if len(uniq) <= 1:
            return np.array([])
        if len(uniq) > self.max_thresholds:
            qs = np.linspace(0, 1, self.max_thresholds + 2)[1:-1]
            uniq = np.quantile(col, qs)
            uniq = np.unique(uniq)
        # ponto médio entre valores consecutivos
        return (uniq[:-1] + uniq[1:]) / 2 if len(uniq) > 1 else uniq

    def _best_split(self, X, y):
        m, n_features = X.shape
        if m < self.min_samples_split:
            return None, None

        parent_gini = self._gini(y)
        if parent_gini == 0.0:
            return None, None

        best_gini = parent_gini
        best_idx, best_thr = None, None

        for feature_idx in range(n_features):
            col = X[:, feature_idx]
            for thr in self._candidate_thresholds(col):
                left_mask = col <= thr
                n_left = left_mask.sum()
                n_right = m - n_left
                if n_left == 0 or n_right == 0:
                    continue

                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[~left_mask])
                weighted = (n_left * gini_left + n_right * gini_right) / m

                if weighted < best_gini:
                    best_gini = weighted
                    best_idx, best_thr = feature_idx, thr

        return best_idx, best_thr

    def _majority_class(self, y):
        return int(np.sum(y == 1) >= len(y) / 2) if len(y) > 0 else 0

    def _leaf_proba(self, y):
        return float(np.mean(y == 1)) if len(y) > 0 else 0.0

    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return _Node(value=self._majority_class(y), proba=self._leaf_proba(y))

        feature_idx, threshold = self._best_split(X, y)
        if feature_idx is None:
            return _Node(value=self._majority_class(y), proba=self._leaf_proba(y))

        left_mask = X[:, feature_idx] <= threshold
        n = len(y)
        gini_before = self._gini(y)
        gini_after = (
            left_mask.sum() * self._gini(y[left_mask]) + (~left_mask).sum() * self._gini(y[~left_mask])
        ) / n
        # importância de Gini padrão: fração de amostras que passam por este nó
        # vezes a redução de impureza que o split proporcionou
        self.feature_importances_[feature_idx] += (n / self._n_train) * (gini_before - gini_after)

        left = self._build(X[left_mask], y[left_mask], depth + 1)
        right = self._build(X[~left_mask], y[~left_mask], depth + 1)
        return _Node(feature_idx=feature_idx, threshold=threshold, left=left, right=right)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self._n_features = X.shape[1]
        self._n_train = X.shape[0]
        self.feature_importances_ = np.zeros(self._n_features)
        self.root = self._build(X, y, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ = self.feature_importances_ / total
        return self

    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value
        branch = node.left if x[node.feature_idx] <= node.threshold else node.right
        return self._predict_one(x, branch)

    def _proba_one(self, x, node):
        if node.value is not None:
            return node.proba
        branch = node.left if x[node.feature_idx] <= node.threshold else node.right
        return self._proba_one(x, branch)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x, self.root) for x in X])

    def predict_proba(self, X):
        """Proporção de amostras da classe 1 na folha alcançada por cada ponto
        (estimativa simples de probabilidade, útil para calcular a AUC)."""
        X = np.asarray(X, dtype=float)
        return np.array([self._proba_one(x, self.root) for x in X])

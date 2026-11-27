"""Regressão Logística implementada do zero com Gradiente Descendente."""
import numpy as np


class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.1, n_iter=2000, l2=0.0):
        self.lr = learning_rate
        self.n_iter = n_iter
        self.l2 = l2  # força da regularização L2 (ridge)
        self.w = None
        self.b = None
        self.loss_history = []

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500, 500)  # evita overflow em exp()
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        n_samples, n_features = X.shape

        self.w = np.zeros(n_features)
        self.b = 0.0
        self.loss_history = []

        for _ in range(self.n_iter):
            z = X @ self.w + self.b
            y_pred = self._sigmoid(z)
            error = y_pred - y  # dL/dz

            dw = (X.T @ error) / n_samples + (self.l2 / n_samples) * self.w
            db = np.sum(error) / n_samples

            self.w -= self.lr * dw
            self.b -= self.lr * db

            eps = 1e-12
            loss = -np.mean(y * np.log(y_pred + eps) + (1 - y) * np.log(1 - y_pred + eps))
            self.loss_history.append(loss)

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return self._sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

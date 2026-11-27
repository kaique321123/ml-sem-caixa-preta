"""Rede Neural (MLP) implementada do zero: uma camada oculta, ativação ReLU,
saída sigmoide, treinada por backpropagation com gradiente descendente."""
import numpy as np


class NeuralNetworkScratch:
    def __init__(self, n_hidden=16, learning_rate=0.1, n_iter=3000, l2=0.001, random_state=42):
        self.n_hidden = n_hidden
        self.lr = learning_rate
        self.n_iter = n_iter
        self.l2 = l2
        self.random_state = random_state
        self.W1 = self.b1 = self.W2 = self.b2 = None
        self.loss_history = []

    @staticmethod
    def _relu(z):
        return np.maximum(0, z)

    @staticmethod
    def _relu_grad(z):
        return (z > 0).astype(float)

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _init_weights(self, n_features):
        rng = np.random.default_rng(self.random_state)
        # inicialização He, adequada para ativação ReLU na camada oculta
        self.W1 = rng.normal(0, np.sqrt(2.0 / n_features), size=(n_features, self.n_hidden))
        self.b1 = np.zeros(self.n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / self.n_hidden), size=(self.n_hidden, 1))
        self.b2 = np.zeros(1)

    def _forward(self, X):
        z1 = X @ self.W1 + self.b1          # (n, n_hidden)
        a1 = self._relu(z1)                  # (n, n_hidden)
        z2 = a1 @ self.W2 + self.b2          # (n, 1)
        a2 = self._sigmoid(z2)               # (n, 1) -- saida da rede
        cache = (X, z1, a1, z2, a2)
        return a2, cache

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n_samples, n_features = X.shape
        self._init_weights(n_features)
        self.loss_history = []

        for _ in range(self.n_iter):
            a2, (X_, z1, a1, z2, _) = self._forward(X)

            eps = 1e-12
            data_loss = -np.mean(y * np.log(a2 + eps) + (1 - y) * np.log(1 - a2 + eps))
            reg_loss = (self.l2 / (2 * n_samples)) * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
            self.loss_history.append(data_loss + reg_loss)

            # backpropagation (regra da cadeia, camada de saida -> camada oculta)
            dz2 = (a2 - y) / n_samples                      # (n, 1)
            dW2 = a1.T @ dz2 + (self.l2 / n_samples) * self.W2
            db2 = np.sum(dz2, axis=0)

            da1 = dz2 @ self.W2.T                            # (n, n_hidden)
            dz1 = da1 * self._relu_grad(z1)                  # (n, n_hidden)
            dW1 = X_.T @ dz1 + (self.l2 / n_samples) * self.W1
            db1 = np.sum(dz1, axis=0)

            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

        return self

    def predict_proba(self, X):
        a2, _ = self._forward(np.asarray(X, dtype=float))
        return a2.ravel()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

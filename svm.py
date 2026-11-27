"""SVM implementada do zero.

Duas versões, para dois cenários diferentes:

1) LinearSVMScratch
   Margem suave (soft-margin) linear via gradiente descendente na hinge loss.
   Complexidade O(n_samples * n_features) por época -> escala bem para o
   dataset completo (~7 mil linhas). Use esta para o resultado principal.

2) KernelSVMScratch
   Formulação dual resolvida por uma versão simplificada do algoritmo SMO
   (Sequential Minimal Optimization), com kernel linear ou RBF. É a forma
   "de livro-texto" de fazer SVM com kernel na mão, mas calcula uma matriz de
   kernel O(n_samples^2) e otimiza com laços em Python puro -> extremamente
   lenta em milhares de linhas. Use-a só numa amostra menor do dataset
   (ex.: 500-1000 linhas) se quiser demonstrar o efeito do kernel RBF.
"""
import numpy as np


class LinearSVMScratch:
    """Soft-margin linear SVM: minimiza (lambda/2)||w||^2 + media(hinge loss),
    via gradiente subdiferencial (Pegasos-like), de forma vetorizada."""

    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iter=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iter = n_iter
        self.w = None
        self.b = None
        self.loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y_ = np.where(np.asarray(y) <= 0, -1.0, 1.0)  # {0,1} -> {-1,+1}
        n_samples, n_features = X.shape

        self.w = np.zeros(n_features)
        self.b = 0.0
        self.loss_history = []

        for _ in range(self.n_iter):
            margins = y_ * (X @ self.w + self.b)
            violating = margins < 1  # pontos dentro da margem ou mal classificados

            dw = self.lambda_param * self.w - (X[violating].T @ y_[violating]) / n_samples
            db = -np.sum(y_[violating]) / n_samples

            self.w -= self.lr * dw
            self.b -= self.lr * db

            hinge = np.mean(np.maximum(0, 1 - margins))
            loss = 0.5 * self.lambda_param * np.dot(self.w, self.w) + hinge
            self.loss_history.append(loss)

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


def linear_kernel(X1, X2):
    return X1 @ X2.T


def rbf_kernel(X1, X2, gamma=0.1):
    sq1 = np.sum(X1 ** 2, axis=1).reshape(-1, 1)
    sq2 = np.sum(X2 ** 2, axis=1).reshape(1, -1)
    sq_dists = sq1 + sq2 - 2 * (X1 @ X2.T)
    return np.exp(-gamma * np.maximum(sq_dists, 0))


class KernelSVMScratch:
    """SVM com kernel via SMO simplificado (baseado na versão didática de
    Platt, sem as heurísticas de seleção de par usadas em implementações
    de produção). Ver aviso de desempenho no topo do arquivo."""

    def __init__(self, C=1.0, kernel="rbf", gamma=0.1, tol=1e-3, max_passes=5, max_iter_no_change=5):
        self.C = C
        self.kernel_name = kernel
        self.gamma = gamma
        self.tol = tol
        self.max_passes = max_passes
        self.alpha = None
        self.b = 0.0
        self.X = None
        self.y = None

    def _kernel(self, X1, X2):
        if self.kernel_name == "linear":
            return linear_kernel(X1, X2)
        return rbf_kernel(X1, X2, self.gamma)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y_ = np.where(np.asarray(y) <= 0, -1.0, 1.0)
        n_samples = X.shape[0]

        self.X, self.y = X, y_
        self.alpha = np.zeros(n_samples)
        self.b = 0.0
        K = self._kernel(X, X)  # matriz n x n -- cuidado com o tamanho de n

        rng = np.random.default_rng(42)
        passes = 0
        while passes < self.max_passes:
            num_changed = 0
            for i in range(n_samples):
                f_i = np.sum(self.alpha * y_ * K[:, i]) + self.b
                E_i = f_i - y_[i]

                if (y_[i] * E_i < -self.tol and self.alpha[i] < self.C) or \
                   (y_[i] * E_i > self.tol and self.alpha[i] > 0):

                    j = i
                    while j == i:
                        j = rng.integers(0, n_samples)

                    f_j = np.sum(self.alpha * y_ * K[:, j]) + self.b
                    E_j = f_j - y_[j]

                    alpha_i_old, alpha_j_old = self.alpha[i], self.alpha[j]

                    if y_[i] != y_[j]:
                        L = max(0.0, self.alpha[j] - self.alpha[i])
                        H = min(self.C, self.C + self.alpha[j] - self.alpha[i])
                    else:
                        L = max(0.0, self.alpha[i] + self.alpha[j] - self.C)
                        H = min(self.C, self.alpha[i] + self.alpha[j])
                    if L == H:
                        continue

                    eta = 2 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= 0:
                        continue

                    self.alpha[j] = alpha_j_old - y_[j] * (E_i - E_j) / eta
                    self.alpha[j] = np.clip(self.alpha[j], L, H)
                    if abs(self.alpha[j] - alpha_j_old) < 1e-5:
                        continue

                    self.alpha[i] = alpha_i_old + y_[i] * y_[j] * (alpha_j_old - self.alpha[j])

                    b1 = self.b - E_i - y_[i] * (self.alpha[i] - alpha_i_old) * K[i, i] \
                         - y_[j] * (self.alpha[j] - alpha_j_old) * K[i, j]
                    b2 = self.b - E_j - y_[i] * (self.alpha[i] - alpha_i_old) * K[i, j] \
                         - y_[j] * (self.alpha[j] - alpha_j_old) * K[j, j]

                    if 0 < self.alpha[i] < self.C:
                        self.b = b1
                    elif 0 < self.alpha[j] < self.C:
                        self.b = b2
                    else:
                        self.b = (b1 + b2) / 2

                    num_changed += 1

            passes = passes + 1 if num_changed == 0 else 0

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        K = self._kernel(self.X, X)  # (n_treino, n_novo)
        return (self.alpha * self.y) @ K + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)

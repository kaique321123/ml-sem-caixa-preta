"""Técnicas de balanceamento implementadas do zero (aplicadas só ao treino)."""
import numpy as np


def random_oversample(X, y, random_state=0):
    """Duplica aleatoriamente exemplos da classe minoritária até igualar as contagens."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y).astype(int)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    minority = 1 if n_pos < n_neg else 0
    idx_min = np.where(y == minority)[0]
    n_extra = abs(n_pos - n_neg)
    extra = rng.choice(idx_min, size=n_extra, replace=True)
    return np.vstack([X, X[extra]]), np.concatenate([y, y[extra]])


def smote(X, y, k=5, random_state=0):
    """SMOTE clássico (Chawla et al., 2002): cada ponto sintético é uma interpolação
    x_new = x_i + u * (x_j - x_i), u ~ U(0,1), com x_j um dos k vizinhos mais próximos
    de x_i dentro da própria classe minoritária."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y).astype(int)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    minority = 1 if n_pos < n_neg else 0
    Xm = X[y == minority]
    n_extra = abs(n_pos - n_neg)
    if n_extra == 0:
        return X.copy(), y.copy()
    if len(Xm) < 2:
        raise ValueError("SMOTE requer pelo menos 2 amostras na classe minoritária.")

    k_eff = min(k, len(Xm) - 1)
    sq = np.sum(Xm ** 2, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2 * Xm @ Xm.T
    np.fill_diagonal(d2, np.inf)
    neighbors = np.argsort(d2, axis=1)[:, :k_eff]     # (n_min, k_eff)

    i = rng.integers(0, len(Xm), size=n_extra)
    j = neighbors[i, rng.integers(0, k_eff, size=n_extra)]
    u = rng.random((n_extra, 1))
    X_new = Xm[i] + u * (Xm[j] - Xm[i])
    y_new = np.full(n_extra, minority)
    return np.vstack([X, X_new]), np.concatenate([y, y_new])

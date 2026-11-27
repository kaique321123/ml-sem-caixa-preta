"""Teste de sanidade dos algoritmos com dados sintéticos (sem depender do dataset real)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from ml_scratch import (
    DecisionTreeScratch,
    LinearSVMScratch,
    LogisticRegressionScratch,
    NeuralNetworkScratch,
    StandardScaler,
    train_test_split,
)
from ml_scratch import metrics as m


def make_blobs(n_samples=600, centers=((-2, -2), (2, 2)), std=1.6, random_state=0):
    rng = np.random.default_rng(random_state)
    n_per_class = n_samples // len(centers)
    X_parts, y_parts = [], []
    for label, center in enumerate(centers):
        X_parts.append(rng.normal(loc=center, scale=std, size=(n_per_class, 2)))
        y_parts.append(np.full(n_per_class, label))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def run_all(X, y, dataset_name):
    print(f"\n=== {dataset_name} ({len(y)} amostras) ===")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    models = {
        "Regressao Logistica": LogisticRegressionScratch(learning_rate=0.5, n_iter=1500),
        "Arvore de Decisao": DecisionTreeScratch(max_depth=5),
        "SVM Linear": LinearSVMScratch(learning_rate=0.01, lambda_param=0.01, n_iter=1500),
        "Rede Neural (MLP)": NeuralNetworkScratch(n_hidden=8, learning_rate=0.2, n_iter=1500),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = m.accuracy_score(y_test, y_pred)
        prec = m.precision_score(y_test, y_pred)
        rec = m.recall_score(y_test, y_pred)
        f1 = m.f1_score(y_test, y_pred)

        print(f"{name:22s} | acc={acc:.3f}  precisao={prec:.3f}  recall={rec:.3f}  f1={f1:.3f}")
        assert acc > 0.7, f"{name} teve acuracia muito baixa ({acc:.3f}) -- ha algo quebrado."


if __name__ == "__main__":
    X_lin, y_lin = make_blobs(random_state=0)
    run_all(X_lin, y_lin, "Blobs quase-linearmente separaveis")
    print("\nTodas as implementacoes passaram no teste de sanidade.")

"""Benchmark da SVM com kernel RBF (SMO simplificado) em N clientes do treino."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from ml_scratch import KernelSVMScratch
from ml_scratch.data import evaluate_classifier, prepare_telco_data


def main():
    parser = argparse.ArgumentParser(description="Treina KernelSVMScratch (RBF) em N amostras de treino.")
    parser.add_argument("n", nargs="?", type=int, default=1000, help="Número de clientes de treino (padrão: 1000)")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test, _ = prepare_telco_data()
    rng = np.random.default_rng(0)
    if args.n < len(y_train):
        idx = rng.choice(len(y_train), size=args.n, replace=False)
        Xs, ys = X_train[idx], y_train[idx]
    else:
        Xs, ys = X_train, y_train

    t0 = time.time()
    model = KernelSVMScratch(C=1.0, kernel="rbf", gamma=1 / 30, max_passes=3).fit(Xs, ys)
    fit_t = time.time() - t0

    pred = model.predict(X_test)
    score = model.decision_function(X_test)
    res = {"n": int(len(ys)), "fit_s": round(fit_t, 1), **evaluate_classifier(y_test, pred, score)}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

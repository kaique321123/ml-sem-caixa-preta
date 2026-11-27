"""Compara os 4 modelos com e sem balanceamento (Oversampling aleatório e SMOTE)."""

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_scratch import (
    DecisionTreeScratch,
    LinearSVMScratch,
    LogisticRegressionScratch,
    NeuralNetworkScratch,
    random_oversample,
    smote,
)
from ml_scratch.data import RESULTS_DIR, evaluate_classifier, prepare_telco_data


def make_models():
    return {
        "Regressão Logística": (LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=0.01), "proba"),
        "Árvore de Decisão": (DecisionTreeScratch(max_depth=6, min_samples_split=10), "proba"),
        "SVM Linear": (LinearSVMScratch(learning_rate=0.01, lambda_param=0.001, n_iter=2000), "decision"),
        "Rede Neural": (NeuralNetworkScratch(n_hidden=16, learning_rate=0.1, n_iter=3000, l2=0.001), "proba"),
    }


def main():
    X_train, X_test, y_train, y_test, _ = prepare_telco_data()

    settings = {
        "Sem balanceamento": (X_train, y_train),
        "Oversampling aleatório": random_oversample(X_train, y_train, random_state=0),
        "SMOTE": smote(X_train, y_train, k=5, random_state=0),
    }

    out = {}
    for sname, (Xs, ys) in settings.items():
        for mname, (model, kind) in make_models().items():
            t0 = time.time()
            model.fit(Xs, ys)
            pred = model.predict(X_test)
            score = model.predict_proba(X_test) if kind == "proba" else model.decision_function(X_test)
            r = evaluate_classifier(y_test, pred, score)
            out.setdefault(sname, {})[mname] = r
            print(f"{sname:24s} {mname:20s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()) + f"  ({time.time()-t0:.1f}s)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "resultados_balanceamento.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

"""Versão inicial (3 modelos) mantida apenas por histórico."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_scratch import DecisionTreeScratch, LinearSVMScratch, LogisticRegressionScratch
from ml_scratch.data import RESULTS_DIR, evaluate_classifier, prepare_telco_data
from ml_scratch import metrics as m


def main():
    X_train, X_test, y_train, y_test, _ = prepare_telco_data()

    specs = [
        ("Regressao Logistica", LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=0.01), "proba"),
        ("Arvore de Decisao", DecisionTreeScratch(max_depth=6, min_samples_split=10), "proba"),
        ("SVM Linear", LinearSVMScratch(learning_rate=0.01, lambda_param=0.001, n_iter=2000), "decision"),
    ]

    results = {}
    for name, model, kind in specs:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test) if kind == "proba" else model.decision_function(X_test)
        results[name] = {**evaluate_classifier(y_test, y_pred, y_score), "cm": m.confusion_matrix(y_test, y_pred).tolist()}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "resultados.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

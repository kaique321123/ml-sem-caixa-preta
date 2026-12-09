"""Versão inicial (3 modelos) mantida por histórico; salva em results/legacy/."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml_scratch import DecisionTreeScratch, LinearSVMScratch, LogisticRegressionScratch
from ml_scratch.data import RESULTS_DIR, evaluate_classifier, prepare_telco_data
from ml_scratch import metrics as m


def main():
    X_train, X_test, y_train, y_test, _ = prepare_telco_data()

    specs = [
        ("Regressao Logistica", "Regressão Logística", LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=0.01), "proba"),
        ("Arvore de Decisao", "Árvore de Decisão", DecisionTreeScratch(max_depth=6, min_samples_split=10), "proba"),
        ("SVM Linear", "SVM Linear", LinearSVMScratch(learning_rate=0.01, lambda_param=0.001, n_iter=2000), "decision"),
    ]

    results = {}
    roc_data = {}
    for key, label, model, kind in specs:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test) if kind == "proba" else model.decision_function(X_test)
        results[key] = {**evaluate_classifier(y_test, y_pred, y_score), "cm": m.confusion_matrix(y_test, y_pred).tolist()}
        fpr, tpr, _ = m.roc_curve(y_test, y_score)
        roc_data[label] = (fpr, tpr)

    (RESULTS_DIR / "legacy").mkdir(parents=True, exist_ok=True)
    y_all = np.concatenate([y_train, y_test])
    with open(RESULTS_DIR / "legacy" / "resultados.json", "w", encoding="utf-8") as f:
        json.dump(
            {"n_total": int(len(y_all)), "n_test": int(len(y_test)), "churn_rate": float(y_all.mean()), "results": results},
            f,
            indent=2,
            ensure_ascii=False,
        )

    plt.figure(figsize=(4.2, 3.6))
    colors = {"Regressão Logística": "#1f77b4", "SVM Linear": "#d62728", "Árvore de Decisão": "#2ca02c"}
    for name, (fpr, tpr) in roc_data.items():
        auc_val = m.auc_score(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", color=colors[name], linewidth=1.8)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("Taxa de Falsos Positivos")
    plt.ylabel("Taxa de Verdadeiros Positivos")
    plt.title("Curvas ROC")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "legacy" / "fig_roc.png", dpi=200)
    plt.close()

    metric_names = ["acc", "prec", "rec", "f1"]
    metric_labels = ["Acurácia", "Precisão", "Recall", "F1-score"]
    model_names = ["Regressao Logistica", "Arvore de Decisao", "SVM Linear"]
    model_labels = ["Reg. Logística", "Árvore de Decisão", "SVM Linear"]

    x = np.arange(len(metric_names))
    width = 0.25
    plt.figure(figsize=(4.6, 3.6))
    for i, mn in enumerate(model_names):
        vals = [results[mn][met] for met in metric_names]
        plt.bar(x + (i - 1) * width, vals, width, label=model_labels[i])
    plt.xticks(x, metric_labels)
    plt.ylim(0, 1)
    plt.ylabel("Valor")
    plt.title("Comparação de métricas no conjunto de teste")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "legacy" / "fig_metricas.png", dpi=200)
    plt.close()

    print("Figuras salvas em results/legacy/: fig_roc.png, fig_metricas.png")


if __name__ == "__main__":
    main()

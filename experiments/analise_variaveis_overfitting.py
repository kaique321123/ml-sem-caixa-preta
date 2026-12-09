"""Importância de variáveis, trade-off viés-variância da árvore e regularização L2."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml_scratch import DecisionTreeScratch, LogisticRegressionScratch
from ml_scratch.data import RESULTS_DIR, prepare_telco_data
from ml_scratch import metrics as m


def main():
    X_train_s, X_test_s, y_train, y_test, feature_names = prepare_telco_data()
    feature_names = np.array(feature_names)

    # 1) Coeficientes da Regressão Logística
    log_reg = LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=0.01).fit(X_train_s, y_train)
    order = np.argsort(log_reg.w)
    top_neg = [(feature_names[i], log_reg.w[i]) for i in order[:8]]
    top_pos = [(feature_names[i], log_reg.w[i]) for i in order[::-1][:8]]

    # 2) Gini-importance da Árvore de Decisão
    tree_full = DecisionTreeScratch(max_depth=6, min_samples_split=10).fit(X_train_s, y_train)
    imp = tree_full.feature_importances_
    top_tree = [(feature_names[i], imp[i]) for i in np.argsort(imp)[::-1][:8]]

    # 3) Viés-variância: profundidade da árvore
    depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
    train_accs, test_accs = [], []
    for d in depths:
        t = DecisionTreeScratch(max_depth=d, min_samples_split=10).fit(X_train_s, y_train)
        train_accs.append(m.accuracy_score(y_train, t.predict(X_train_s)))
        test_accs.append(m.accuracy_score(y_test, t.predict(X_test_s)))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(4.4, 3.6))
    plt.plot(depths, train_accs, marker="o", label="Treino")
    plt.plot(depths, test_accs, marker="o", label="Teste")
    plt.xlabel("Profundidade máxima da árvore")
    plt.ylabel("Acurácia")
    plt.title("Viés-variância: profundidade da árvore")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig_bias_variance_tree.png", dpi=200)
    plt.close()

    # 4) Caminho de regularização L2
    l2_values = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    train_accs_lr, test_accs_lr, w_norms = [], [], []
    for l2 in l2_values:
        lr = LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=l2).fit(X_train_s, y_train)
        train_accs_lr.append(m.accuracy_score(y_train, lr.predict(X_train_s)))
        test_accs_lr.append(m.accuracy_score(y_test, lr.predict(X_test_s)))
        w_norms.append(float(np.linalg.norm(lr.w)))

    fig, ax1 = plt.subplots(figsize=(4.4, 3.6))
    ax1.plot(l2_values, train_accs_lr, marker="o", label="Treino")
    ax1.plot(l2_values, test_accs_lr, marker="o", label="Teste")
    ax1.set_xscale("symlog", linthresh=0.001)
    ax1.set_xlabel("Força da regularização L2 (λ)")
    ax1.set_ylabel("Acurácia")
    ax1.set_title("Regularização L2: Regressão Logística")
    ax1.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig_regularizacao_logreg.png", dpi=200)
    plt.close()

    out = {
        "top_pos_logreg": [(n, float(c)) for n, c in top_pos],
        "top_neg_logreg": [(n, float(c)) for n, c in top_neg],
        "top_tree_importance": [(n, float(v)) for n, v in top_tree],
        "depth_sweep": {"depths": depths, "train_acc": train_accs, "test_acc": test_accs},
        "l2_sweep": {"l2": l2_values, "train_acc": train_accs_lr, "test_acc": test_accs_lr, "w_norm": w_norms},
    }
    with open(RESULTS_DIR / "resultados_analise.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("Resultados e figuras salvos em results/.")


if __name__ == "__main__":
    main()

"""Experimento de viés-variância da Rede Neural: varia o tamanho da camada oculta."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ml_scratch import NeuralNetworkScratch
from ml_scratch.data import RESULTS_DIR, prepare_telco_data
from ml_scratch import metrics as m


def main():
    X_train, X_test, y_train, y_test, _ = prepare_telco_data()

    hidden_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    train_accs, test_accs = [], []
    for h in hidden_sizes:
        nn = NeuralNetworkScratch(n_hidden=h, learning_rate=0.1, n_iter=3000, l2=0.001).fit(X_train, y_train)
        train_accs.append(m.accuracy_score(y_train, nn.predict(X_train)))
        test_accs.append(m.accuracy_score(y_test, nn.predict(X_test)))
        print(f"hidden={h:4d}  treino={train_accs[-1]:.3f}  teste={test_accs[-1]:.3f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(4.4, 3.6))
    plt.plot(hidden_sizes, train_accs, marker="o", label="Treino")
    plt.plot(hidden_sizes, test_accs, marker="o", label="Teste")
    plt.xscale("log", base=2)
    plt.xlabel("Neurônios na camada oculta (escala log)")
    plt.ylabel("Acurácia")
    plt.title("Viés-variância: tamanho da camada oculta")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig_bias_variance_nn.png", dpi=200)
    plt.close()

    with open(RESULTS_DIR / "resultados_nn_depth.json", "w", encoding="utf-8") as f:
        json.dump({"hidden_sizes": hidden_sizes, "train_acc": train_accs, "test_acc": test_accs}, f, indent=2)


if __name__ == "__main__":
    main()

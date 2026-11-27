"""Experimento de viés-variância da Rede Neural: varia o número de neurônios da
camada oculta e mede a acurácia de treino e de teste (gera fig_bias_variance_nn.png)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import train_test_split, StandardScaler
from neural_network import NeuralNetworkScratch
import metrics as m
from demo_churn import load_and_preprocess, CSV_PATH

X, y, _ = load_and_preprocess(CSV_PATH)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler(); X_train = sc.fit_transform(X_train); X_test = sc.transform(X_test)

hidden_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
train_accs, test_accs = [], []
for h in hidden_sizes:
    nn = NeuralNetworkScratch(n_hidden=h, learning_rate=0.1, n_iter=3000, l2=0.001).fit(X_train, y_train)
    train_accs.append(m.accuracy_score(y_train, nn.predict(X_train)))
    test_accs.append(m.accuracy_score(y_test, nn.predict(X_test)))
    print(f"hidden={h:4d}  treino={train_accs[-1]:.3f}  teste={test_accs[-1]:.3f}")

plt.figure(figsize=(4.4, 3.6))
plt.plot(hidden_sizes, train_accs, marker="o", label="Treino")
plt.plot(hidden_sizes, test_accs, marker="o", label="Teste")
plt.xscale("log", base=2)
plt.xlabel("Neurônios na camada oculta (escala log)")
plt.ylabel("Acurácia")
plt.title("Viés-variância: tamanho da camada oculta")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("fig_bias_variance_nn.png", dpi=200)
json.dump({"hidden_sizes": hidden_sizes, "train_acc": train_accs, "test_acc": test_accs},
          open("resultados_nn_depth.json", "w"), indent=2)

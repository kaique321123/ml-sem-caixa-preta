"""Extensão da análise: importância de variáveis (coeficientes da Regressão
Logística e Gini-importance da Árvore) e duas curvas de trade-off viés-variância
(profundidade da árvore e regularização L2 da regressão logística)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import train_test_split, StandardScaler
from logistic_regression import LogisticRegressionScratch
from decision_tree import DecisionTreeScratch
import metrics as m
from demo_churn import load_and_preprocess, CSV_PATH

X, y, feature_names = load_and_preprocess(CSV_PATH)
feature_names = np.array(feature_names)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ---------------------------------------------------------------
# 1) Coeficientes da Regressão Logística (top 8 positivos / negativos)
# ---------------------------------------------------------------
log_reg = LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=0.01).fit(X_train_s, y_train)
coefs = log_reg.w
order = np.argsort(coefs)
top_neg = [(feature_names[i], coefs[i]) for i in order[:8]]
top_pos = [(feature_names[i], coefs[i]) for i in order[::-1][:8]]

print("=== Top coeficientes positivos (aumentam risco de churn) ===")
for name, c in top_pos:
    print(f"{name:45s} {c:+.3f}")
print("\n=== Top coeficientes negativos (reduzem risco de churn) ===")
for name, c in top_neg:
    print(f"{name:45s} {c:+.3f}")

# ---------------------------------------------------------------
# 2) Gini-importance da Árvore de Decisão (top 8)
# ---------------------------------------------------------------
tree_full = DecisionTreeScratch(max_depth=6, min_samples_split=10).fit(X_train_s, y_train)
imp = tree_full.feature_importances_
imp_order = np.argsort(imp)[::-1][:8]
top_tree = [(feature_names[i], imp[i]) for i in imp_order]

print("\n=== Top importâncias (Gini) da Árvore de Decisão ===")
for name, v in top_tree:
    print(f"{name:45s} {v:.3f}")

# ---------------------------------------------------------------
# 3) Trade-off viés-variância: profundidade da árvore vs acurácia treino/teste
# ---------------------------------------------------------------
depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
train_accs, test_accs = [], []
for d in depths:
    t = DecisionTreeScratch(max_depth=d, min_samples_split=10).fit(X_train_s, y_train)
    train_accs.append(m.accuracy_score(y_train, t.predict(X_train_s)))
    test_accs.append(m.accuracy_score(y_test, t.predict(X_test_s)))

print("\n=== Profundidade x Acuracia (treino/teste) ===")
for d, tr, te in zip(depths, train_accs, test_accs):
    print(f"depth={d:3d}  treino={tr:.3f}  teste={te:.3f}")

plt.figure(figsize=(4.4, 3.6))
plt.plot(depths, train_accs, marker="o", label="Treino")
plt.plot(depths, test_accs, marker="o", label="Teste")
plt.xlabel("Profundidade máxima da árvore")
plt.ylabel("Acurácia")
plt.title("Viés-variância: profundidade da árvore")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("fig_bias_variance_tree.png", dpi=200)
plt.close()

# ---------------------------------------------------------------
# 4) Caminho de regularização: L2 da Regressão Logística
# ---------------------------------------------------------------
l2_values = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
train_accs_lr, test_accs_lr, w_norms = [], [], []
for l2 in l2_values:
    lr = LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=l2).fit(X_train_s, y_train)
    train_accs_lr.append(m.accuracy_score(y_train, lr.predict(X_train_s)))
    test_accs_lr.append(m.accuracy_score(y_test, lr.predict(X_test_s)))
    w_norms.append(float(np.linalg.norm(lr.w)))

print("\n=== L2 x Acuracia (treino/teste) e norma de w ===")
for l2, tr, te, wn in zip(l2_values, train_accs_lr, test_accs_lr, w_norms):
    print(f"l2={l2:8.3f}  treino={tr:.3f}  teste={te:.3f}  ||w||={wn:.2f}")

fig, ax1 = plt.subplots(figsize=(4.4, 3.6))
ax1.plot(l2_values, train_accs_lr, marker="o", label="Treino")
ax1.plot(l2_values, test_accs_lr, marker="o", label="Teste")
ax1.set_xscale("symlog", linthresh=0.001)
ax1.set_xlabel("Força da regularização L2 (λ)")
ax1.set_ylabel("Acurácia")
ax1.set_title("Regularização L2: Regressão Logística")
ax1.legend(fontsize=8, loc="lower left")
plt.tight_layout()
plt.savefig("fig_regularizacao_logreg.png", dpi=200)
plt.close()

# ---------------------------------------------------------------
# salvar tudo em JSON para referencia
# ---------------------------------------------------------------
out = {
    "top_pos_logreg": [(n, float(c)) for n, c in top_pos],
    "top_neg_logreg": [(n, float(c)) for n, c in top_neg],
    "top_tree_importance": [(n, float(v)) for n, v in top_tree],
    "depth_sweep": {"depths": depths, "train_acc": train_accs, "test_acc": test_accs},
    "l2_sweep": {"l2": l2_values, "train_acc": train_accs_lr, "test_acc": test_accs_lr, "w_norm": w_norms},
}
with open("resultados_v2.json", "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print("\nFiguras salvas: fig_bias_variance_tree.png, fig_regularizacao_logreg.png")

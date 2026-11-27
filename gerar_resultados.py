"""Roda o pipeline completo no dataset real e salva: métricas (JSON),
tabela comparativa (txt) e duas figuras (curvas ROC e barras de métricas)
para uso no artigo em LaTeX."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import train_test_split, StandardScaler
from logistic_regression import LogisticRegressionScratch
from decision_tree import DecisionTreeScratch
from svm import LinearSVMScratch
import metrics as m
from demo_churn import load_and_preprocess, CSV_PATH

X, y, feature_names = load_and_preprocess(CSV_PATH)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

results = {}
roc_data = {}

log_reg = LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=0.01).fit(X_train, y_train)
y_pred = log_reg.predict(X_test)
y_score = log_reg.predict_proba(X_test)
fpr, tpr, _ = m.roc_curve(y_test, y_score)
results["Regressao Logistica"] = dict(
    acc=m.accuracy_score(y_test, y_pred), prec=m.precision_score(y_test, y_pred),
    rec=m.recall_score(y_test, y_pred), f1=m.f1_score(y_test, y_pred),
    auc=m.auc_score(fpr, tpr), cm=m.confusion_matrix(y_test, y_pred).tolist(),
)
roc_data["Regressão Logística"] = (fpr, tpr)

tree = DecisionTreeScratch(max_depth=6, min_samples_split=10).fit(X_train, y_train)
y_pred = tree.predict(X_test)
y_score = tree.predict_proba(X_test)
fpr_tree, tpr_tree, _ = m.roc_curve(y_test, y_score)
results["Arvore de Decisao"] = dict(
    acc=m.accuracy_score(y_test, y_pred), prec=m.precision_score(y_test, y_pred),
    rec=m.recall_score(y_test, y_pred), f1=m.f1_score(y_test, y_pred),
    auc=m.auc_score(fpr_tree, tpr_tree), cm=m.confusion_matrix(y_test, y_pred).tolist(),
)
roc_data["Árvore de Decisão"] = (fpr_tree, tpr_tree)

svm = LinearSVMScratch(learning_rate=0.01, lambda_param=0.001, n_iter=2000).fit(X_train, y_train)
y_pred = svm.predict(X_test)
y_score = svm.decision_function(X_test)
fpr, tpr, _ = m.roc_curve(y_test, y_score)
results["SVM Linear"] = dict(
    acc=m.accuracy_score(y_test, y_pred), prec=m.precision_score(y_test, y_pred),
    rec=m.recall_score(y_test, y_pred), f1=m.f1_score(y_test, y_pred),
    auc=m.auc_score(fpr, tpr), cm=m.confusion_matrix(y_test, y_pred).tolist(),
)
roc_data["SVM Linear"] = (fpr, tpr)

with open("resultados.json", "w") as f:
    json.dump({"n_total": len(y), "n_test": len(y_test), "churn_rate": float(y.mean()), "results": results}, f, indent=2)

print(json.dumps(results, indent=2))

# --- Figura 1: curvas ROC ---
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
plt.savefig("fig_roc.png", dpi=200)
plt.close()

# --- Figura 2: barras comparativas ---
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
plt.savefig("fig_metricas.png", dpi=200)
plt.close()

print("\nFiguras salvas: fig_roc.png, fig_metricas.png")

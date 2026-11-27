"""Re-roda os 4 modelos (incluindo a Rede Neural) juntos, para gerar a tabela
e as figuras finais com os 4 de uma vez, de forma consistente."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import train_test_split, StandardScaler
from logistic_regression import LogisticRegressionScratch
from decision_tree import DecisionTreeScratch
from svm import LinearSVMScratch
from neural_network import NeuralNetworkScratch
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
y_pred = log_reg.predict(X_test); y_score = log_reg.predict_proba(X_test)
fpr, tpr, _ = m.roc_curve(y_test, y_score)
results["Regressao Logistica"] = dict(acc=m.accuracy_score(y_test, y_pred), prec=m.precision_score(y_test, y_pred),
    rec=m.recall_score(y_test, y_pred), f1=m.f1_score(y_test, y_pred), auc=m.auc_score(fpr, tpr))
roc_data["Regressão Logística"] = (fpr, tpr)

tree = DecisionTreeScratch(max_depth=6, min_samples_split=10).fit(X_train, y_train)
y_pred = tree.predict(X_test); y_score = tree.predict_proba(X_test)
fpr, tpr, _ = m.roc_curve(y_test, y_score)
results["Arvore de Decisao"] = dict(acc=m.accuracy_score(y_test, y_pred), prec=m.precision_score(y_test, y_pred),
    rec=m.recall_score(y_test, y_pred), f1=m.f1_score(y_test, y_pred), auc=m.auc_score(fpr, tpr))
roc_data["Árvore de Decisão"] = (fpr, tpr)

svm = LinearSVMScratch(learning_rate=0.01, lambda_param=0.001, n_iter=2000).fit(X_train, y_train)
y_pred = svm.predict(X_test); y_score = svm.decision_function(X_test)
fpr, tpr, _ = m.roc_curve(y_test, y_score)
results["SVM Linear"] = dict(acc=m.accuracy_score(y_test, y_pred), prec=m.precision_score(y_test, y_pred),
    rec=m.recall_score(y_test, y_pred), f1=m.f1_score(y_test, y_pred), auc=m.auc_score(fpr, tpr))
roc_data["SVM Linear"] = (fpr, tpr)

nn = NeuralNetworkScratch(n_hidden=16, learning_rate=0.1, n_iter=3000, l2=0.001).fit(X_train, y_train)
y_pred = nn.predict(X_test); y_score = nn.predict_proba(X_test)
fpr, tpr, _ = m.roc_curve(y_test, y_score)
results["Rede Neural"] = dict(acc=m.accuracy_score(y_test, y_pred), prec=m.precision_score(y_test, y_pred),
    rec=m.recall_score(y_test, y_pred), f1=m.f1_score(y_test, y_pred), auc=m.auc_score(fpr, tpr))
roc_data["Rede Neural"] = (fpr, tpr)

for k, v in results.items():
    print(k, {kk: round(vv, 3) for kk, vv in v.items()})

with open("resultados_v3.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Figura 1: ROC com os 4 modelos
plt.figure(figsize=(4.4, 3.7))
colors = {"Regressão Logística": "#1f77b4", "Árvore de Decisão": "#2ca02c", "SVM Linear": "#d62728", "Rede Neural": "#9467bd"}
for name, (fpr, tpr) in roc_data.items():
    auc_val = m.auc_score(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", color=colors[name], linewidth=1.6)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
plt.xlabel("Taxa de Falsos Positivos")
plt.ylabel("Taxa de Verdadeiros Positivos")
plt.title("Curvas ROC")
plt.legend(loc="lower right", fontsize=7)
plt.tight_layout()
plt.savefig("fig_roc_v2.png", dpi=200)
plt.close()

# Figura 2: barras com os 4 modelos
metric_names = ["acc", "prec", "rec", "f1"]
metric_labels = ["Acurácia", "Precisão", "Recall", "F1-score"]
model_names = list(results.keys())
model_labels = ["Reg. Logística", "Árvore de Decisão", "SVM Linear", "Rede Neural"]

x = np.arange(len(metric_names))
width = 0.2
plt.figure(figsize=(5.0, 3.7))
for i, mn in enumerate(model_names):
    vals = [results[mn][met] for met in metric_names]
    plt.bar(x + (i - 1.5) * width, vals, width, label=model_labels[i])
plt.xticks(x, metric_labels)
plt.ylim(0, 1)
plt.ylabel("Valor")
plt.title("Comparação de métricas no conjunto de teste")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig("fig_metricas_v2.png", dpi=200)
plt.close()

print("\nFiguras salvas: fig_roc_v2.png, fig_metricas_v2.png")

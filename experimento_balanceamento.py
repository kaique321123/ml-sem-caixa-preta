import json, time
import numpy as np
from preprocessing import train_test_split, StandardScaler
from logistic_regression import LogisticRegressionScratch
from decision_tree import DecisionTreeScratch
from svm import LinearSVMScratch
from neural_network import NeuralNetworkScratch
from balancing import random_oversample, smote
import metrics as m
from demo_churn import load_and_preprocess, CSV_PATH

X, y, _ = load_and_preprocess(CSV_PATH)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler(); X_train = sc.fit_transform(X_train); X_test = sc.transform(X_test)

settings = {
    "Sem balanceamento": (X_train, y_train),
    "Oversampling aleatório": random_oversample(X_train, y_train, random_state=0),
    "SMOTE": smote(X_train, y_train, k=5, random_state=0),
}
for k_, (Xs, ys) in settings.items():
    print(k_, Xs.shape, "prop. churn no treino:", round(float(ys.mean()), 3))

def make_models():
    return {
        "Regressão Logística": (LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=0.01), "proba"),
        "Árvore de Decisão": (DecisionTreeScratch(max_depth=6, min_samples_split=10), "proba"),
        "SVM Linear": (LinearSVMScratch(learning_rate=0.01, lambda_param=0.001, n_iter=2000), "decision"),
        "Rede Neural": (NeuralNetworkScratch(n_hidden=16, learning_rate=0.1, n_iter=3000, l2=0.001), "proba"),
    }

out = {}
for sname, (Xs, ys) in settings.items():
    for mname, (model, kind) in make_models().items():
        t0 = time.time()
        model.fit(Xs, ys)
        pred = model.predict(X_test)
        score = model.predict_proba(X_test) if kind == "proba" else model.decision_function(X_test)
        fpr, tpr, _ = m.roc_curve(y_test, score)
        r = dict(acc=m.accuracy_score(y_test, pred), prec=m.precision_score(y_test, pred),
                 rec=m.recall_score(y_test, pred), f1=m.f1_score(y_test, pred), auc=m.auc_score(fpr, tpr))
        out.setdefault(sname, {})[mname] = r
        print(f"{sname:24s} {mname:20s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()) + f"  ({time.time()-t0:.1f}s)")

json.dump(out, open("resultados_balanceamento.json", "w"), indent=2, ensure_ascii=False)

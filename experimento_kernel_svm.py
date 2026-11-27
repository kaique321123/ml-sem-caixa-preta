import sys, time, json
import numpy as np
from preprocessing import train_test_split, StandardScaler
from svm import KernelSVMScratch
import metrics as m
from demo_churn import load_and_preprocess, CSV_PATH

X, y, _ = load_and_preprocess(CSV_PATH)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler(); X_train = sc.fit_transform(X_train); X_test = sc.transform(X_test)

n = int(sys.argv[1])
rng = np.random.default_rng(0)
if n < len(y_train):
    idx = rng.choice(len(y_train), size=n, replace=False)
    Xs, ys = X_train[idx], y_train[idx]
else:
    Xs, ys = X_train, y_train

t0 = time.time()
k = KernelSVMScratch(C=1.0, kernel="rbf", gamma=1/30, max_passes=3).fit(Xs, ys)
fit_t = time.time() - t0
pred = k.predict(X_test); score = k.decision_function(X_test)
fpr, tpr, _ = m.roc_curve(y_test, score)
res = dict(n=int(len(ys)), fit_s=round(fit_t,1), acc=m.accuracy_score(y_test,pred), prec=m.precision_score(y_test,pred),
           rec=m.recall_score(y_test,pred), f1=m.f1_score(y_test,pred), auc=m.auc_score(fpr,tpr))
print(json.dumps(res))

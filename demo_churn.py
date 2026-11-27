"""Pipeline completo no dataset real Telco Customer Churn.

Baixe o CSV em:
  https://www.kaggle.com/datasets/blastchar/telco-customer-churn
e coloque o arquivo "WA_Fn-UseC_-Telco-Customer-Churn.csv" na mesma pasta
deste script (ou ajuste CSV_PATH abaixo).

Só usa pandas para leitura/limpeza dos dados (não é um "algoritmo de ML").
Os três modelos e todas as métricas são as implementações do zero dos
outros arquivos deste projeto -- nenhuma chamada a scikit-learn.
"""
import os
import numpy as np
import pandas as pd

from preprocessing import train_test_split, StandardScaler
from logistic_regression import LogisticRegressionScratch
from decision_tree import DecisionTreeScratch
from svm import LinearSVMScratch
import metrics as m

CSV_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_and_preprocess(path):
    df = pd.read_csv(path)

    df = df.drop(columns=["customerID"])

    # TotalCharges vem como string e tem alguns valores em branco
    # (clientes com tenure=0); convertemos para numero e preenchemos com 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    df = df.drop(columns=["Churn"])

    # one-hot encoding das colunas categoricas (pré-processamento, não é o
    # algoritmo de ML em si)
    df_encoded = pd.get_dummies(df, drop_first=True)

    X = df_encoded.to_numpy(dtype=float)
    return X, y, df_encoded.columns.tolist()


def print_report(name, y_test, y_pred, y_score):
    acc = m.accuracy_score(y_test, y_pred)
    prec = m.precision_score(y_test, y_pred)
    rec = m.recall_score(y_test, y_pred)
    f1 = m.f1_score(y_test, y_pred)
    fpr, tpr, _ = m.roc_curve(y_test, y_score)
    auc = m.auc_score(fpr, tpr)
    cm = m.confusion_matrix(y_test, y_pred)

    print(f"\n--- {name} ---")
    print(f"Acuracia:  {acc:.3f}")
    print(f"Precisao:  {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print(f"F1-score:  {f1:.3f}")
    print(f"AUC:       {auc:.3f}")
    print(f"Matriz de confusao [[TN, FP], [FN, TP]]:\n{cm}")


def main():
    if not os.path.exists(CSV_PATH):
        print(f"Arquivo '{CSV_PATH}' nao encontrado nesta pasta.")
        print("Baixe o dataset em:")
        print("  https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        print("e coloque o CSV aqui antes de rodar este script.")
        return

    X, y, feature_names = load_and_preprocess(CSV_PATH)
    print(f"Dataset carregado: {X.shape[0]} linhas, {X.shape[1]} colunas apos one-hot encoding.")
    print(f"Proporcao de churn: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # --- Regressao Logistica ---
    log_reg = LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=0.01)
    log_reg.fit(X_train, y_train)
    y_pred = log_reg.predict(X_test)
    y_score = log_reg.predict_proba(X_test)
    print_report("Regressao Logistica", y_test, y_pred, y_score)

    # --- Arvore de Decisao ---
    tree = DecisionTreeScratch(max_depth=6, min_samples_split=10)
    tree.fit(X_train, y_train)
    y_pred = tree.predict(X_test)
    print_report("Arvore de Decisao", y_test, y_pred, y_pred.astype(float))

    # --- SVM Linear ---
    svm = LinearSVMScratch(learning_rate=0.01, lambda_param=0.001, n_iter=2000)
    svm.fit(X_train, y_train)
    y_pred = svm.predict(X_test)
    y_score = svm.decision_function(X_test)
    print_report("SVM Linear", y_test, y_pred, y_score)


if __name__ == "__main__":
    main()

"""Pipeline completo no dataset real Telco Customer Churn."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_scratch import (
    DecisionTreeScratch,
    LinearSVMScratch,
    LogisticRegressionScratch,
    NeuralNetworkScratch,
)
from ml_scratch.data import DEFAULT_CSV_PATH, evaluate_classifier, prepare_telco_data
from ml_scratch import metrics as m


def print_report(name, y_test, y_pred, y_score):
    res = evaluate_classifier(y_test, y_pred, y_score)
    cm = m.confusion_matrix(y_test, y_pred)

    print(f"\n--- {name} ---")
    print(f"Acuracia:  {res['acc']:.3f}")
    print(f"Precisao:  {res['prec']:.3f}")
    print(f"Recall:    {res['rec']:.3f}")
    print(f"F1-score:  {res['f1']:.3f}")
    print(f"AUC:       {res['auc']:.3f}")
    print(f"Matriz de confusao [[TN, FP], [FN, TP]]:\n{cm}")


def main():
    if not DEFAULT_CSV_PATH.exists():
        print(f"Arquivo '{DEFAULT_CSV_PATH.name}' nao encontrado na raiz do projeto.")
        print("Baixe o dataset em:")
        print("  https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        print(f"e salve em: {DEFAULT_CSV_PATH}")
        return

    X_train, X_test, y_train, y_test, feature_names = prepare_telco_data(DEFAULT_CSV_PATH)
    print(f"Dataset carregado: {len(y_train) + len(y_test)} linhas, {len(feature_names)} features.")

    models = [
        ("Regressao Logistica", LogisticRegressionScratch(learning_rate=0.3, n_iter=2000, l2=0.01), "proba"),
        ("Arvore de Decisao", DecisionTreeScratch(max_depth=6, min_samples_split=10), "proba"),
        ("SVM Linear", LinearSVMScratch(learning_rate=0.01, lambda_param=0.001, n_iter=2000), "decision"),
        ("Rede Neural (MLP)", NeuralNetworkScratch(n_hidden=16, learning_rate=0.1, n_iter=3000, l2=0.001), "proba"),
    ]

    for name, model, score_kind in models:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test) if score_kind == "proba" else model.decision_function(X_test)
        print_report(name, y_test, y_pred, y_score)


if __name__ == "__main__":
    main()

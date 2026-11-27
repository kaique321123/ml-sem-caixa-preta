"""Utilitários compartilhados de carga, pré-processamento e avaliação."""

from pathlib import Path
import pandas as pd

from . import metrics as m
from .preprocessing import StandardScaler, train_test_split

DEFAULT_CSV_PATH = Path(__file__).resolve().parents[2] / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def load_and_preprocess(path=DEFAULT_CSV_PATH):
    """Carrega o CSV Telco Customer Churn, limpa valores ausentes e aplica one-hot encoding."""
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])

    # TotalCharges vem como string e tem 11 valores em branco (tenure=0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    df = df.drop(columns=["Churn"])
    df_encoded = pd.get_dummies(df, drop_first=True)

    X = df_encoded.to_numpy(dtype=float)
    return X, y, df_encoded.columns.tolist()


def prepare_telco_data(path=DEFAULT_CSV_PATH, test_size=0.2, random_state=42):
    """Carrega, divide em treino/teste estratificado e padroniza com StandardScaler."""
    X, y, feature_names = load_and_preprocess(path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train, y_test, feature_names


def evaluate_classifier(y_true, y_pred, y_score):
    """Calcula o dicionário padrão de métricas de classificação binária."""
    fpr, tpr, _ = m.roc_curve(y_true, y_score)
    return {
        "acc": m.accuracy_score(y_true, y_pred),
        "prec": m.precision_score(y_true, y_pred),
        "rec": m.recall_score(y_true, y_pred),
        "f1": m.f1_score(y_true, y_pred),
        "auc": m.auc_score(fpr, tpr),
    }

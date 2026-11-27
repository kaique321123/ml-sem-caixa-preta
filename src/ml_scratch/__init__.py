"""Pacote ml_scratch: algoritmos de Machine Learning implementados do zero com NumPy."""

from .balancing import random_oversample, smote
from .decision_tree import DecisionTreeScratch
from .logistic_regression import LogisticRegressionScratch
from .neural_network import NeuralNetworkScratch
from .preprocessing import StandardScaler, train_test_split
from .svm import KernelSVMScratch, LinearSVMScratch

__all__ = [
    "LogisticRegressionScratch",
    "DecisionTreeScratch",
    "LinearSVMScratch",
    "KernelSVMScratch",
    "NeuralNetworkScratch",
    "StandardScaler",
    "train_test_split",
    "random_oversample",
    "smote",
]

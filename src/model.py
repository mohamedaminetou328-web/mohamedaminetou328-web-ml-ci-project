# src/model.py
# Données, modèle et découpage train/test du projet (régression logistique sur Breast Cancer Wisconsin)
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
 

def load_data():
    """Charge le dataset (569 observations, 30 variables numériques, cible binaire)."""
    dataset = load_breast_cancer()
    return dataset.data, dataset.target


def build_model():
    """Pipeline : normalisation (StandardScaler) puis régression logistique."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, C=1e-9, random_state=42))
    ])


def get_data_split():
    """Découpage 80/20 stratifié et reproductible (random_state fixé)."""
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

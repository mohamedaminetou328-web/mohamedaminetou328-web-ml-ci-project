# src/train.py
# Entraînement, évaluation et sauvegarde des artefacts (modèle + métriques)
#   Utilisation :  python -m src.train
import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.model import build_model, get_data_split


def compute_metrics(y_true, y_pred):
    """Calcule les métriques de classification (converties en float pour le format JSON)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred)),
    }


def train_and_evaluate():
    """Entraîne le modèle sur le train, l'évalue sur le test indépendant. Retourne (modèle, métriques)."""
    X_train, X_test, y_train, y_test = get_data_split()
    model = build_model()
    model.fit(X_train, y_train)
    metrics = compute_metrics(y_test, model.predict(X_test))
    return model, metrics


def save_artifacts(model, metrics, model_path="models/model.joblib", metrics_path="reports/metrics.json"):
    """Sauvegarde le modèle (joblib) et les métriques (JSON). Crée les dossiers si besoin."""
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)


def main():
    model, metrics = train_and_evaluate()
    save_artifacts(model, metrics)
    print("Entraînement terminé.", metrics)


if __name__ == "__main__":
    main()

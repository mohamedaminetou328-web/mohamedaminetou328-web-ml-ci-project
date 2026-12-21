# tests/test_model.py  — TESTS D'INTÉGRATION ET DU MODÈLE
import json

import joblib
import numpy as np

from src.model import build_model
from src.train import save_artifacts


def test_training_and_predictions(split, trained):
    X_train, X_test, y_train, y_test = split
    model, _ = trained
    predictions = model.predict(X_test)

    assert len(predictions) == len(y_test)            # une prédiction par exemple
    assert set(predictions).issubset({0, 1})          # classes autorisées
    assert np.isfinite(predictions).all()             # valeurs finies


def test_probabilities_are_valid(split, trained):
    _, X_test, _, _ = split
    model, _ = trained
    proba = model.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_model_predicts_both_classes(split, trained):
    # Garde-fou : un modèle qui prédit toujours la même classe "s'exécute" sans erreur mais est inutile.
    _, X_test, _, _ = split
    model, _ = trained
    assert len(set(model.predict(X_test))) == 2


def test_training_is_reproducible(split):
    X_train, X_test, y_train, _ = split
    m1, m2 = build_model().fit(X_train, y_train), build_model().fit(X_train, y_train)
    assert np.array_equal(m1.predict(X_test), m2.predict(X_test))


def test_scaler_fitted_on_train_only(split, trained):
    # Absence de fuite de données : la moyenne apprise par le scaler est celle du TRAIN, pas du jeu complet.
    X_train, _, _, _ = split
    model, _ = trained
    assert np.allclose(model.named_steps["scaler"].mean_, X_train.mean(axis=0))


def test_artifacts_saved_and_loadable(split, trained, tmp_path):
    _, X_test, _, _ = split
    model, metrics = trained
    model_path, metrics_path = tmp_path / "model.joblib", tmp_path / "metrics.json"
    save_artifacts(model, metrics, str(model_path), str(metrics_path))

    assert model_path.exists() and metrics_path.exists()
    reloaded = joblib.load(model_path)                                     # le fichier est chargeable
    assert np.array_equal(reloaded.predict(X_test), model.predict(X_test))  # et donne les mêmes prédictions
    assert json.loads(metrics_path.read_text()) == metrics

# tests/conftest.py
# Fixtures partagées : le modèle est entraîné UNE seule fois par session de tests
# (les tests ne dépendent donc d'aucun fichier généré à l'avance : ils fonctionnent aussi en CI).
import pytest

from src.model import get_data_split
from src.train import train_and_evaluate


@pytest.fixture(scope="session")
def split():
    return get_data_split()          # X_train, X_test, y_train, y_test


@pytest.fixture(scope="session")
def trained():
    model, metrics = train_and_evaluate()
    return model, metrics

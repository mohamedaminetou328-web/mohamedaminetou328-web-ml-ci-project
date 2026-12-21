# tests/test_data.py  — TESTS DE DONNÉES (structure et qualité)
import numpy as np

from src.model import load_data, get_data_split


def test_data_shape():
    X, y = load_data()
    assert X.shape[0] == len(y)           # une cible par observation
    assert X.shape == (569, 30)           # 569 observations, 30 variables


def test_no_missing_or_infinite_values():
    X, y = load_data()
    assert not np.isnan(X).any()
    assert np.isfinite(X).all()
    assert not np.isnan(y.astype(float)).any()


def test_target_is_binary_with_both_classes():
    _, y = load_data()
    assert set(np.unique(y)) == {0, 1}
    # aucune classe quasi absente : chaque classe représente au moins 30 % des données
    assert min(np.mean(y == 0), np.mean(y == 1)) >= 0.30


def test_split_sizes_and_stratification(split):
    X_train, X_test, y_train, y_test = split
    assert len(X_train) + len(X_test) == 569
    assert len(X_test) == round(0.2 * 569)
    assert X_train.shape[1] == X_test.shape[1] == 30
    # stratification : proportion de la classe 1 quasi identique dans train et test
    assert abs(y_train.mean() - y_test.mean()) < 0.02


def test_split_is_reproducible():
    a, b = get_data_split(), get_data_split()
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[3], b[3])

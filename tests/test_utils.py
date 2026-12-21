# tests/test_utils.py  — TESTS UNITAIRES (fonction isolée)
import numpy as np
import pandas as pd

from src.utils import remove_missing_rows
from src.train import compute_metrics


def test_remove_missing_rows():
    df = pd.DataFrame({"x": [1, None, 3]})
    result = remove_missing_rows(df)
    assert len(result) == 2
    assert result["x"].isna().sum() == 0


def test_remove_missing_rows_keeps_complete_data():
    df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    assert remove_missing_rows(df).equals(df)


def test_compute_metrics_known_values():
    # 4 exemples : 3 bien classés, 1 faux négatif -> valeurs calculables à la main
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 0, 0])
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == 0.75
    assert m["precision"] == 1.0          # aucun faux positif
    assert m["recall"] == 0.5             # 1 vrai positif sur 2 positifs réels
    assert abs(m["f1_score"] - 2 / 3) < 1e-9


def test_compute_metrics_perfect_prediction():
    y = np.array([0, 1, 1, 0])
    assert all(v == 1.0 for v in compute_metrics(y, y).values())

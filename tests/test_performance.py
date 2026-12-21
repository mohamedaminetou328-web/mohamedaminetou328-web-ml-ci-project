# tests/test_performance.py  — TESTS DE PERFORMANCE (seuils minimaux de qualité)
# Les métriques sont calculées sur le jeu de TEST indépendant (jamais vu à l'entraînement).
# Les seuils sont pédagogiques : à adapter selon le coût des erreurs du problème réel.

MIN_ACCURACY = 0.90
MIN_RECALL = 0.90      # en diagnostic médical, un faux négatif est plus grave qu'un faux positif


def test_metrics_are_computed(trained):
    _, metrics = trained
    assert set(metrics) == {"accuracy", "precision", "recall", "f1_score"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_model_accuracy(trained):
    _, metrics = trained
    assert metrics["accuracy"] >= MIN_ACCURACY, f"accuracy trop faible : {metrics['accuracy']:.3f}"


def test_model_recall(trained):
    _, metrics = trained
    assert metrics["recall"] >= MIN_RECALL, f"recall trop faible : {metrics['recall']:.3f}"

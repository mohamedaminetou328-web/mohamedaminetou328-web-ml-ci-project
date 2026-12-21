# src/utils.py
# Petites fonctions utilitaires, testées unitairement (tests/test_utils.py)


def remove_missing_rows(df):
    """Supprime les lignes contenant au moins une valeur manquante."""
    return df.dropna()

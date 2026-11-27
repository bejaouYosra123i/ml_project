"""Tests unitaires de model_pipeline.py."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import prepare_data, train_model


def make_fake_csv(tmp_path):
    """Crée un petit CSV factice avec les mêmes colonnes que Churn_Modelling."""
    n = 20
    df = pd.DataFrame(
        {
            "RowNumber": range(n),
            "CustomerId": range(n),
            "Surname": ["X"] * n,
            "CreditScore": [600 + i for i in range(n)],
            "Geography": ["France"] * n,
            "Gender": ["Male", "Female"] * (n // 2),
            "Age": [30 + i for i in range(n)],
            "Tenure": [i % 10 for i in range(n)],
            "Balance": [1000.0 * i for i in range(n)],
            "NumOfProducts": [1, 2] * (n // 2),
            "HasCrCard": [1, 0] * (n // 2),
            "IsActiveMember": [1, 0] * (n // 2),
            "EstimatedSalary": [50000.0 + i for i in range(n)],
            "Exited": [0, 1] * (n // 2),
        }
    )
    path = tmp_path / "fake.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_prepare_data_split(tmp_path):
    """Le découpage doit donner 20 % de test et retirer la cible de X."""
    csv_path = make_fake_csv(tmp_path)
    X_train, X_test, y_train, y_test = prepare_data(csv_path, test_size=0.2)
    assert len(X_test) == 4
    assert len(X_train) == 16
    assert "Exited" not in X_train.columns


def test_train_model(tmp_path):
    """Le modèle doit être un Random Forest capable de prédire."""
    csv_path = make_fake_csv(tmp_path)
    X_train, X_test, y_train, y_test = prepare_data(csv_path)
    model = train_model(X_train, y_train, n_estimators=5)
    assert isinstance(model, RandomForestClassifier)
    assert len(model.predict(X_test)) == len(X_test)

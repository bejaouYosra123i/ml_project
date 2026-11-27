"""Pipeline ML : prédiction du churn des clients."""

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib


def prepare_data(csv_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Charge le CSV, nettoie les données et les sépare en train/test.

    Args:
        csv_path: chemin du fichier CSV.
        test_size: proportion des données réservée au test (0.2 = 20 %).
        random_state: graine pour avoir toujours le même découpage.

    Returns:
        X_train, X_test, y_train, y_test
    """
    # 1. Charger les données
    df = pd.read_csv(csv_path)

    # 2. Encoder Gender (Female/Male -> 0/1) car le modèle veut des nombres
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # 3. Supprimer les colonnes inutiles pour la prédiction
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname", "Geography"])

    # 4. Séparer les variables explicatives (X) de la cible (y)
    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    # 5. Découper en jeu d'entraînement et jeu de test
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un Random Forest sur les données d'entraînement.

    Args:
        X_train: variables explicatives d'entraînement.
        y_train: cible d'entraînement (Exited).
        n_estimators: nombre d'arbres de la forêt.
        random_state: graine pour des résultats reproductibles.

    Returns:
        Le modèle RandomForestClassifier entraîné.
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle sur le jeu de test et affiche les métriques.

    Args:
        model: modèle entraîné.
        X_test: variables explicatives de test.
        y_test: vraies valeurs de la cible pour le test.

    Returns:
        accuracy: la proportion de bonnes prédictions (entre 0 et 1).
    """
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy : {accuracy * 100:.2f} %")
    print("\nMatrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))

    return accuracy


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle entraîné dans un fichier joblib.

    Args:
        model: modèle entraîné à sauvegarder.
        path: chemin du fichier de sortie.
    """
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé depuis un fichier joblib.

    Args:
        path: chemin du fichier à charger.

    Returns:
        Le modèle chargé, prêt à faire des prédictions.
    """
    model = joblib.load(path)
    print(f"Modèle chargé depuis : {path}")
    return model

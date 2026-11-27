"""Pipeline Prefect : orchestration des étapes du projet churn."""

import os
import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

MODEL_PATH = "classifier.joblib"
# On ne cible que nos fichiers pour ne pas scanner le venv (trop long)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_command(args):
    """Lance un module Python (pip, black...) avec le Python du venv."""
    subprocess.run([sys.executable, "-m", *args], check=True)


# ---------- TASKS : DÉPENDANCES ----------
REPO_URL = "https://github.com/bejaouYosra123i/ml_project.git"
REPO_DIR = "projet_clone"


@task(name="Récupérer le projet (git)")
def fetch_project():
    """Clone le dépôt distant, ou le met à jour s'il existe déjà."""
    if os.path.isdir(os.path.join(REPO_DIR, ".git")):
        subprocess.run(["git", "-C", REPO_DIR, "pull"], check=True)
    else:
        subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)


@task(name="Installer les dépendances")
def install_dependencies_task():
    run_command(["pip", "install", "-r", "requirements.txt"])


# ---------- TASKS : SUIVI DU CODE ----------
@task(name="Formatage du code")
def format_code_task():
    run_command(["black", *CODE_FILES])


@task(name="Qualité du code")
def quality_code_task():
    run_command(["flake8", "--max-line-length=120", *CODE_FILES])


@task(name="Sécurité du code")
def security_code_task():
    run_command(["bandit", "-ll", *CODE_FILES])


@task(name="Tests unitaires")
def unit_tests_task():
    run_command(["pytest", "test_model_pipeline.py", "-v"])


# ---------- TASKS : DATA / MODÈLE ----------
@task(name="Préparation des données")
def prepare_data_task():
    return prepare_data()


@task(name="Entraînement du modèle")
def train_model_task(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modèle")
def save_model_task(model):
    save_model(model, MODEL_PATH)


@task(name="Charger le modèle")
def load_model_task():
    return load_model(MODEL_PATH)


@task(name="Évaluer le modèle")
def evaluate_model_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


# ---------- FLOWS ----------
@flow(name="code")
def code_flow():
    fetch_project()
    format_code_task()
    quality_code_task()
    security_code_task()
    unit_tests_task()


@flow(name="all")
def all_flow():
    fetch_project()
    code_flow()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)
    return evaluate_model_task(model, X_test, y_test)


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, X_test, y_test)


# ---------- LANCEMENT EN LIGNE DE COMMANDE ----------
FLOWS = {
    "all": all_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,  # alias utilisé dans l'énoncé
    "evaluate": evaluate_flow,
}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Pipeline Prefect - churn")
    parser.add_argument(
        "--flow",
        choices=FLOWS.keys(),
        required=True,
        help="Nom du flow à exécuter",
    )
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()

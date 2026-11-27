"""Point d'entrée du pipeline ML : exécute les étapes via la ligne de commande."""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline ML - prédiction du churn des clients"
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Préparer les données et afficher leurs dimensions",
    )
    parser.add_argument(
        "--train", action="store_true", help="Entraîner le modèle et le sauvegarder"
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Charger le modèle sauvegardé et l'évaluer",
    )
    parser.add_argument(
        "--model-path", default="classifier.joblib", help="Chemin du fichier modèle"
    )
    args = parser.parse_args()

    # Si aucune étape n'est demandée, on affiche l'aide
    if not (args.prepare or args.train or args.evaluate):
        parser.print_help()
        return

    # Les données sont préparées à chaque exécution (même découpage grâce à random_state)
    X_train, X_test, y_train, y_test = prepare_data()

    if args.prepare:
        print(f"Train : {X_train.shape} | Test : {X_test.shape}")

    if args.train:
        model = train_model(X_train, y_train)
        save_model(model, args.model_path)

    if args.evaluate:
        model = load_model(args.model_path)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()

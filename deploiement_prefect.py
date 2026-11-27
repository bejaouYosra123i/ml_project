"""Déploiements Prefect : planification du pipeline churn."""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import all_flow, code_flow, evaluate_flow, train_flow

if __name__ == "__main__":
    serve(
        # Pipeline complet : planifié tous les jours à 02:00 (heure de Tunis)
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone="Africa/Tunis"),
            tags=["full-pipeline", "mlops"],
        ),
        # Les suivants n'ont pas de planning : lancement manuel
        train_flow.to_deployment(name="ml-pipeline-train", tags=["training", "mlops"]),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["quality", "mlops"]),
    )

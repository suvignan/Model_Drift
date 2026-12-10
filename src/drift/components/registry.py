"""Day 13: every registered fraud model carries its drift profiles in its MLflow run (artifact folder drift_profiles).
The job asks for the profiles of the hash the service reports, so a promotion or rollback needs no profile copy."""
import logging
import os
import re

logger = logging.getLogger("drift.registry")


def registry_profiles(model_hash):
    """The folder with the profiles of the registered version tagged model_hash, or None (no registry / not found)."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return None
    if not re.fullmatch(r"[0-9a-f]{12}", model_hash):          # it came from the service: never trust it in a query
        return None
    import mlflow                                               # only the job image needs it

    versions = mlflow.MlflowClient().search_model_versions(f"tags.model_hash = '{model_hash}'")
    if not versions:
        logger.warning("no registered model version has model_hash %s", model_hash)
        return None
    logger.info("profiles of %s v%s (model_hash %s)", versions[0].name, versions[0].version, model_hash)
    return mlflow.artifacts.download_artifacts(run_id=versions[0].run_id, artifact_path="drift_profiles")

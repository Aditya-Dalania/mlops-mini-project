
# register model

import json
import os
import mlflow
from pathlib import Path
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

from src.logger import get_logger

logger = get_logger(os.path.basename(__file__))

# Load environment variables
load_dotenv()

# Configure DagsHub credentials
dagshub_token = os.getenv("DAGSHUB_PAT")

if not dagshub_token:
    raise EnvironmentError("DAGSHUB_PAT environment variable is not set")

os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_token
os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token

# Configure MLflow tracking URI
dagshub_url = "https://dagshub.com"
repo_owner = "Aditya-Dalania"
repo_name = "mlops-mini-project"

mlflow.set_tracking_uri(
    f"{dagshub_url}/{repo_owner}/{repo_name}.mlflow"
)


def load_model_info(file_path: str) -> dict:
    """Load model information from a JSON file."""

    try:
        with Path(file_path).open("r", encoding="utf-8") as file:
            model_info = json.load(file)

        if "run_id" not in model_info:
            raise ValueError("run_id is missing from model info")

        if "model_uri" not in model_info:
            raise ValueError("model_uri is missing from model info")

        logger.debug("Model info loaded from %s", file_path)

        return model_info

    except Exception:
        logger.exception("Failed to load model information")
        raise


def register_model(model_name: str, model_info: dict) -> None:
    """Register a model in the MLflow Model Registry."""

    try:
        model_uri = model_info["model_uri"]

        client = MlflowClient()

        # Register the model
        model_version = mlflow.register_model(
            model_uri=model_uri,
            name=model_name
        )

        # Assign staging alias
        client.set_registered_model_alias(
            name=model_name,
            alias="staging",
            version=model_version.version
        )

        logger.info(
            "Model %s version %s registered with staging alias",
            model_name,
            model_version.version
        )

    except Exception:
        logger.exception("Error during model registration")
        raise


def main():

    model_info_path = "reports/experiment_info.json"

    model_info = load_model_info(model_info_path)

    model_name = "my_model"

    register_model(model_name, model_info)


if __name__ == "__main__":
    main()

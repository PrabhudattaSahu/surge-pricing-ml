import os
from pathlib import Path

import mlflow.pyfunc


def load_surge_model():
    model_path = os.getenv("MLFLOW_MODEL_PATH")
    if model_path:
        model = mlflow.pyfunc.load_model(str(Path(model_path).resolve(strict=True)))
        if not model.metadata.run_id:
            raise ValueError("The model bundle must identify its source run.")
        return model, model.metadata.run_id

    run_id = os.getenv("MLFLOW_RUN_ID")
    if not run_id:
        raise RuntimeError("Set MLFLOW_MODEL_PATH to a bundle or MLFLOW_RUN_ID to a tracked run.")
    return mlflow.pyfunc.load_model(f"runs:/{run_id}/xgboost_surge_model"), run_id

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import mlflow
import mlflow.xgboost
from mlflow.models.signature import infer_signature
import logging
import sys

# Configure production-level logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def generate_synthetic_ride_data(num_samples: int = 25000) -> pd.DataFrame:
    """Generates synthetic tabular data for ride requests."""
    logger.info(f"Generating {num_samples} synthetic ride data samples...")
    np.random.seed(42)

    distance_km = np.random.uniform(1.0, 50.0, num_samples)
    traffic_index = np.random.randint(1, 11, num_samples)
    driver_availability = np.random.randint(1, 101, num_samples)
    rain_intensity = np.random.randint(0, 6, num_samples)

    base_surge = 1.0
    traffic_effect = (traffic_index * 0.15)
    weather_effect = (rain_intensity * 0.1)
    supply_effect = (driver_availability * 0.015)
    noise = np.random.normal(0, 0.1, num_samples)
    
    surge_multiplier = base_surge + traffic_effect + weather_effect - supply_effect + noise
    surge_multiplier = np.clip(surge_multiplier, 1.0, 4.0)

    return pd.DataFrame({
        "distance_km": distance_km,
        "traffic_index": traffic_index,
        "driver_availability": driver_availability,
        "rain_intensity": rain_intensity,
        "surge_multiplier": surge_multiplier
    })

def train_and_track_model(df: pd.DataFrame, experiment_name: str = "RealTime_Surge_Pricing"):
    """
    Trains the XGBoost model and tracks all parameters, metrics, 
    and artifacts using MLflow.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    # 1. Setup MLflow Experiment
    mlflow.set_experiment(experiment_name)
    
    X = df.drop(columns=["surge_multiplier"])
    y = df["surge_multiplier"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Define hyperparameters centrally so they can be logged
    hyperparameters = {
        "n_estimators": 150,
        "max_depth": 5,
        "learning_rate": 0.05,
        "objective": "reg:squarederror",
        "n_jobs": -1
    }

    logger.info(f"Starting MLflow run under experiment: {experiment_name}")
    
    # 2. Start MLflow Run Context
    with mlflow.start_run() as run:
        logger.info(f"MLflow Run ID: {run.info.run_id}")
        
        # Log hyperparameters
        mlflow.log_params(hyperparameters)

        model = xgb.XGBRegressor(**hyperparameters)
        
        try:
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        except Exception as e:
            logger.error(f"Model training failed: {str(e)}")
            raise

        # Evaluate
        predictions = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        
        logger.info(f"Performance - RMSE: {rmse:.4f}, MAE: {mae:.4f}")

        # Log Metrics
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)

        # 3. Create Model Signature (Staff-level engineering practice)
        # This acts as a strict schema validation for the model inputs and outputs
        signature = infer_signature(X_test, predictions)
        
        # Log the model as an artifact
        mlflow.xgboost.log_model(
            xgb_model=model,
            artifact_path="xgboost_surge_model",
            signature=signature,
            input_example=X_test.iloc[[0]] # Saves a sample row so downstream engineers know the expected format
        )
        
        logger.info("Model and metrics successfully logged to MLflow.")
        return run.info.run_id

if __name__ == "__main__":
    try:
        ride_df = generate_synthetic_ride_data()
        run_id = train_and_track_model(ride_df)
        logger.info(f"Phase 2 complete. Ready for API integration using Run ID: {run_id}")
    except Exception as e:
        logger.critical(f"Phase 2 execution failed: {str(e)}")
        sys.exit(1)
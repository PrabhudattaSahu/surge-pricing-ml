import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import logging
import sys

# Configure production-level logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def generate_synthetic_ride_data(num_samples: int = 10000) -> pd.DataFrame:
    """
    Generates synthetic tabular data for ride requests.
    
    Features:
        - distance_km: Float, distance of the ride.
        - traffic_index: Int (1-10), current traffic congestion.
        - driver_availability: Int (1-100), number of drivers in the hex/radius.
        - rain_intensity: Int (0-5), weather severity.
        
    Target:
        - surge_multiplier: Float (e.g., 1.0 to 3.5), the pricing multiplier.
    """
    logger.info(f"Generating {num_samples} synthetic ride data samples...")
    np.random.seed(42)  # For reproducibility

    distance_km = np.random.uniform(1.0, 50.0, num_samples)
    traffic_index = np.random.randint(1, 11, num_samples)
    driver_availability = np.random.randint(1, 101, num_samples)
    rain_intensity = np.random.randint(0, 6, num_samples)

    # Mathematical formulation of the target variable with Gaussian noise
    # Base surge is 1.0. High traffic and rain increase it. High driver availability decreases it.
    base_surge = 1.0
    traffic_effect = (traffic_index * 0.15)
    weather_effect = (rain_intensity * 0.1)
    supply_effect = (driver_availability * 0.015)
    
    noise = np.random.normal(0, 0.1, num_samples)
    
    surge_multiplier = base_surge + traffic_effect + weather_effect - supply_effect + noise
    # Clip surge multiplier to realistic business bounds (1.0x to 4.0x)
    surge_multiplier = np.clip(surge_multiplier, 1.0, 4.0)

    df = pd.DataFrame({
        "distance_km": distance_km,
        "traffic_index": traffic_index,
        "driver_availability": driver_availability,
        "rain_intensity": rain_intensity,
        "surge_multiplier": surge_multiplier
    })
    
    logger.info("Data generation complete.")
    return df

def train_xgboost_model(df: pd.DataFrame) -> xgb.XGBRegressor:
    """
    Trains an XGBoost Regressor to predict the surge_multiplier.
    Includes strict error handling for data integrity.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty. Cannot train model.")
        
    logger.info("Preparing data for training...")
    X = df.drop(columns=["surge_multiplier"])
    y = df["surge_multiplier"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize model with hyperparameters optimized for low latency & robustness
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=4,         # Shallow trees for fast inference
        learning_rate=0.1,
        objective="reg:squarederror",
        n_jobs=-1            # Use all available CPU cores
    )

    logger.info("Training XGBoost model...")
    try:
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=10
        )
    except Exception as e:
        logger.error(f"Failed during model training: {str(e)}")
        raise

    logger.info("Evaluating model...")
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    
    logger.info(f"Model Performance -> RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    
    return model

if __name__ == "__main__":
    try:
        # 1. Generate Data
        ride_df = generate_synthetic_ride_data(num_samples=25000)
        
        # 2. Train Model
        trained_model = train_xgboost_model(ride_df)
        
        # 3. Save model artifact locally (to be replaced by MLflow in Phase 2)
        model_path = "base_surge_model.json"
        trained_model.save_model(model_path)
        logger.info(f"Phase 1 complete. Model successfully saved to {model_path}.")
        
    except Exception as e:
        logger.critical(f"Phase 1 execution failed: {str(e)}")
        sys.exit(1)
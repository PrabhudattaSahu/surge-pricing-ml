import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from surge_model import load_surge_model
import pandas as pd
import uvicorn
import numpy as np

# Configure production-level logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# --- 1. Pydantic Schemas for Strict Data Validation ---
class RideRequest(BaseModel):
    distance_km: float = Field(..., gt=0, le=200, description="Ride distance in kilometers")
    traffic_index: int = Field(..., ge=1, le=10, description="Traffic congestion level (1-10)")
    driver_availability: int = Field(..., ge=0, le=100, description="Number of available drivers (0-100)")
    rain_intensity: int = Field(..., ge=0, le=5, description="Rain intensity level (0-5)")

class SurgeResponse(BaseModel):
    surge_multiplier: float = Field(..., description="Calculated surge multiplier (e.g., 1.5)")
    model_version: str = Field(..., description="MLflow Run ID used for prediction")

# --- 2. Global State & ML Model Loader ---
# We store the loaded model in a dictionary to maintain global state cleanly
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager: Handles startup and shutdown events.
    We load the ML model into memory once here to avoid latency on individual requests.
    """
    try:
        ml_models["surge_model"], ml_models["run_id"] = load_surge_model()
        logger.info("Model successfully loaded into RAM.")
    except Exception as e:
        logger.error(f"Failed to load model from MLflow: {str(e)}")
        raise

    # Yield control back to FastAPI so the server can start accepting requests
    yield 
    
    # Graceful Shutdown
    ml_models.clear()
    logger.info("API shutting down. Model memory cleared.")

# --- 3. FastAPI Application Initialization ---
app = FastAPI(
    title="Real-Time Surge Pricing API",
    description="Low-latency inference API for ride pricing.",
    version="1.0.0",
    lifespan=lifespan
)

# --- 4. The Inference Endpoint ---
@app.post("/predict", response_model=SurgeResponse)
async def predict_surge(request: RideRequest):
    """
    Predicts the surge multiplier based on validated real-time ride features.
    """
    try:
        # Pydantic validates the request. If it reaches this line, the data is 100% safe.
        # Convert the Pydantic object into a single-row Pandas DataFrame for XGBoost.
        input_data = pd.DataFrame([request.model_dump()])

        input_data['traffic_index'] = input_data['traffic_index'].astype(np.int32)
        input_data['driver_availability'] = input_data['driver_availability'].astype(np.int32)
        input_data['rain_intensity'] = input_data['rain_intensity'].astype(np.int32)
        
        # Retrieve the in-memory model and predict
        model = ml_models["surge_model"]
        prediction = model.predict(input_data)
        
        # Extract the float prediction from the resulting numpy array
        surge_value = float(prediction[0])
        
        return SurgeResponse(
            surge_multiplier=round(float(np.clip(surge_value, 1.0, 4.0)), 2),
            model_version=ml_models["run_id"]
        )
        
    except Exception as e:
        logger.error(f"Inference error during /predict: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction")

if __name__ == "__main__":
    # Start the ASGI server
    uvicorn.run("phase3_api:app", host="0.0.0.0", port=8000)

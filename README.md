# surge-pricing-ml
A production-grade, distributed real-time surge pricing pipeline built with XGBoost, FastAPI, and MLflow.
This project trains an XGBoost model on synthetic ride data. It predicts a price multiplier from distance, traffic, driver availability, and rain intensity. The same model can serve HTTP requests or process ride events from Kafka.

## Train and serve locally

From the project directory, install the dependencies in a Python 3.10 virtual environment and run the training script:

```sh
python -m pip install -r requirements.txt
python phase2.py
```

`phase2.py` logs the model and its evaluation metrics to MLflow and prints the run ID. Set `MLFLOW_RUN_ID` to that ID in your shell, then start the API from the same directory with `python -m uvicorn phase3_api:app --port 8000`. You can also set `MLFLOW_MODEL_PATH` to a compatible MLflow model directory containing an `MLmodel` file and a source run ID.

Open `http://127.0.0.1:8000/docs` to try `POST /predict` with a sample ride:

```json
{"distance_km": 10.0, "traffic_index": 6, "driver_availability": 95, "rain_intensity": 0}
```

The response includes the surge multiplier and the model's run ID. For a standalone training run, `python P1.py` writes the baseline model to `base_surge_model.json`.

## Streaming

The streaming scripts expect Kafka on `localhost:9092` and Redis on `localhost:6379`. With the model configured, run `python phase5_consumer.py` and `python phase5_producer.py` in separate terminals. The producer seeds Redis and sends simulated rides to `ride_requests`. The consumer reads the regional features from Redis and publishes results to `price_predictions`.

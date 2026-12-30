import json
import logging
import sys
import pandas as pd
import redis
from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import KafkaError
from kafka.structs import OffsetAndMetadata, TopicPartition
from surge_model import load_surge_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def run_streaming_consumer():
    try:
        model, run_id = load_surge_model()
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        sys.exit(1)

    # 1. Connect to Infrastructure Dependencies
    try:
        logger.info("Connecting to Redis Feature Store...")
        r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
        
        logger.info("Connecting to Apache Kafka Broker...")
        consumer = KafkaConsumer(
            'ride_requests',
            bootstrap_servers=['localhost:9092'],
            auto_offset_reset='earliest',
            enable_auto_commit=False,
            group_id='surge_pricing_engine_group'
        )
        
        # Producer to write calculations back out to downstream analytics teams
        producer = KafkaProducer(
            bootstrap_servers=['localhost:9092'],
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
    except KafkaError as ke:
        logger.error(f"Kafka connection initializing error: {str(ke)}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Initialization connection error: {str(e)}")
        sys.exit(1)

    # 3. Stream Engine Processing Loop
    logger.info("Streaming pipeline engine is ONLINE. Awaiting events from Kafka topic 'ride_requests'...")
    for message in consumer:
        next_offset = {TopicPartition(message.topic, message.partition):
                       OffsetAndMetadata(message.offset + 1, '', -1)}
        try:
            raw_event = json.loads(message.value)
            ride_id = raw_event["ride_id"]
            geo_hex = raw_event["geo_hex"]
            distance_km = float(raw_event["distance_km"])
            if not isinstance(ride_id, str) or not ride_id.strip():
                raise ValueError("Missing or invalid ride ID")
            if not isinstance(geo_hex, str) or not geo_hex.strip():
                raise ValueError("Missing or invalid location")
            if not 0 < distance_km <= 200:
                raise ValueError("Invalid distance")
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            logger.warning("Skipping invalid ride at %s:%s:%s: %s",
                           message.topic, message.partition, message.offset, exc)
            consumer.commit(next_offset)
            continue

        try:
            logger.info(f"Processing Event: {ride_id} | Location Hex: {geo_hex}")

            # 4. Feature Enrichment Step via Redis
            # Read real-time environmental metrics that change minute-by-minute
            traffic_index = r.get(f"hex:{geo_hex}:traffic_index")
            driver_availability = r.get(f"hex:{geo_hex}:driver_availability")
            rain_intensity = r.get(f"hex:{geo_hex}:rain_intensity")

            # Fallback handling to defaults if Redis key expired or hasn't updated yet
            traffic_index = int(traffic_index) if traffic_index else 5
            driver_availability = int(driver_availability) if driver_availability else 50
            rain_intensity = int(rain_intensity) if rain_intensity else 0

            # 5. Model Inference
            features_df = pd.DataFrame([{
                "distance_km": float(distance_km),
                "traffic_index": int(traffic_index),
                "driver_availability": int(driver_availability),
                "rain_intensity": int(rain_intensity)
            }]).astype({"traffic_index": "int32", "driver_availability": "int32", "rain_intensity": "int32"})

            prediction = model.predict(features_df)
            surge_multiplier = round(min(max(float(prediction[0]), 1.0), 4.0), 2)

            # 6. Publish output back to a downstream topic for order routing services
            output_payload = {
                "ride_id": ride_id,
                "surge_multiplier": surge_multiplier,
                "model_version": run_id
            }
            producer.send('price_predictions', value=output_payload).get(timeout=30)
            consumer.commit(next_offset)
            logger.info(f"Successfully Computed Surge Pricing for Ride {ride_id}: {surge_multiplier}x")

        except Exception as msg_err:
            logger.error(f"Error executing streaming computation message loop: {str(msg_err)}")
            raise

if __name__ == "__main__":
    run_streaming_consumer()

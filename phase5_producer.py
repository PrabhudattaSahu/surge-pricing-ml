import time
import json
import random
import logging
import sys
from uuid import uuid4
import redis
from kafka import KafkaProducer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def seed_redis_features(redis_client: redis.Redis):
    """Hydrates our Redis cache with mock features for different neighborhoods."""
    logger.info("Hydrating feature store with mock regional environmental telemetry data...")
    hex_ids = ["HEX_DOWNTOWN", "HEX_AIRPORT", "HEX_SUBURBS"]
    
    for idx in hex_ids:
        redis_client.set(f"hex:{idx}:traffic_index", random.randint(1, 10))
        redis_client.set(f"hex:{idx}:driver_availability", random.randint(5, 95))
        redis_client.set(f"hex:{idx}:rain_intensity", random.randint(0, 5))
    logger.info("Redis feature engine store successfully seeded.")

def start_simulation():
    try:
        r = redis.Redis(host='localhost', port=6379, db=0)
        producer = KafkaProducer(
            bootstrap_servers=['localhost:9092'],
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
    except Exception as e:
        logger.error(f"Producer helper script failed connection initialization: {str(e)}")
        sys.exit(1)

    seed_redis_features(r)
    
    logger.info("Starting real-time streaming ride simulation loop. Press Ctrl+C to terminate.")
    hex_options = ["HEX_DOWNTOWN", "HEX_AIRPORT", "HEX_SUBURBS"]
    ride_counter = 1000
    ride_payload = None

    while True:
        try:
            # Periodically jitter environment factors in Redis to simulate live shifting conditions
            if ride_payload is None:
                if ride_counter % 5 == 0:
                    seed_redis_features(r)

                ride_payload = {
                    "ride_id": f"RIDE_{uuid4().hex}",
                    "distance_km": round(random.uniform(2.0, 35.0), 2),
                    "geo_hex": random.choice(hex_options)
                }

            logger.info(f"Producing Event to Kafka -> {ride_payload['ride_id']}")
            producer.send('ride_requests', value=ride_payload).get(timeout=30)
            ride_payload = None
            
            ride_counter += 1
            time.sleep(2.0) # Produce a new request every 2 seconds

        except KeyboardInterrupt:
            logger.info("Simulation halted cleanly.")
            break
        except Exception as e:
            logger.error(f"Error publishing to ingest bus: {str(e)}")
            time.sleep(5.0)

if __name__ == "__main__":
    start_simulation()

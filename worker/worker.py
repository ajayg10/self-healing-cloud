import time, random, requests, logging

logging.basicConfig(level=logging.INFO)

while True:
    try:
        response = requests.get("http://app:5000/")
        logging.info(f"Worker pinged app: {res.status_code}")
    except Exception as e:
        logging.error(f"Worker error: {e}")
    time.sleep(random.uniform(2, 5))
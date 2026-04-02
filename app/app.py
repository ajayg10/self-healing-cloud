from flask import Flask
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import time, random

app = Flask(__name__)

# Create a Counter metric to track the number of requests
REQUEST_COUNT = Counter('app_request_count', 'Total requests count', ['endpoint'])

# Create a Histogram metric to track the duration of requests
REQUEST_LATENCY = Histogram('app_request_latency_seconds', 'Request latency', ['endpoint'])

@app.route('/')
def home():
    with REQUEST_LATENCY.labels('/').time():
        REQUEST_COUNT.labels('/').inc()
        time.sleep(random.uniform(0.1, 0.05))
    return jsonify({'status': 'healthy', "message":"App is running"})

@app.route('/metrics')
def metrics():
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
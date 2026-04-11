from flask import Flask, jsonify, request
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
import time
import random
import threading
import psutil


CPU_USAGE = Gauge('app_cpu_usage_percent', 'CPU usage percent')
MEMORY_USAGE = Gauge('app_memory_usage_percent', 'Memory usage percent')
MEMORY_BYTES = Gauge('app_memory_usage_bytes', 'Memory usage in bytes')


REQUEST_COUNT = Counter('app_request_count', 'Total requests count', ['endpoint'])
ERROR_COUNT = Counter('app_error_count', 'Total error count', ['endpoint', 'error_type'])


REQUEST_LATENCY = Histogram(
    'app_request_latency_seconds',
    'Request latency in seconds',
    ['endpoint'],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)


def update_system_metrics():

    CPU_USAGE.set(psutil.cpu_percent(interval=0.1))
    mem = psutil.virtual_memory()
    MEMORY_USAGE.set(mem.percent)
    MEMORY_BYTES.set(mem.used)


app = Flask(__name__)

@app.route('/')
def home():

    start = time.time()
    REQUEST_COUNT.labels('/').inc()
    time.sleep(random.uniform(0.01, 0.05))
    REQUEST_LATENCY.labels('/').observe(time.time() - start)
    return jsonify({'status': 'healthy', 'message': 'App is running'})


@app.route('/health')
def health():
    REQUEST_COUNT.labels('/health').inc()
    return jsonify({'status': 'ok'})


@app.route('/slow')
def slow():
    start = time.time()
    REQUEST_COUNT.labels('/slow').inc()
    time.sleep(random.uniform(0.1, 0.3))
    REQUEST_LATENCY.labels('/slow').observe(time.time() - start)
    return jsonify({'status': 'done', 'type': 'slow_request'})


@app.route('/error')        # to simulate errors
def error():
    REQUEST_COUNT.labels('/error').inc()
    ERROR_COUNT.labels('/error', '500').inc()
    return jsonify({'status': 'error', 'message': 'Simulated server error'}), 500


@app.route('/stress')  # to simulate cpu stress
def stress():
    duration = min(int(request.args.get('duration', 5)), 30)
    REQUEST_COUNT.labels('/stress').inc()

    def burn_cpu(seconds):  #to keep one of the cores at 100% for the given duration
        end_time = time.time() + seconds
        while time.time() < end_time:
            _ = sum(i * i for i in range(10000))

    # Run in a background thread so the HTTP response returns immediately
    thread = threading.Thread(target=burn_cpu, args=(duration,))
    thread.daemon = True
    thread.start()

    return jsonify({
        'status': 'stress_started',
        'duration_seconds': duration,
        'message': f'CPU stress running for {duration}s in background'
    })


@app.route('/metrics')          # prometheus scrape endpoint to get metrics of the app
def metrics():
    update_system_metrics()     # update system metrics before exposing them
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
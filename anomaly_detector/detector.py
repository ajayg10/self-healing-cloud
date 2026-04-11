"""
Anomaly Detector Service — Real-time ML inference + self-healing trigger.

Runs as a long-lived Docker service that:
1. Queries Prometheus every 15 seconds for current metrics
2. Normalizes features using the saved StandardScaler
3. Passes through the trained autoencoder
4. Computes reconstruction error
5. Compares against the saved threshold
6. If anomaly → triggers self-healing via Docker SDK
7. Exposes its own /metrics endpoint for Prometheus to scrape

Architecture:
    Prometheus → [Query] → Normalize → Autoencoder → Error → Threshold → Heal?
"""

import json
import os
import sys
import time
import pickle
import logging
import threading

import numpy as np
import requests
import torch
from flask import Flask, jsonify
from prometheus_client import Counter, Gauge, generate_latest, CONTENT_TYPE_LATEST

# Add ML model to path for import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml_model"))
from model import Autoencoder
from healer import SelfHealer

# ── Configuration ──────────────────────────────────────────────────────────────

PROMETHEUS_URL = os.environ.get("PROMETHEUS_URL", "http://prometheus:9090")
CHECK_INTERVAL = int(os.environ.get("CHECK_INTERVAL", "15"))
MODEL_DIR = os.environ.get("MODEL_DIR", "/models/saved_model")
PORT = int(os.environ.get("DETECTOR_PORT", "5001"))

# FIX 2 — Warmup: skip detection for the first 60 s after service start
START_TIME = time.time()
WARMUP_SECONDS = int(os.environ.get("WARMUP_SECONDS", "60"))

# ── Prometheus Metrics (exposed by this service) ───────────────────────────────

ANOMALY_DETECTED = Counter(
    "anomaly_detected_total", "Total anomalies detected"
)
HEALING_ACTION = Counter(
    "healing_action_total", "Total healing actions taken", ["action", "success"]
)
RECONSTRUCTION_ERROR = Gauge(
    "anomaly_reconstruction_error", "Current reconstruction error"
)
ANOMALY_THRESHOLD = Gauge(
    "anomaly_threshold", "Current anomaly threshold"
)
DETECTOR_STATUS = Gauge(
    "anomaly_detector_status", "Detector service status (1=running, 0=stopped)"
)

# Feature queries — same PromQL as data_collector
FEATURE_QUERIES = {
    "cpu_usage_percent": "app_cpu_usage_percent",
    "memory_usage_percent": "app_memory_usage_percent",
    "request_rate": "rate(app_request_count_total[1m])",
    "request_latency_avg": (
        "rate(app_request_latency_seconds_sum[1m]) "
        "/ rate(app_request_latency_seconds_count[1m])"
    ),
    "error_rate": "rate(app_error_count_total[1m])",
}

FEATURE_ORDER = [
    "cpu_usage_percent",
    "memory_usage_percent",
    "request_rate",
    "request_latency_avg",
    "error_rate",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [DETECTOR] %(message)s",
)

# ── Model Loading ──────────────────────────────────────────────────────────────


def load_model_and_config():
    """Load the trained autoencoder, scaler, and threshold from disk."""
    logging.info(f"Loading model from {MODEL_DIR}...")

    # Load model
    model = Autoencoder(input_dim=len(FEATURE_ORDER))
    model_path = os.path.join(MODEL_DIR, "autoencoder.pth")
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    logging.info("✅ Model loaded")

    # Load scaler
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    logging.info("✅ Scaler loaded")

    # Load threshold
    threshold_path = os.path.join(MODEL_DIR, "threshold.json")
    with open(threshold_path, "r") as f:
        threshold_data = json.load(f)
    threshold = threshold_data["threshold"]
    logging.info(f"✅ Threshold loaded: {threshold:.6f}")

    return model, scaler, threshold, threshold_data


# ── Prometheus Querying ────────────────────────────────────────────────────────


def query_prometheus(query: str) -> float:
    """Query Prometheus for a single metric value."""
    try:
        response = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query",
            params={"query": query},
            timeout=5,
        )
        response.raise_for_status()
        data = response.json()
        results = data.get("data", {}).get("result", [])
        if not results:
            return 0.0
        value = float(results[0]["value"][1])
        # NaN check
        if value != value:
            return 0.0
        return value
    except Exception as e:
        logging.error(f"Prometheus query failed for '{query}': {e}")
        return 0.0


def collect_current_features() -> np.ndarray:
    """Collect current metric values in the correct feature order."""
    features = []
    for feature_name in FEATURE_ORDER:
        value = query_prometheus(FEATURE_QUERIES[feature_name])
        features.append(value)
    return np.array(features, dtype=np.float32)


# ── Detection Loop ─────────────────────────────────────────────────────────────


def run_detection_loop(model, scaler, threshold, healer):
    """
    Main detection loop — runs every CHECK_INTERVAL seconds.

    Flow:
        1. Fetch current metrics from Prometheus
        2. Normalize with saved scaler
        3. Pass through autoencoder
        4. Compute reconstruction error
        5. If error > threshold → trigger healing
    """
    DETECTOR_STATUS.set(1)
    ANOMALY_THRESHOLD.set(threshold)

    logging.info(f"Detection loop started (interval: {CHECK_INTERVAL}s)")
    logging.info(f"Threshold: {threshold:.6f}")

    consecutive_anomalies = 0
    ANOMALY_TRIGGER_COUNT = 3  # FIX 3 — require 3 consecutive anomalies to heal

    while True:
        try:
            # FIX 2 — Skip detection during warmup period
            if time.time() - START_TIME < WARMUP_SECONDS:
                remaining = int(WARMUP_SECONDS - (time.time() - START_TIME))
                logging.info(f"⏳ Warmup period — skipping detection ({remaining}s remaining)")
                time.sleep(CHECK_INTERVAL)
                continue

            # Step 1: Collect current metrics
            features = collect_current_features()
            metrics = dict(zip(FEATURE_ORDER, features.tolist()))
            logging.debug(f"Features: {metrics}")

            # FIX 1 — Skip detection if all metrics are zero (system not ready)
            if all(v == 0 for v in metrics.values()):
                logging.warning("⚠️  Skipping detection — all metrics are zero (system warming up)")
                time.sleep(CHECK_INTERVAL)
                continue

            # Step 2: Normalize
            features_scaled = scaler.transform(features.reshape(1, -1))
            features_tensor = torch.FloatTensor(features_scaled)

            # Step 3-4: Inference + error
            with torch.no_grad():
                error = model.get_reconstruction_error(features_tensor).item()

            RECONSTRUCTION_ERROR.set(error)

            # Step 5: Threshold check
            is_anomaly = error > threshold

            if is_anomaly:
                consecutive_anomalies += 1
                logging.warning(
                    f"⚠️  ANOMALY #{consecutive_anomalies}: "
                    f"error={error:.6f} > threshold={threshold:.6f}"
                )
                logging.warning(
                    f"   Metrics: {dict(zip(FEATURE_ORDER, features.tolist()))}"
                )

                if consecutive_anomalies >= ANOMALY_TRIGGER_COUNT:
                    ANOMALY_DETECTED.inc()
                    logging.warning(
                        f"🚨 CONFIRMED ANOMALY — Triggering self-healing!"
                    )

                    # Determine the reason
                    reasons = []
                    if features[0] > 80:
                        reasons.append(f"High CPU: {features[0]:.1f}%")
                    if features[1] > 85:
                        reasons.append(f"High Memory: {features[1]:.1f}%")
                    if features[3] > 0.5:
                        reasons.append(f"High Latency: {features[3]*1000:.0f}ms")
                    if features[4] > 0.5:
                        reasons.append(f"High Error Rate: {features[4]:.2f}/s")
                    if not reasons:
                        reasons.append(
                            f"Anomalous pattern (error={error:.4f})"
                        )

                    reason = "; ".join(reasons)

                    # Trigger healing
                    result = healer.restart_container(
                        reason=reason,
                        reconstruction_error=error,
                        threshold=threshold,
                    )

                    success_label = "true" if result["success"] else "false"
                    HEALING_ACTION.labels(
                        action="restart", success=success_label
                    ).inc()

                    consecutive_anomalies = 0  # Reset after action
            else:
                if consecutive_anomalies > 0:
                    logging.info(
                        f"✅ System normal — resetting anomaly counter "
                        f"(was {consecutive_anomalies})"
                    )
                consecutive_anomalies = 0
                logging.info(
                    f"✅ Normal: error={error:.6f} "
                    f"(threshold={threshold:.6f})"
                )

        except Exception as e:
            logging.error(f"Detection loop error: {e}", exc_info=True)

        time.sleep(CHECK_INTERVAL)


# ── Flask API (for Prometheus scraping + status) ───────────────────────────────

app = Flask(__name__)


@app.route("/metrics")
def metrics():
    """Prometheus scrape endpoint for anomaly detection metrics."""
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


@app.route("/health")
def health():
    """Health check for the detector service itself."""
    return jsonify({"status": "ok", "service": "anomaly_detector"})


@app.route("/status")
def status():
    """Detailed status of the anomaly detector."""
    return jsonify({
        "service": "anomaly_detector",
        "model_loaded": True,
        "threshold": float(ANOMALY_THRESHOLD._value.get()),
        "current_error": float(RECONSTRUCTION_ERROR._value.get()),
        "check_interval": CHECK_INTERVAL,
    })


# ── Entry Point ─────────────────────────────────────────────────────────────────


def main():
    # Load model
    try:
        model, scaler, threshold, threshold_data = load_model_and_config()
    except FileNotFoundError as e:
        logging.error(f"Model files not found: {e}")
        logging.error(
            "Run train_autoencoder.py first to generate the model, "
            "or use --synthetic flag"
        )
        sys.exit(1)

    # Initialize healer
    healer = SelfHealer()

    # Start detection loop in a background thread
    detection_thread = threading.Thread(
        target=run_detection_loop,
        args=(model, scaler, threshold, healer),
        daemon=True,
    )
    detection_thread.start()
    logging.info("Detection loop started in background thread")

    # Start Flask API server (for Prometheus /metrics scraping)
    logging.info(f"Starting metrics API on port {PORT}")
    app.run(host="0.0.0.0", port=PORT, debug=False)


if __name__ == "__main__":
    main()

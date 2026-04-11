"""
Background Worker — Health-aware monitoring service.

Continuously monitors the Flask application's health and response times.
Logs consecutive failures and tracks response time trends.
Designed to run as a sidecar container alongside the main application.
"""

import time
import random
import logging
from datetime import datetime

import requests

# ── Configuration ──────────────────────────────────────────────────────────────

APP_URL = "http://app:5000"
HEALTH_ENDPOINT = f"{APP_URL}/health"
HOME_ENDPOINT = f"{APP_URL}/"
CHECK_INTERVAL_MIN = 2  # seconds
CHECK_INTERVAL_MAX = 5  # seconds

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [WORKER] %(message)s"
)

# ── Health Monitor ─────────────────────────────────────────────────────────────

consecutive_failures = 0
total_checks = 0
total_failures = 0


def check_health():
    """
    Check application health via the /health endpoint.
    Tracks consecutive failures and response times.
    """
    global consecutive_failures, total_checks, total_failures
    total_checks += 1

    try:
        start = time.time()
        response = requests.get(HEALTH_ENDPOINT, timeout=5)
        latency = time.time() - start

        if response.status_code == 200:
            if consecutive_failures > 0:
                logging.info(
                    f"✅ App recovered after {consecutive_failures} failures"
                )
            consecutive_failures = 0
            logging.info(
                f"Health OK — status={response.status_code}, "
                f"latency={latency*1000:.0f}ms, "
                f"checks={total_checks}, failures={total_failures}"
            )
        else:
            consecutive_failures += 1
            total_failures += 1
            logging.warning(
                f"⚠️  Unhealthy response — status={response.status_code}, "
                f"consecutive_failures={consecutive_failures}"
            )

    except requests.exceptions.ConnectionError:
        consecutive_failures += 1
        total_failures += 1
        logging.error(
            f"❌ Connection failed — consecutive_failures={consecutive_failures}"
        )
    except requests.exceptions.Timeout:
        consecutive_failures += 1
        total_failures += 1
        logging.error(
            f"❌ Timeout — consecutive_failures={consecutive_failures}"
        )
    except Exception as e:
        consecutive_failures += 1
        total_failures += 1
        logging.error(
            f"❌ Unexpected error: {e} — "
            f"consecutive_failures={consecutive_failures}"
        )

    # Log critical state
    if consecutive_failures >= 5:
        logging.critical(
            f"🚨 App appears DOWN — {consecutive_failures} consecutive failures! "
            f"Total uptime: {(1 - total_failures/total_checks)*100:.1f}%"
        )


# ── Main Loop ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.info("Worker service started — monitoring application health")
    logging.info(f"Target: {HEALTH_ENDPOINT}")
    logging.info(f"Check interval: {CHECK_INTERVAL_MIN}-{CHECK_INTERVAL_MAX}s")

    while True:
        check_health()
        time.sleep(random.uniform(CHECK_INTERVAL_MIN, CHECK_INTERVAL_MAX))
import requests, time, os, logging
import pandas as pd
from datetime import datetime

# Configuration
PROMETHEUS_URL = os.environ.get("PROMETHEUS_URL", "http://localhost:9090")
SCRAPE_INTERVAL = int(os.environ.get("SCRAPE_INTERVAL", "15"))
OUTPUT_FILE = os.environ.get("OUTPUT_FILE", "data/healthy_baseline.csv")

# Prometheus queries
METRICS = {
    "cpu_usage_percent": "app_cpu_usage_percent",
    "memory_usage_percent": "app_memory_usage_percent",
    "memory_usage_bytes": "app_memory_usage_bytes",
    "request_count_total": "app_request_count_total",
    "request_rate": "rate(app_request_count_total[1m])",
    "request_latency_avg": (
        "rate(app_request_latency_seconds_sum[1m]) "
        "/ rate(app_request_latency_seconds_count[1m])"
    ),
    "error_rate": "rate(app_error_count_total[1m])",
}

# Metrics that may legitimately be 0 / have no series when there is no traffic.
# None returned by Prometheus for these will be defaulted to 0.0 instead of
# causing the snapshot to be skipped.
RATE_METRICS = {"request_rate", "request_latency_avg", "error_rate", "request_count_total"}

# The two core gauge metrics — if these are None, Prometheus / the app is not up yet.
REQUIRED_METRICS = {"cpu_usage_percent", "memory_usage_percent"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ── Prometheus Query ────────────────────────────────────────────────────────────

def query_prometheus(query: str):
    try:
        response = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query",
            params={"query": query},
            timeout=5
        )
        response.raise_for_status()
        data = response.json()

        results = data.get("data", {}).get("result", [])
        if not results:
            return None

        value = float(results[0]["value"][1])

        # NaN check
        if value != value:
            return None

        return value

    except Exception as e:
        logging.error(f"Failed to query Prometheus for '{query}': {e}")
        return None


# ── Snapshot Collection ─────────────────────────────────────────────────────────

def collect_snapshot() -> dict:
    snapshot = {
        "timestamp": datetime.utcnow().isoformat(),
        "unix_timestamp": time.time()
    }

    for column_name, promql_query in METRICS.items():
        value = query_prometheus(promql_query)

        # Rate-based / counter metrics with no traffic return empty series → None.
        # Default them to 0.0 — this is the correct value (no requests = 0 rate).
        if value is None and column_name in RATE_METRICS:
            value = 0.0

        snapshot[column_name] = value

    return snapshot


# ── Validation ─────────────────────────────────────────────────────────────────

def is_valid_snapshot(snapshot: dict) -> bool:
    """
    Reject a snapshot only if the core gauge metrics (cpu, memory) are missing.
    Those being None means Prometheus / the app is not reachable yet.
    Rate-based metrics are already defaulted to 0.0 in collect_snapshot.
    """
    for key in REQUIRED_METRICS:
        value = snapshot.get(key)
        if value is None:
            logging.warning(f"  ↳ Missing required metric: '{key}' — is the app and Prometheus up?")
            return False
        if isinstance(value, float) and value != value:  # NaN
            logging.warning(f"  ↳ NaN value for required metric: '{key}'")
            return False

    return True


# ── CSV Writing (SAFE) ─────────────────────────────────────────────────────────

def append_to_csv(snapshot: dict):
    """
    Final safety before writing to CSV.
    """
    # Final guard
    if any(v is None for v in snapshot.values()):
        return

    os.makedirs(os.path.dirname(OUTPUT_FILE) or "data", exist_ok=True)

    file_exists = os.path.exists(OUTPUT_FILE)

    df = pd.DataFrame([snapshot])
    df.to_csv(
        OUTPUT_FILE,
        mode="a",
        header=not file_exists,
        index=False
    )


# ── Main Loop ──────────────────────────────────────────────────────────────────

def run_collector():
    logging.info(f"Data collector started. Writing to: {OUTPUT_FILE}")
    logging.info(f"Prometheus URL: {PROMETHEUS_URL}")
    logging.info(f"Scraping every {SCRAPE_INTERVAL} seconds...")

    row_count = 0
    skip_count = 0

    while True:
        try:
            snapshot = collect_snapshot()

            if is_valid_snapshot(snapshot):
                append_to_csv(snapshot)
                row_count += 1
                logging.info(
                    f"✅ Row {row_count} saved | "
                    f"cpu={snapshot.get('cpu_usage_percent', '?'):.1f}% "
                    f"mem={snapshot.get('memory_usage_percent', '?'):.1f}% "
                    f"req_rate={snapshot.get('request_rate', 0.0):.3f}/s "
                    f"latency={snapshot.get('request_latency_avg', 0.0)*1000:.1f}ms "
                    f"err_rate={snapshot.get('error_rate', 0.0):.4f}/s"
                )
            else:
                skip_count += 1
                logging.warning(
                    f"Skipped invalid snapshot (total skipped: {skip_count}) — "
                    f"app or Prometheus may not be ready yet"
                )

            if row_count > 0 and row_count % 100 == 0:
                logging.info(
                    f"Collected {row_count} rows "
                    f"(skipped {skip_count}). Latest: {snapshot}"
                )

        except Exception as e:
            logging.error(f"Unexpected error in collection loop: {e}")

        time.sleep(SCRAPE_INTERVAL)


if __name__ == "__main__":
    run_collector()
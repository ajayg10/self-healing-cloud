"""
Evaluation Script — Computes MTTR, reliability, and system performance metrics.

Reads the healing event log and system data to generate a comprehensive
evaluation report comparing automated self-healing vs manual intervention.

Usage:
    python evaluate.py                                    # Default paths
    python evaluate.py --healing-log path/to/log.csv     # Custom log path
"""

import argparse
import csv
import json
import os
import logging
from datetime import datetime
from collections import defaultdict

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Simulated manual response times (based on industry data)
MANUAL_DETECTION_TIME_MIN = 300   # 5 minutes minimum to notice
MANUAL_DETECTION_TIME_MAX = 900   # 15 minutes maximum
MANUAL_RESPONSE_TIME_MIN = 120    # 2 minutes to SSH and restart
MANUAL_RESPONSE_TIME_MAX = 600    # 10 minutes if debugging needed


def load_healing_events(log_path: str) -> pd.DataFrame:
    """Load healing event log from CSV."""
    if not os.path.exists(log_path):
        logging.warning(f"Healing log not found: {log_path}")
        return pd.DataFrame()

    df = pd.read_csv(log_path)
    logging.info(f"Loaded {len(df)} healing events from {log_path}")
    return df


def compute_mttr(events: pd.DataFrame) -> dict:
    """
    Compute Mean Time To Recovery (MTTR).

    MTTR = average recovery time for successful healing actions.
    This is the time from anomaly detection to verified recovery.
    """
    if events.empty:
        return {"mttr_seconds": 0, "mttr_formatted": "N/A", "sample_count": 0}

    successful = events[events["success"] == True]
    if successful.empty:
        return {"mttr_seconds": 0, "mttr_formatted": "N/A", "sample_count": 0}

    recovery_times = successful["recovery_time_seconds"].astype(float)
    mttr = recovery_times.mean()

    return {
        "mttr_seconds": round(mttr, 2),
        "mttr_formatted": f"{mttr:.1f}s",
        "min_recovery": round(recovery_times.min(), 2),
        "max_recovery": round(recovery_times.max(), 2),
        "median_recovery": round(recovery_times.median(), 2),
        "sample_count": len(successful),
    }


def compute_reliability(events: pd.DataFrame) -> dict:
    """
    Compute system reliability metrics.

    - Success rate: % of healing actions that succeeded
    - Availability: estimated uptime percentage
    """
    if events.empty:
        return {
            "success_rate": 100.0,
            "total_events": 0,
            "successful_heals": 0,
            "failed_heals": 0,
        }

    total = len(events)
    successful = len(events[events["success"] == True])
    failed = total - successful

    return {
        "success_rate": round((successful / total) * 100, 2) if total > 0 else 100.0,
        "total_events": total,
        "successful_heals": successful,
        "failed_heals": failed,
    }


def manual_vs_automated(events: pd.DataFrame) -> dict:
    """
    Compare automated MTTR vs simulated manual intervention time.

    Manual intervention includes:
    - Detection time (monitoring alert, someone notices)
    - Diagnosis time (SSH in, check logs, identify issue)
    - Action time (restart, deploy fix)
    - Verification time (check if fixed)
    """
    if events.empty:
        return {"comparison": "No events to compare"}

    successful = events[events["success"] == True]
    if successful.empty:
        return {"comparison": "No successful events to compare"}

    automated_mttr = successful["recovery_time_seconds"].astype(float).mean()

    # Simulate manual response times
    np.random.seed(42)
    n = len(successful)
    manual_detection = np.random.uniform(
        MANUAL_DETECTION_TIME_MIN, MANUAL_DETECTION_TIME_MAX, n
    )
    manual_response = np.random.uniform(
        MANUAL_RESPONSE_TIME_MIN, MANUAL_RESPONSE_TIME_MAX, n
    )
    manual_total = manual_detection + manual_response
    manual_mttr = manual_total.mean()

    improvement = ((manual_mttr - automated_mttr) / manual_mttr) * 100

    return {
        "automated_mttr_seconds": round(automated_mttr, 2),
        "automated_mttr_formatted": f"{automated_mttr:.1f}s",
        "manual_mttr_seconds": round(manual_mttr, 2),
        "manual_mttr_formatted": f"{manual_mttr/60:.1f} min",
        "improvement_percent": round(improvement, 1),
        "speedup_factor": round(manual_mttr / automated_mttr, 1) if automated_mttr > 0 else float('inf'),
        "time_saved_per_incident": f"{(manual_mttr - automated_mttr)/60:.1f} min",
    }


def generate_report(events: pd.DataFrame, output_dir: str):
    """Generate a comprehensive evaluation report."""
    os.makedirs(output_dir, exist_ok=True)

    mttr = compute_mttr(events)
    reliability = compute_reliability(events)
    comparison = manual_vs_automated(events)

    report = {
        "generated_at": datetime.utcnow().isoformat(),
        "mttr": mttr,
        "reliability": reliability,
        "manual_vs_automated": comparison,
    }

    # Save JSON report
    json_path = os.path.join(output_dir, "evaluation_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    logging.info(f"JSON report saved to {json_path}")

    # Generate markdown report
    md_report = f"""# Self-Healing Cloud — Evaluation Report

Generated: {report['generated_at']}

---

## Mean Time To Recovery (MTTR)

| Metric | Value |
|--------|-------|
| **MTTR (Automated)** | **{mttr['mttr_formatted']}** |
| Min Recovery Time | {mttr.get('min_recovery', 'N/A')}s |
| Max Recovery Time | {mttr.get('max_recovery', 'N/A')}s |
| Median Recovery Time | {mttr.get('median_recovery', 'N/A')}s |
| Sample Count | {mttr['sample_count']} events |

## System Reliability

| Metric | Value |
|--------|-------|
| **Healing Success Rate** | **{reliability['success_rate']}%** |
| Total Healing Events | {reliability['total_events']} |
| Successful Heals | {reliability['successful_heals']} |
| Failed Heals | {reliability['failed_heals']} |

## Manual vs Automated Comparison

| Metric | Automated | Manual (Estimated) |
|--------|-----------|-------------------|
| **MTTR** | **{comparison.get('automated_mttr_formatted', 'N/A')}** | {comparison.get('manual_mttr_formatted', 'N/A')} |
| **Improvement** | **{comparison.get('improvement_percent', 'N/A')}%** faster | — |
| **Speedup** | **{comparison.get('speedup_factor', 'N/A')}x** faster | — |
| Time Saved Per Incident | {comparison.get('time_saved_per_incident', 'N/A')} | — |

## Key Findings

1. **Automated MTTR**: The self-healing system recovers from anomalies in an average of **{mttr['mttr_formatted']}**
2. **vs Manual**: Automated healing is estimated to be **{comparison.get('speedup_factor', 'N/A')}x faster** than manual intervention
3. **Reliability**: **{reliability['success_rate']}%** of healing actions succeeded
4. **Time Savings**: Each automated recovery saves approximately **{comparison.get('time_saved_per_incident', 'N/A')}** compared to manual response

---

## Closed-Loop System Performance

```
Monitor (15s) → Detect (ML) → Confirm (2 checks) → Heal (restart) → Verify (health check)
                                                                          ↓
Total cycle time: ~{mttr['mttr_formatted']} average
```
"""

    md_path = os.path.join(output_dir, "report.md")
    with open(md_path, "w") as f:
        f.write(md_report)
    logging.info(f"Markdown report saved to {md_path}")

    # Print summary to console
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  MTTR (Automated):    {mttr['mttr_formatted']}")
    print(f"  MTTR (Manual est.):  {comparison.get('manual_mttr_formatted', 'N/A')}")
    print(f"  Improvement:         {comparison.get('improvement_percent', 'N/A')}% faster")
    print(f"  Speedup:             {comparison.get('speedup_factor', 'N/A')}x")
    print(f"  Success Rate:        {reliability['success_rate']}%")
    print(f"  Total Events:        {reliability['total_events']}")
    print("=" * 60 + "\n")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate self-healing system performance"
    )
    parser.add_argument(
        "--healing-log",
        type=str,
        default="../anomaly_detector/data/healing_events.csv",
        help="Path to healing events CSV log",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Output directory for reports",
    )
    args = parser.parse_args()

    events = load_healing_events(args.healing_log)
    generate_report(events, args.output)


if __name__ == "__main__":
    main()

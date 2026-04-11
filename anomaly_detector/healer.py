"""
Self-Healing Engine — Docker SDK-based automated recovery.

Uses the Docker socket to restart degraded containers when anomalies are detected.
Includes cooldown logic, health verification, event logging, and MTTR tracking.
"""

import time
import json
import os
import csv
import logging
from datetime import datetime

import docker

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - [HEALER] %(message)s"
)

# ── Configuration ──────────────────────────────────────────────────────────────

COOLDOWN_SECONDS = int(os.environ.get("HEALING_COOLDOWN", "60"))
TARGET_CONTAINER = os.environ.get("TARGET_CONTAINER", "flask_app")
HEALTH_CHECK_URL = os.environ.get("HEALTH_CHECK_URL", "http://app:5000/health")
HEALING_LOG_FILE = os.environ.get("HEALING_LOG", "data/healing_events.csv")
MAX_RETRIES = 3
HEALTH_CHECK_TIMEOUT = 30  # seconds to wait for container to become healthy


class SelfHealer:
    """
    Manages automated healing actions on Docker containers.

    Features:
    - Container restart with cooldown to prevent restart storms
    - Post-restart health verification
    - Event logging for MTTR calculation
    - Docker SDK integration via socket mount
    """

    def __init__(self):
        try:
            self.client = docker.from_env()
            logging.info("Docker client connected successfully")
            logging.info(f"Target container: {TARGET_CONTAINER}")
            logging.info(f"Cooldown: {COOLDOWN_SECONDS}s")
        except docker.errors.DockerException as e:
            logging.error(f"Failed to connect to Docker: {e}")
            logging.error("Make sure /var/run/docker.sock is mounted")
            self.client = None

        self.last_heal_time = 0
        self._ensure_log_file()

    def _ensure_log_file(self):
        """Create the healing event log CSV with headers if it doesn't exist."""
        os.makedirs(os.path.dirname(HEALING_LOG_FILE) or "data", exist_ok=True)
        if not os.path.exists(HEALING_LOG_FILE):
            with open(HEALING_LOG_FILE, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "container",
                    "action",
                    "reason",
                    "reconstruction_error",
                    "threshold",
                    "recovery_time_seconds",
                    "success",
                    "notes",
                ])
            logging.info(f"Created healing event log: {HEALING_LOG_FILE}")

    def can_heal(self) -> bool:
        """Check if enough time has passed since the last healing action."""
        elapsed = time.time() - self.last_heal_time
        if elapsed < COOLDOWN_SECONDS:
            logging.warning(
                f"Cooldown active: {COOLDOWN_SECONDS - elapsed:.0f}s remaining"
            )
            return False
        return True

    def restart_container(
        self, reason: str, reconstruction_error: float = 0.0, threshold: float = 0.0
    ) -> dict:
        """
        Restart the target container and verify recovery.

        Returns:
            dict with keys: success, recovery_time, notes
        """
        if self.client is None:
            logging.error("Docker client not available — cannot heal")
            return {"success": False, "recovery_time": 0, "notes": "No Docker client"}

        if not self.can_heal():
            return {"success": False, "recovery_time": 0, "notes": "Cooldown active"}

        event_time = datetime.utcnow().isoformat()
        start_time = time.time()
        result = {"success": False, "recovery_time": 0, "notes": ""}

        try:
            # Get the container
            container = self.client.containers.get(TARGET_CONTAINER)
            old_status = container.status
            logging.info(
                f"🔄 HEALING: Restarting container '{TARGET_CONTAINER}' "
                f"(current status: {old_status})"
            )
            logging.info(f"   Reason: {reason}")
            logging.info(
                f"   Error: {reconstruction_error:.6f} > "
                f"Threshold: {threshold:.6f}"
            )

            # Restart the container
            container.restart(timeout=10)
            self.last_heal_time = time.time()

            # Verify recovery
            recovery_ok = self._verify_health(timeout=HEALTH_CHECK_TIMEOUT)
            recovery_time = time.time() - start_time

            if recovery_ok:
                result = {
                    "success": True,
                    "recovery_time": recovery_time,
                    "notes": f"Container restarted and healthy in {recovery_time:.1f}s",
                }
                logging.info(
                    f"✅ HEALED: Container recovered in {recovery_time:.1f}s"
                )
            else:
                result = {
                    "success": False,
                    "recovery_time": recovery_time,
                    "notes": "Container restarted but health check failed",
                }
                logging.error(
                    "❌ HEAL FAILED: Container restarted but health check failed"
                )

        except docker.errors.NotFound:
            result["notes"] = f"Container '{TARGET_CONTAINER}' not found"
            logging.error(result["notes"])
        except docker.errors.APIError as e:
            result["notes"] = f"Docker API error: {e}"
            logging.error(result["notes"])
        except Exception as e:
            result["notes"] = f"Unexpected error: {e}"
            logging.error(result["notes"])

        # Log the event
        self._log_event(
            timestamp=event_time,
            action="restart",
            reason=reason,
            reconstruction_error=reconstruction_error,
            threshold=threshold,
            recovery_time=result["recovery_time"],
            success=result["success"],
            notes=result["notes"],
        )

        return result

    def _verify_health(self, timeout: int = 30) -> bool:
        """
        Wait for the container to become healthy after restart.
        Polls the container status via Docker API.
        """
        import requests as req

        deadline = time.time() + timeout
        attempt = 0

        while time.time() < deadline:
            attempt += 1
            time.sleep(2)  # wait before checking

            try:
                container = self.client.containers.get(TARGET_CONTAINER)
                if container.status == "running":
                    # Also try HTTP health check
                    try:
                        resp = req.get(HEALTH_CHECK_URL, timeout=3)
                        if resp.status_code == 200:
                            logging.info(
                                f"Health check passed on attempt {attempt}"
                            )
                            return True
                    except req.exceptions.ConnectionError:
                        logging.info(
                            f"Health check attempt {attempt} — "
                            f"container starting..."
                        )
                        continue
            except Exception as e:
                logging.warning(f"Health check attempt {attempt} error: {e}")
                continue

        return False

    def _log_event(self, **kwargs):
        """Append a healing event to the CSV log."""
        try:
            with open(HEALING_LOG_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    kwargs.get("timestamp", ""),
                    TARGET_CONTAINER,
                    kwargs.get("action", ""),
                    kwargs.get("reason", ""),
                    kwargs.get("reconstruction_error", 0),
                    kwargs.get("threshold", 0),
                    kwargs.get("recovery_time", 0),
                    kwargs.get("success", False),
                    kwargs.get("notes", ""),
                ])
        except Exception as e:
            logging.error(f"Failed to log healing event: {e}")

    def check_container_health(self) -> dict:
        """
        Get current container health status.
        Returns dict with status info.
        """
        if self.client is None:
            return {"status": "unknown", "error": "No Docker client"}

        try:
            container = self.client.containers.get(TARGET_CONTAINER)
            return {
                "status": container.status,
                "name": container.name,
                "image": container.image.tags[0] if container.image.tags else "unknown",
                "started_at": container.attrs.get("State", {}).get("StartedAt", ""),
            }
        except docker.errors.NotFound:
            return {"status": "not_found", "error": f"Container '{TARGET_CONTAINER}' not found"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

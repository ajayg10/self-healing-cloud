from locust import HttpUser, task, between
import random

class AppUser(HttpUser):
    """
    Simulates a realistic user hitting your Flask app.
    wait_time means each simulated user waits 1-3 seconds between requests.
    This creates natural traffic variance — not a robotic constant load.
    """
    wait_time = between(1, 3)

    @task(7)
    def visit_home(self):
        """
        Most traffic hits the home endpoint.
        Weight 7 means this runs 7x more than the slow endpoint.
        """
        self.client.get("/")

    @task(3)
    def visit_health(self):
        """
        Simulates health check traffic — common in real microservices.
        """
        self.client.get("/health")

    @task(1)
    def visit_slow(self):
        """
        Occasional slow requests — simulates a heavier operation.
        This adds natural latency variance to your baseline data.
        """
        self.client.get("/slow")
        
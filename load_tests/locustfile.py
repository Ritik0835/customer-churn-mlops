"""Exercise only the isolated local server created by run.py."""
import json
import os
from pathlib import Path

from locust import HttpUser, constant, task

CUSTOMER = json.loads(Path(__file__).with_name("customer.json").read_text())
TARGET = "http://127.0.0.1:18080"


class Customer(HttpUser):
    host = TARGET
    wait_time = constant(0)

    def on_start(self):
        if self.host != TARGET:
            raise ValueError("This benchmark is local only")
        self.client.trust_env = False
        self.client.headers.update({"X-API-Key": os.environ["BENCH_KEY"]})

    @task
    def predict(self):
        with self.client.post(
            "/predict", json=CUSTOMER, timeout=10, allow_redirects=False, catch_response=True
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
                return
            try:
                result = response.json()
                if (result["prediction"] not in (0, 1)
                        or not 0 <= result["churn_probability"] <= 1
                        or result["model_version"] != os.environ["BENCH_VERSION"]):
                    response.failure("Unexpected prediction or version")
            except (ValueError, KeyError, TypeError):
                response.failure("Malformed response")

from __future__ import annotations

import os
import random
from locust import HttpUser, between, task


class GatewayUser(HttpUser):
    wait_time = between(0.05, 0.2)

    def on_start(self) -> None:
        self.api_key = os.environ.get("AEGISOPS_API_KEY", "")
        self.headers = {"Authorization": f"Bearer {self.api_key}"}

    @task(6)
    def simple_query(self) -> None:
        prompts = [
            "What are your support hours?",
            "How do I reset my account password?",
            "Explain two-factor authentication in one sentence.",
        ]
        self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json={
                "messages": [{"role": "user", "content": random.choice(prompts)}],
                "routing_policy": "auto",
                "alpha": 0.5,
                "max_tokens": 128,
            },
            name="/v1/chat/completions [simple]",
        )

    @task(3)
    def complex_query(self) -> None:
        self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Analyze a SQL deadlock across orders and invoices tables and propose a safe migration rollback plan.",
                    }
                ],
                "routing_policy": "auto",
                "alpha": 0.5,
                "max_tokens": 256,
            },
            name="/v1/chat/completions [complex]",
        )

    @task(1)
    def check_metrics(self) -> None:
        self.client.get("/metrics", name="/metrics")

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class SlackTeamsCard:
    title: str
    tenant_id: str
    review_id: str
    summary: str
    approve_url: str
    reject_url: str


class EnterpriseWebhookConnector:
    """Builds and dispatches Slack / MS Teams HITL approval cards."""

    def __init__(self, webhook_url: str | None = None) -> None:
        self.webhook_url = webhook_url or os.getenv("SLACK_OR_TEAMS_WEBHOOK_URL", "")

    @staticmethod
    def format_slack_payload(card: SlackTeamsCard) -> dict[str, Any]:
        return {
            "text": f"[{card.tenant_id}] {card.title}",
            "blocks": [
                {"type": "header", "text": {"type": "plain_text", "text": card.title}},
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"*Tenant:* `{card.tenant_id}`\n*Review:* `{card.review_id}`\n{card.summary}"},
                },
                {
                    "type": "actions",
                    "elements": [
                        {"type": "button", "text": {"type": "plain_text", "text": "Approve"}, "style": "primary", "url": card.approve_url},
                        {"type": "button", "text": {"type": "plain_text", "text": "Reject"}, "style": "danger", "url": card.reject_url},
                    ],
                },
            ],
        }

    async def send_hitl_card(self, card: SlackTeamsCard) -> dict[str, Any]:
        payload = self.format_slack_payload(card)
        if not self.webhook_url:
            return {"delivered": False, "reason": "no_webhook_configured", "payload": payload}
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(self.webhook_url, json=payload)
            resp.raise_for_status()
            return {"delivered": True, "status_code": resp.status_code}

import json
import urllib.request

from .base import AthenaAgent


class ClaudeAgent(AthenaAgent):
    role = "reviewer"
    display_name = "Claude Reviewer"

    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    def complete(self, system: str, prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "max_tokens": 1024,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/messages",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode())
            return body["content"][0]["text"]
        except Exception as exc:
            raise RuntimeError(f"Claude call failed: {exc}") from exc

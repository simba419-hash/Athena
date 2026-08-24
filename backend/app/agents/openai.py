import json
import urllib.request

from .base import AthenaAgent


class OpenAIAgent(AthenaAgent):
    """OpenAI-compatible chat client (works for OpenAI and any
    /v1/chat/completions endpoint such as NVIDIA NIM)."""

    role = "overseer"
    display_name = "OpenAI Overseer"

    def __init__(self, api_key: str, base_url: str, model: str,
                 display_name: str | None = None,
                 reasoning_effort: str | None = None):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = 120
        self.max_tokens = None
        self.reasoning_effort = reasoning_effort
        if display_name:
            self.display_name = display_name

    def complete(self, system: str, prompt: str) -> str:
        payload_dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
        }
        if self.max_tokens:
            payload_dict["max_tokens"] = self.max_tokens
        if self.reasoning_effort:
            payload_dict["reasoning_effort"] = self.reasoning_effort
        payload = json.dumps(payload_dict).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode())
            message = body["choices"][0]["message"]
            text = message.get("content")
            if not text:
                text = message.get("reasoning") or message.get("reasoning_content") or ""
            return text
        except Exception as exc:
            raise RuntimeError(f"OpenAI call failed: {exc}") from exc

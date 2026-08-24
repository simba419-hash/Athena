from ..config import get_settings
from .base import AthenaAgent, MockAgent
from .claude import ClaudeAgent
from .gemini import GeminiAgent
from .openai import OpenAIAgent

ROLE_PROVIDER = {
    "overseer": ("overseer_api_key", OpenAIAgent),
    "reviewer": ("anthropic_api_key", ClaudeAgent),
}


def get_agent(role: str) -> AthenaAgent:
    role = role.lower()
    settings = get_settings()

    if role == "analyst":
        if settings.gemini_api_key and settings.analyst_provider == "gemini":
            return GeminiAgent(
                settings.gemini_api_key,
                settings.gemini_base_url,
                settings.gemini_model,
            )
        if settings.analyst_provider == "nvidia" and settings.overseer_api_key:
            return OpenAIAgent(
                settings.overseer_api_key,
                settings.overseer_base_url,
                settings.analyst_model,
                display_name="NVIDIA Analyst",
            )
        return MockAgent(role)

    if role not in ROLE_PROVIDER:
        raise KeyError(f"unknown agent role '{role}'")
    key_name, cls = ROLE_PROVIDER[role]
    api_key = getattr(settings, key_name)
    if not api_key:
        return MockAgent(role)
    try:
        if cls is OpenAIAgent:
            return cls(
                api_key,
                settings.overseer_base_url,
                settings.overseer_model,
                display_name="NVIDIA Overseer",
            )
        if cls is ClaudeAgent:
            return cls(api_key, settings.anthropic_base_url, settings.claude_model)
    except Exception:
        return MockAgent(role)


def agent_status() -> list:
    return [get_agent(role).info() for role in ROLE_PROVIDER]

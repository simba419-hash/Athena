import os
from dataclasses import dataclass
from pathlib import Path

_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def _load_env_file() -> None:
    if not _ENV_FILE.exists():
        return
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


@dataclass
class Settings:
    overseer_api_key: str = ""
    overseer_base_url: str = "https://integrate.api.nvidia.com/v1"
    overseer_model: str = "nvidia/llama-3.3-nemotron-super-49b-v1.5"

    analyst_provider: str = "gemini"
    analyst_model: str = "openai/gpt-oss-20b"

    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    gemini_model: str = "gemini-2.0-flash"

    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com"
    claude_model: str = "claude-sonnet-4-20250514"


def get_settings() -> Settings:
    _load_env_file()
    return Settings(
        overseer_api_key=os.getenv("OVERSEER_API_KEY", ""),
        overseer_base_url=os.getenv(
            "OVERSEER_BASE_URL", "https://integrate.api.nvidia.com/v1"
        ),
        overseer_model=os.getenv(
            "OVERSEER_MODEL", "nvidia/llama-3.3-nemotron-super-49b-v1.5"
        ),
        analyst_provider=os.getenv("ANALYST_PROVIDER", "gemini").lower(),
        analyst_model=os.getenv("ANALYST_MODEL", "openai/gpt-oss-20b"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_base_url=os.getenv(
            "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com"
        ),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        anthropic_base_url=os.getenv(
            "ANTHROPIC_BASE_URL", "https://api.anthropic.com"
        ),
        claude_model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514"),
    )

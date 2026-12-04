from dataclasses import dataclass
import os
from dotenv import load_dotenv

@dataclass(frozen=True)
class LLMConfig:
    """COnfiguration for the LLM API client."""

    api_key: str
    base_url: str
    model : str
    timeout_seconds: float

def _get_required_env(name: str) -> str:
    """Return a required environment variable or raise ValueError if not set."""
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Required environment variable '{name}' is not set.")
    return value

def load_llm_config() -> LLMConfig:
    """Load and validate LLM configuration from environment variables."""
    load_dotenv()

    api_key = _get_required_env("LLM_API_KEY")
    base_url = _get_required_env("LLM_BASE_URL")
    model = _get_required_env("LLM_MODEL")

    raw_timeout = os.getenv("LLM_TIMEOUT_SECONDS", "").strip()
    timeout_seconds = float(raw_timeout) if raw_timeout else 30.0
    if timeout_seconds <=0:
        raise ValueError("LLM_TIMEOUT_SECONDS must be greater than 0")

    return LLMConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout_seconds=timeout_seconds,
    )


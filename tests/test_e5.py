import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
from src.client import LLMClient, LLMClientError
from src.config import load_llm_config


def test_timeout_raises_llm_client_error(base_config) -> None:
    """Force httpx.ReadTimeout to ensure TimeoutException maps to LLMClientError."""
    client = LLMClient(config=base_config, temperature=0.2, max_tokens=200)
    messages = [{"role": "user", "content": "Say hello in one word."}]

    with patch.object(httpx.Client, "post", side_effect=httpx.ReadTimeout("timed out")):
        try:
            client.complete(messages)
        except LLMClientError as exc:
            assert exc.status_code is None
            assert "timed out" in str(exc).lower()
            print(f"[PASS] Timeout handled as LLMClientError: {exc}")
        else:
            raise AssertionError("Expected LLMClientError on timeout, but call succeeded.")


def test_invalid_api_key_raises_401_client_error(base_config) -> None:
    """Use an invalid API key to verify HTTP 401 is wrapped with status_code=401."""
    bad_auth_config = replace(base_config, api_key="invalid-key-for-testing")
    client = LLMClient(config=bad_auth_config, temperature=0.2, max_tokens=200)

    messages = [{"role": "user", "content": "Say hello in one word."}]
    try:
        client.complete(messages)
    except LLMClientError as exc:
        assert exc.status_code == 401, f"Expected status_code=401, got {exc.status_code}"
        print(f"[PASS] HTTP 401 handled as LLMClientError: {exc}")
    else:
        raise AssertionError("Expected LLMClientError on 401, but call succeeded.")


def main() -> None:
    """Run E5 defensive error-handling checks."""
    base_config = load_llm_config()
    test_timeout_raises_llm_client_error(base_config)
    test_invalid_api_key_raises_401_client_error(base_config)


if __name__ == "__main__":
    main()
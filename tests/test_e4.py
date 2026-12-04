import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.client import LLMClient, LLMResponse, SimpleChatSession
from src.config import load_llm_config


def main() -> None:
    """Verify LLMResponse fields, metrics extraction, and clean session history."""
    config = load_llm_config()
    client = LLMClient(config=config, temperature=0.2, max_tokens=3000)

    session = SimpleChatSession(
        client=client,
        system_prompt="You are a concise technical assistant. Answer in French in 1 sentence.",
    )

    response = session.send("Give one concrete benefit of tracking token usage per LLM call.")

    assert isinstance(response, LLMResponse), f"Expected LLMResponse, got {type(response)}"
    assert isinstance(session.messages[-1]["content"], str), "Assistant history content must be str"

    print(f"Model resolved : {response.model}")
    print(f"Latency        : {response.latency_seconds:.2f}s")
    print(f"Prompt tokens  : {response.prompt_tokens}")
    print(f"Completion tok : {response.completion_tokens}")
    print(f"Total tokens   : {response.total_tokens}")
    print(f"Response       : {response.content}")


if __name__ == "__main__":
    main()
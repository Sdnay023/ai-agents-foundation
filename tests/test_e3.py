import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.client import LLMClient, SimpleChatSession
from src.config import load_llm_config


def main() -> None:
    """Run a multi-turn conversation test and measure response latency per turn."""
    config = load_llm_config()
    client = LLMClient(config=config, temperature=0.2, max_tokens=3000)

    session = SimpleChatSession(
        client=client,
        system_prompt="You are a concise technical assistant. Answer clearly in 1 to 2 sentences.",
    )

    prompts = [
        "Remember this project code name: ATLAS-9. Confirm in one short sentence. answer in french.",
        "What is a stateless API? Answer in one short sentence.answer in french",
        "Which project code name did I give you in the first turn, and what is one risk of sending full history every turn?answer in french",
    ]

    for turn_index, user_input in enumerate(prompts, start=1):
        print(f"\n--- Turn {turn_index} ---")
        print(f"User: {user_input}")

        start_time = time.perf_counter()
        response = session.send(user_input)
        elapsed_seconds = time.perf_counter() - start_time

        print(f"Assistant ({elapsed_seconds:.2f}s): {response.content}")
        print(f"History messages count: {len(session.messages)}")


if __name__ == "__main__":
    main()
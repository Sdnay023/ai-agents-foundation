
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.client import LLMClient
from src.config import load_llm_config


def main() -> None:
    config = load_llm_config()
    client = LLMClient(config=config, temperature=0.2, max_tokens=3000)

    messages = [
        {"role": "system", "content": "You are a concise technical assistant."},
        {"role": "user", "content": "In french, explain in 2 sentences why LLM APIs are stateless."},
    ]

    response = client.complete(messages)
    print("Assistant reply:")
    print(response.content)
    print(f"Metrics: model={response.model}, tokens={response.total_tokens}, latency={response.latency_seconds:.2f}s")


if __name__ == "__main__":
    main()
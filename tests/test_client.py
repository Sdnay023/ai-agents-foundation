import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.client import LLMClient, LLMClientError, LLMResponse, SimpleChatSession
from src.config import load_llm_config


def main() -> None:
    """Validate LLMClient and SimpleChatSession using configuration loaded from .env."""
    config = load_llm_config()
    print(f"Config loaded: model={config.model}, timeout={config.timeout_seconds}s")

    client = LLMClient(config=config, temperature=0.2, max_tokens=1000)
    session = SimpleChatSession(
        client=client,
        system_prompt="You are a concise technical assistant. Answer clearly in French.",
    )

    prompts = [
        "Retiens le mot-clé ORION-42. Confirme en une courte phrase.",
        "Explique en une phrase la différence entre un appel stateless et une session de chat.",
        "Quel était le mot-clé du premier tour ?",
    ]

    for index, prompt in enumerate(prompts, start=1):
        print(f"\n--- Tour {index} ---")
        try:
            response = session.send(prompt)
        except LLMClientError as exc:
            print(f"[ERREUR LLMClientError] status={exc.status_code} | {exc}")
            break

        assert isinstance(response, LLMResponse)
        print(f"Modèle   : {response.model}")
        print(f"Latence  : {response.latency_seconds:.2f}s")
        print(
            f"Tokens   : prompt={response.prompt_tokens}, "
            f"completion={response.completion_tokens}, total={response.total_tokens}"
        )
        print(f"Réponse  : {response.content}")
        print(f"Historique: {len(session.messages)} messages")


if __name__ == "__main__":
    main()
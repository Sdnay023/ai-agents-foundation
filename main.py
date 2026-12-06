import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.client import LLMClient, LLMClientError, SimpleChatSession, LLMResponse
from src.config import load_llm_config

def run_cli() -> None:
    """Run an interactive CLI chat Loop with per-tun and cumulative token metrics"""
    config = load_llm_config()
    client = LLMClient(config=config, temperature=0.2, max_tokens=3000)
    
    session = SimpleChatSession(
        client=client,
        system_prompt="You are a concise technical assistant. Answer clearly in French.",
    )
    
    cumulative_prompt_tokens = 0
    cumulative_completion_tokens = 0
    turn = 0
    
    print("=== AI Agents Foundation CLI Chat (E6) ===")
    print("Commands: '/exit' or '/quit' to leave, '/stats' for token summary.\n")
    
    while True:
        try:
            user_input = input("You> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting CLI.")
            break
        
        if not user_input:
            continue
        
        if user_input.lower() in ("/exit", "/quit"):
            print("Exiting CLI.")
            break
        
        if user_input.lower() == "/stats":
            print(
                f"[Stats] turns={turn}, messages={len(session.messages)}, "
                f"cum_prompt={cumulative_prompt_tokens}, cum_completion={cumulative_completion_tokens}, "
                f"cum_total={cumulative_prompt_tokens + cumulative_completion_tokens}"
            )
            continue
        turn += 1
        try:
            response = session.send(user_input)
        except ValueError as exc:
            turn -= 1
            print(f"[Input Error] {exc}")
            continue
        except LLMClientError as exc:
            turn -= 1
            print(f"[LLM Error] {exc} (status_code={exc.status_code})")
            continue

        cumulative_prompt_tokens += response.prompt_tokens
        cumulative_completion_tokens += response.completion_tokens

        print(f"\nAssistant ({response.model}, {response.latency_seconds:.2f}s):")
        print(response.content)
        print(
            f"[Turn {turn} Metrics] prompt={response.prompt_tokens} "
            f"(cum={cumulative_prompt_tokens}), "
            f"completion={response.completion_tokens} "
            f"(cum={cumulative_completion_tokens}), "
            f"history_len={len(session.messages)}\n"
        )

if __name__ == "__main__":
    run_cli()
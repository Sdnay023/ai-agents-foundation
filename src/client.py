from typing import Any
import httpx
from src.config import LLMConfig
from dataclasses import dataclass
import time


class LLMClient:
    """Stateless HTTP client for interacting with the LLM API."""
    
    def __init__(self,
                 config: LLMConfig,
                 temperature: float = 0.2,
                 max_tokens: int = 3000,
                 )-> None:
        self.config = config
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def build_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Build the request JSON payload for chat/completions"""
        if not messages:
            raise ValueError("Messages must not be empty.")
        return {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        
    def _build_headers(self) -> dict[str,str]:
        """Build HTTP request headers"""
        return {
            "Authorization":f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/ai-agents-foundation",
            "X-Title": "AI Agents Foundation",
        }

    
    def complete(self, messages: list[dict[str, str]]) -> str:
        """Send messages to /chat/completions and return the asssistant text response."""
        payload = self.build_payload(messages)
        headers = self._build_headers()

        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            response = client.post(
                self.config.base_url,
                headers=headers,
                json=payload,
            )
        response.raise_for_status()
        data = response.json()

        return data["choices"][0]["message"]["content"]
        

class SimpleChatSession:
    """Maintains multi-turn conversation history on top of a stateless LLMClient."""

    def __init__(self, client: LLMClient, system_prompt: str) -> None:
        self.client = client
        self.messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]

    def send(self, user_input: str) -> str:
        """Append user input, query the model with full history, and store reply"""
        cleaned_input = user_input.strip()
        if not cleaned_input:
            raise ValueError("user_input must not be empty")

        self.messages.append({"role": "user", "content": cleaned_input})
        reply = self.client.complete(self.messages)
        self.messages.append({"role": "assistant", "content": reply})
        return reply

@dataclass
class LLMResponse:
    """Structured response containing assistant content and execution metrics"""

    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    model: str
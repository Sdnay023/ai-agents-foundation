from typing import Any
import httpx
from src.config import LLMConfig
from dataclasses import dataclass
import time

class LLMClientError(Exception):
    """Custom exception for LLMClient errors."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code

@dataclass(frozen=True)
class LLMResponse:
    """Structured response containing assistant content and execution metrics"""

    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    model: str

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

    
    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Send messages to /chat/completions and return the asssistant text response with usage metrics."""
        payload = self.build_payload(messages)
        headers = self._build_headers()

        start_time = time.perf_counter()
        try:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                response = client.post(
                    self.config.base_url,
                    headers=headers,
                    json=payload,
                )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise LLMClientError(
                f"LLM request timed out after {self.config.timeout_seconds}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            body_preview = exc.response.text[:300]
            raise LLMClientError(
                f"LLM HTTP error {status}: {body_preview}",
                status_code=status,
            ) from exc
        except httpx.RequestError as exc:
            raise LLMClientError(f"LLM network error: {exc}") from exc
        
        latency_seconds = time.perf_counter() - start_time

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMClientError("LLM response body is not valid JSON.") from exc
        
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(f"Unexpected LLM response structure: {data}") from exc

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMClientError(f"Empty or non-string assistant content: {message}")


        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        total_tokens = int(
            usage.get("total_tokens", prompt_tokens + completion_tokens)
            or (prompt_tokens + completion_tokens)
        )
        resolved_model = str(data.get("model") or self.config.model)

        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_seconds=latency_seconds,
            model=resolved_model,
        )


class SimpleChatSession:
    """Maintains multi-turn conversation history on top of a stateless LLMClient."""

    def __init__(self, client: LLMClient, system_prompt: str) -> None:
        self.client = client
        self.messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]

    def send(self, user_input: str) -> LLMResponse:
        """Append user input, query the model with full history, and store reply"""
        cleaned_input = user_input.strip()
        if not cleaned_input:
            raise ValueError("user_input must not be empty")

        self.messages.append({"role": "user", "content": cleaned_input})
        response = self.client.complete(self.messages)
        self.messages.append({"role": "assistant", "content": response.content})
        return response


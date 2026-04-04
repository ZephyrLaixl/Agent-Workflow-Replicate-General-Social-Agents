"""LLM client wrapper for OpenAI-compatible APIs."""

import time
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential


@dataclass
class ChatMessage:
    """Chat message structure."""
    role: str  # "system", "user", "assistant"
    content: str


@dataclass
class ChatResponse:
    """Chat completion response."""
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    raw_response: Optional[Any] = None


class LLMClient:
    """OpenAI-compatible LLM client."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str,
        base_url: Optional[str] = None,
    ):
        """Initialize LLM client.

        Args:
            provider: Provider name (deepseek, siliconflow, openai)
            api_key: API key
            model: Model identifier
            base_url: Base URL for API (optional for OpenAI)
        """
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url

        # Initialize OpenAI client
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url

        self._client = OpenAI(**client_kwargs)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    def chat(
        self,
        messages: List[ChatMessage],
        temperature: float = 1.0,
        max_tokens: int = 256,
    ) -> ChatResponse:
        """Send chat completion request.

        Args:
            messages: List of chat messages
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            ChatResponse with generated content
        """
        # Convert to API format
        api_messages = [
            {"role": m.role, "content": m.content}
            for m in messages
        ]

        # Make API call
        response = self._client.chat.completions.create(
            model=self.model,
            messages=api_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # Parse response
        content = response.choices[0].message.content or ""

        usage = None
        if hasattr(response, "usage"):
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return ChatResponse(
            content=content,
            model=self.model,
            usage=usage,
            raw_response=response,
        )

    def generate_with_retry(
        self,
        messages: List[ChatMessage],
        temperature: float = 1.0,
        max_tokens: int = 256,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> Optional[ChatResponse]:
        """Generate response with manual retry logic.

        Args:
            messages: List of chat messages
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            max_retries: Maximum number of retries
            retry_delay: Delay between retries in seconds

        Returns:
            ChatResponse or None if all retries failed
        """
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                return self.chat(messages, temperature, max_tokens)
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    print(f"Attempt {attempt + 1} failed: {e}")
                    print(f"Retrying in {retry_delay}s...")
                    time.sleep(retry_delay)

        print(f"All {max_retries + 1} attempts failed. Last error: {last_error}")
        return None

    def __repr__(self) -> str:
        return f"LLMClient(provider={self.provider}, model={self.model})"

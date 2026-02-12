from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import OpenAI


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for LLM engine.

    Attributes:
        provider: LLM provider type (e.g., "openai_compatible").
        model: Model name (e.g., "glm-4-flashx", "gpt-4o-mini").
        temperature: Sampling temperature (0.0-2.0).
        max_tokens: Maximum tokens to generate.
        max_retries: Maximum retry attempts on API failures.
        base_url: Optional base URL for OpenAI-compatible endpoints (e.g., Zhipu, vLLM).
    """

    provider: str
    model: str
    temperature: float
    max_tokens: int
    max_retries: int
    base_url: Optional[str] = None


class LLMEngine:
    """Thin wrapper around OpenAI Python SDK (also works with OpenAI-compatible endpoints).

    Supports automatic retry with exponential backoff on API failures.
    Reads OPENAI_API_KEY from environment variables.
    """

    def __init__(self, cfg: LLMConfig):
        """Initialize LLM engine with configuration.

        Args:
            cfg: LLM configuration including model, temperature, base_url, etc.
        """
        self.cfg = cfg
        base_url = (cfg.base_url or "").strip() or None
        # OpenAI() reads OPENAI_API_KEY from env; base_url enables vLLM/DeepSeek style endpoints.
        self.client = OpenAI(base_url=base_url) if base_url else OpenAI()

    def chat(
        self,
        *,
        system: Optional[str],
        user: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Send a chat completion request to the LLM.

        Args:
            system: Optional system message (role="system").
            user: User message content (role="user").
            temperature: Override default temperature. If None, uses config value.
            max_tokens: Override default max_tokens. If None, uses config value.
            extra: Additional keyword arguments to pass to the API call.

        Returns:
            The content of the assistant's response (stripped of whitespace).

        Raises:
            RuntimeError: If all retry attempts fail.
        """
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        t = self.cfg.temperature if temperature is None else temperature
        mt = self.cfg.max_tokens if max_tokens is None else max_tokens
        extra = extra or {}

        last_err: Optional[Exception] = None
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,
                    temperature=t,
                    max_tokens=mt,
                    **extra,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as e:  # noqa: BLE001
                last_err = e
                # basic exponential backoff
                sleep_s = min(8.0, 0.5 * (2 ** (attempt - 1)))
                time.sleep(sleep_s)
        raise RuntimeError(f"LLM call failed after {self.cfg.max_retries} retries: {last_err}")


def expand_env_vars(value: Any) -> Any:
    """Recursively expand environment variables in configuration values.

    Supports strings (e.g., "${VAR_NAME}"), dicts, and lists.
    Non-string values are returned as-is.

    Args:
        value: Configuration value that may contain environment variable references.

    Returns:
        Value with environment variables expanded (if applicable).
    """
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env_vars(v) for v in value]
    return value


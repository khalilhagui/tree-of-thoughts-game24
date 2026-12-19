"""OpenAI API client for the student-authored experiment solvers."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


@dataclass(frozen=True)
class ModelResponse:
    """Minimal response data needed by CoT and ToT experiment code."""

    text: str
    prompt_tokens: int | None
    completion_tokens: int | None


class LLMRequestError(RuntimeError):
    """Safe, provider-neutral wrapper for a failed model request."""


def create_model_client() -> tuple[OpenAI, str]:
    """Load local configuration and create an OpenAI client."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    model_id = os.getenv("MODEL_ID")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not configured. Add it to the local .env file."
        )
    if not model_id:
        raise RuntimeError(
            "MODEL_ID is not configured. Add it to the local .env file."
        )
    return OpenAI(api_key=api_key), model_id


def generate_text(
    client: OpenAI,
    model_id: str,
    prompt: str,
    temperature: float = 0.7,
    timeout_seconds: float = 60.0,
) -> ModelResponse:
    """Generate one text response and expose available usage data."""
    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            timeout=timeout_seconds,
        )
    except OpenAIError as error:
        code = getattr(error, "code", None)
        if code == "credit_balance_exhausted":
            raise LLMRequestError(
                "The OpenAI account has no remaining API credits."
            ) from error
        raise LLMRequestError(
            f"The model request failed: {type(error).__name__}"
        ) from error
    content = response.choices[0].message.content or ""
    usage = response.usage
    return ModelResponse(
        text=content,
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
    )

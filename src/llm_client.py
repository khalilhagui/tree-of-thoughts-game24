"""Groq API client for the student-authored experiment solvers."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from groq import Groq
from groq import GroqError


@dataclass(frozen=True)
class ModelResponse:
    """Minimal response data needed by CoT and ToT experiment code."""

    text: str
    prompt_tokens: int | None
    completion_tokens: int | None


class LLMRequestError(RuntimeError):
    """Safe, provider-neutral wrapper for a failed model request."""


def create_model_client() -> tuple[Groq, str]:
    """Load local configuration and create a Groq client."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
    model_id = os.getenv("MODEL_ID")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Add it to the local .env file."
        )
    if not model_id:
        raise RuntimeError(
            "MODEL_ID is not configured. Add it to the local .env file."
        )
    return Groq(api_key=api_key), model_id


def generate_text(
    client: Groq,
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
    except GroqError as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status == 401:
            message = "Groq rejected the API key (HTTP 401). Check GROQ_API_KEY."
        elif status == 403:
            message = "Groq denied access to this model or project (HTTP 403)."
        elif status == 404:
            message = (
                f"Groq could not find model '{model_id}' (HTTP 404). "
                "Check MODEL_ID against Groq's supported models."
            )
        elif status == 429:
            message = (
                "Groq rate or quota limit reached (HTTP 429). Check account limits."
            )
        elif status is not None:
            message = f"Groq request failed with HTTP {status}."
        else:
            message = f"Groq connection/request failed: {type(error).__name__}."
        raise LLMRequestError(
            message
        ) from error
    content = response.choices[0].message.content or ""
    usage = response.usage
    return ModelResponse(
        text=content,
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
    )

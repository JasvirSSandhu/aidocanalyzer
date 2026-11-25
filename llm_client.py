"""
llm_client.py — One small wrapper around the Large Language Model (LLM) providers.

    LLM_PROVIDER=auto   → Groq if GROQ_API_KEY is set, else OpenAI if OPENAI_API_KEY is set, else mock
    LLM_PROVIDER=groq | openai | mock  → force one

How an LLM works (viva point): it is a decoder-only transformer trained on next-token
prediction. Given the prompt, it predicts the most likely next token, appends it, and
repeats. With temperature = 0 it always picks the single most likely token, so the output
is (nearly) deterministic — what we want for analysis rather than creative writing.

Safety rules:
  * JSON mode + temperature 0 + timeout + 3 retries with exponential backoff.
  * Any failure raises LLMError; the agents catch it and fall back to rule_analyzer.py,
    so the pipeline never crashes because of the LLM.
  * API keys are never printed or logged.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

from dotenv import load_dotenv

import config

logger = logging.getLogger(__name__)
load_dotenv(config.PROJECT_ROOT / ".env", override=False)


class LLMError(Exception):
    """Raised when the LLM cannot give a usable JSON answer (the caller then uses the rules)."""


class LLMClient:
    """Provider-agnostic JSON completion client. `mode` is 'groq', 'openai' or 'mock'."""

    def __init__(self, mode: str, api_key: str | None = None, model: str | None = None) -> None:
        self.mode = mode
        self.model = model or ""
        self._client: Any = None
        self.calls = 0
        if mode == "groq":
            from groq import Groq

            self.model = model or os.getenv("GROQ_MODEL") or config.DEFAULT_GROQ_MODEL
            self._client = Groq(api_key=api_key, timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0)
        elif mode == "openai":
            from openai import OpenAI

            self.model = model or os.getenv("OPENAI_MODEL") or config.DEFAULT_OPENAI_MODEL
            self._client = OpenAI(api_key=api_key, timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0)
        elif mode != "mock":
            raise ValueError(f"Unknown LLM mode: {mode}")

    @property
    def is_mock(self) -> bool:
        return self.mode == "mock"

    @property
    def label(self) -> str:
        """Human-readable badge text for the UI and reports."""
        if self.mode == "groq":
            return f"Groq ({self.model})"
        if self.mode == "openai":
            return f"OpenAI ({self.model})"
        return "Mock (offline rule-based)"

    # ----------------------------------------------------------------------------------
    def complete_json(self, system: str, user: str, schema_hint: str) -> dict[str, Any]:
        """Ask the LLM for a JSON object. Retries with exponential backoff; raises LLMError on failure."""
        if self.is_mock:
            raise LLMError("Mock mode has no LLM.")
        system_prompt = (f"{system}\n\nRespond with ONE valid JSON object only, no prose. "
                         f"Use exactly this JSON shape:\n{schema_hint}")
        last_error: Exception | None = None
        model_switched = False
        for attempt in range(config.LLM_MAX_RETRIES):
            try:
                self.calls += 1
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user}],
                    temperature=config.LLM_TEMPERATURE,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content or ""
                data = json.loads(content)
                if not isinstance(data, dict):
                    raise LLMError("LLM returned JSON that is not an object.")
                return data
            except Exception as exc:  # network, rate limit, bad JSON, deprecated model …
                last_error = exc
                message = str(exc).lower()
                if self.mode == "groq" and not model_switched and any(
                        marker in message for marker in ("decommission", "model_not_found", "does not exist",
                                                          "deprecated", "not found")):
                    model_switched = self._switch_groq_model()
                    if model_switched:
                        continue
                wait = config.LLM_BACKOFF_BASE_SECONDS * (2 ** attempt)
                logger.warning("[LLM] %s call failed (attempt %d/%d: %s). Retrying in %.0fs.",
                               self.mode, attempt + 1, config.LLM_MAX_RETRIES, type(exc).__name__, wait)
                if attempt + 1 < config.LLM_MAX_RETRIES:
                    time.sleep(wait)
        raise LLMError(f"LLM failed after {config.LLM_MAX_RETRIES} attempts: {type(last_error).__name__}")

    def _switch_groq_model(self) -> bool:
        """If the configured Groq model is retired, pick a current Llama 70B / 'versatile' model."""
        try:
            available = [m.id for m in self._client.models.list().data]
        except Exception:
            return False
        preferences = [
            lambda name: "llama" in name and "70b" in name and "versatile" in name,
            lambda name: "llama" in name and "70b" in name,
            lambda name: "versatile" in name,
            lambda name: "llama" in name,
        ]
        for prefer in preferences:
            candidates = sorted((m for m in available if prefer(m.lower())), reverse=True)
            if candidates:
                logger.warning("[LLM] Groq model '%s' unavailable; switching to '%s'.", self.model, candidates[0])
                self.model = candidates[0]
                return True
        return False


def detect_mode(api_key_override: str | None = None, provider_override: str | None = None) -> str:
    """Decide which provider to use, without creating a client."""
    if api_key_override:
        return "groq"
    provider = (provider_override or os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    if provider in ("groq", "openai", "mock"):
        if provider == "groq" and not os.getenv("GROQ_API_KEY"):
            return "mock"
        if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
            return "mock"
        return provider
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "mock"


def get_llm(api_key_override: str | None = None, provider_override: str | None = None) -> LLMClient:
    """
    Build the client. `api_key_override` is a Groq key pasted in the UI for this session only
    (it is never written to disk). Falls back to mock mode if the SDK cannot be initialised.
    """
    mode = detect_mode(api_key_override, provider_override)
    try:
        if mode == "groq":
            return LLMClient("groq", api_key=api_key_override or os.getenv("GROQ_API_KEY"))
        if mode == "openai":
            return LLMClient("openai", api_key=os.getenv("OPENAI_API_KEY"))
    except Exception as exc:
        logger.warning("[LLM] could not initialise %s client (%s); using mock mode.", mode, type(exc).__name__)
    return LLMClient("mock")

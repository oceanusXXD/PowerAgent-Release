"""Provider-agnostic OpenAI-compatible LLM runtime config for Gemini, GPT, and DeepSeek."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

from .client import LLMClient


@dataclass(frozen=True)
class LLMRuntimeConfig:
    provider: str
    model: str
    base_url: str
    api_key: str
    temperature: float = 0.0
    reasoning_effort: str | None = None
    max_tokens: int = 16384
    service_tier: str | None = None
    prompt_cache_key: str | None = None


_DEFAULT_BASE_URLS = {
    "deepseek": "https://api.deepseek.com",
    "openai": "https://api.openai.com/v1",
    "gpt": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "siliconflow": "https://api.siliconflow.cn/v1",
}

_DEFAULT_MODELS = {
    "deepseek": "deepseek-chat",
    "openai": "gpt-4.1",
    "gpt": "gpt-4.1",
    "gemini": "gemini-2.5-pro",
    "siliconflow": "deepseek-ai/DeepSeek-V3",
}


def load_llm_config(
    env_path: Path,
    *,
    provider: str = "deepseek",
    model: str | None = None,
    temperature: float = 0.0,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
) -> LLMRuntimeConfig:
    if env_path.is_file():
        load_dotenv(env_path, override=False)
    normalized_provider = provider.strip().lower()
    prefix = "OPENAI" if normalized_provider == "gpt" else normalized_provider.upper()
    api_key = (
        os.getenv(f"{prefix}_API_KEY", "").strip()
        or os.getenv("POWERAGENT_API_KEY", "").strip()
    )
    base_url = (
        os.getenv(f"{prefix}_BASE_URL", "").strip()
        or os.getenv("POWERAGENT_BASE_URL", "").strip()
        or _DEFAULT_BASE_URLS.get(normalized_provider, "")
    )
    if not api_key:
        raise ValueError(f"missing_{prefix}_API_KEY_or_POWERAGENT_API_KEY")
    if not base_url:
        raise ValueError(f"missing_{prefix}_BASE_URL_or_POWERAGENT_BASE_URL")
    selected_model = (
        model
        or os.getenv("POWERAGENT_MODEL")
        or _DEFAULT_MODELS.get(normalized_provider)
    )
    if not selected_model:
        raise ValueError(f"missing_model_for_provider:{normalized_provider}")
    selected_effort = (
        reasoning_effort
        if reasoning_effort is not None
        else os.getenv("POWERAGENT_REASONING_EFFORT", "").strip()
    ) or None
    env_max_tokens = os.getenv("POWERAGENT_MAX_TOKENS", "").strip()
    selected_max_tokens = int(max_tokens) if max_tokens is not None else (int(env_max_tokens) if env_max_tokens else 16384)
    return LLMRuntimeConfig(
        provider=normalized_provider,
        model=selected_model,
        base_url=base_url,
        api_key=api_key,
        temperature=float(temperature),
        reasoning_effort=selected_effort,
        max_tokens=selected_max_tokens,
        service_tier=(os.getenv("POWERAGENT_SERVICE_TIER") or None) if selected_model == "gpt-6.1-terra" else None,
        prompt_cache_key=(os.getenv("POWERAGENT_PROMPT_CACHE_KEY") or None) if selected_model == "gpt-6.1-terra" else None,
    )


def build_real_llm(config: LLMRuntimeConfig) -> LLMClient:
    return LLMClient(
        base_url=config.base_url,
        api_key=config.api_key,
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        timeout=180,
        max_retries=8,
        reasoning_effort=config.reasoning_effort,
        service_tier=config.service_tier,
        prompt_cache_key=config.prompt_cache_key,
    )

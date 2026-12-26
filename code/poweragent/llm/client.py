"""OpenAI-compatible LLM client with retry and JSON extraction."""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional for offline runs
    OpenAI = None


@dataclass
class ChatResult:
    text: str
    usage: Dict[str, int]
    raw: Any = None


class LLMClient:
    """Wrapper around OpenAI-compatible API with retry logic."""

    service_tier: Optional[str] = None
    prompt_cache_key: Optional[str] = None

    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float = 0.7, max_tokens: int = 16384,
                 timeout: int = 180, max_retries: int = 8,
                 reasoning_effort: Optional[str] = None,
                 service_tier: Optional[str] = None,
                 prompt_cache_key: Optional[str] = None):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.service_tier = service_tier
        self.prompt_cache_key = prompt_cache_key
        self.reasoning_effort = reasoning_effort.strip() if reasoning_effort and reasoning_effort.strip() else None
        if OpenAI is None:
            raise ImportError("openai package is required for live LLMClient calls")
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )

    def chat(self, messages: List[Dict[str, str]],
             temperature: Optional[float] = None,
             max_tokens: Optional[int] = None) -> ChatResult:
        """Send chat completion request with retry."""
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens
        req_kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": tokens,
        }
        if self.reasoning_effort:
            req_kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}
        if self.prompt_cache_key:
            req_kwargs["prompt_cache_key"] = self.prompt_cache_key

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                if self.service_tier:
                    # The gateway exposes the actual tier and effort on Responses.
                    response = self._client.responses.create(
                        model=self.model, input=messages, temperature=temp,
                        max_output_tokens=tokens, store=False,
                        service_tier=self.service_tier,
                        **({"reasoning": {"effort": self.reasoning_effort}} if self.reasoning_effort else {}),
                        **({"prompt_cache_key": self.prompt_cache_key} if self.prompt_cache_key else {}),
                    )
                    if not response.output_text.strip():
                        raise RuntimeError(f"empty_llm_content: {response.status}")
                    u = response.usage
                    return ChatResult(response.output_text, {
                        "prompt_tokens": u.input_tokens,
                        "cached_tokens": u.input_tokens_details.cached_tokens,
                        "completion_tokens": u.output_tokens,
                    }, response)
                response = self._client.chat.completions.create(**req_kwargs)
                if not response.choices:
                    raise RuntimeError("empty_choices")
                choice = response.choices[0]
                msg = choice.message
                text = msg.content or ""
                finish_reason = getattr(choice, "finish_reason", None)
                if not text.strip():
                    reasoning_text = getattr(msg, "reasoning_content", None) or ""
                    if reasoning_text.strip() and extract_json(reasoning_text):
                        text = reasoning_text
                    elif finish_reason != "length" and attempt < min(self.max_retries, 2):
                        raise RuntimeError("empty_llm_content")
                usage = {}
                if response.usage:
                    usage = {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "cached_tokens": getattr(getattr(response.usage, "prompt_tokens_details", None), "cached_tokens", 0),
                        "completion_tokens": response.usage.completion_tokens,
                    }
                return ChatResult(
                    text=text,
                    usage=usage,
                    raw=response,
                )
            except Exception as e:
                last_error = e
                status_code = getattr(e, "status_code", None)
                if status_code in {400, 401, 402, 403, 404}:
                    raise
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 20.0) + random.uniform(0.3, 1.5))
        raise last_error

    def chat_json(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        """Send chat request and parse JSON from response."""
        result = self.chat(messages, **kwargs)
        return extract_json(result.text)


def extract_json(text: str) -> Dict[str, Any]:
    """Extract JSON object from LLM response text, supporting nested dicts and <think> tags."""
    if not text:
        return {}
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    # Try direct parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # Try extracting from fenced code blocks
    for match in re.finditer(r"```(?:json)?\s*\n?(.*?)\n?```", cleaned, re.DOTALL):
        try:
            parsed = json.loads(match.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    # Balanced-brace scan using JSONDecoder.raw_decode (supports arbitrarily nested JSON)
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = cleaned.find("{", pos)
        if idx < 0:
            break
        try:
            parsed, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        pos = idx + 1
    return {}


class MockLLMClient:
    """Deterministic mock LLM for offline testing."""

    def __init__(self, af_sequence: Optional[List[str]] = None):
        self._call_count = 0
        self._af_sequence = af_sequence or ["EI", "UCB", "TS", "LogEI", "PI", "MES", "KG"]

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> ChatResult:
        self._call_count += 1
        content = messages[-1].get("content", "") if messages else ""
        lower = content.lower()

        if "RUN_CONFIGURATION" in content:
            match = re.search(r"REQUESTED_CONFIG=(\{.*\})", content)
            text = match.group(1) if match else "{}"
        elif "acquisition function" in lower or "select" in lower and "af" in lower:
            af = self._af_sequence[self._call_count % len(self._af_sequence)]
            text = json.dumps({"af": af, "reasoning": "Mock selection"})
        elif "rerank" in lower or ("candidate" in lower and "pick" in lower):
            text = json.dumps({"pick": 1, "reasoning": "Mock reranking"})
        elif "decide whether to explore" in lower or "explore a new topology" in lower:
            text = json.dumps(
                {
                    "explore": 1,
                    "sketch": {
                        "parent_type_id": "SR-LDMOS",
                        "topology_name": "double RESURF LDMOS",
                        "operations": [
                            {
                                "operator": "add_resurf_region",
                                "name": "p_top",
                                "settings": {
                                    "polarity": "p",
                                    "placement": "surface_above_drift",
                                    "junction_to": "n_drift",
                                },
                                "parameter_changes": [
                                    {
                                        "action": "add",
                                        "name": "p_top_dose_cm2",
                                        "bounds": [1.0e11, 5.0e12],
                                        "unit": "cm^-2",
                                    }
                                ],
                            }
                        ],
                        "rationale": "Add a coupled depletion region.",
                        "defects_addressed": ["surface-field imbalance"],
                    },
                    "reasoning": "Mock D2",
                }
            )
        elif "estimate" in lower and "potential" in lower and "archive" in lower:
            text = json.dumps({"estimates": {"0": 12.0}, "reasoning": "Mock D1"})
        elif "specification" in lower or "design specification" in lower:
            text = "Design document: Optimize LDMOS for target voltage class."
        else:
            text = json.dumps({"response": "mock"})

        return ChatResult(text=text, usage={"prompt_tokens": 100, "completion_tokens": 50})

    def chat_json(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        result = self.chat(messages, **kwargs)
        return extract_json(result.text)

"""Persistent audit wrapper for specification and BO-policy LLM calls."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Callable, Dict, List, Mapping

from .client import ChatResult, extract_json


class AuditedLLMClient:
    """Expose the existing LLM client API while saving request/response evidence."""

    def __init__(
        self,
        client: Any,
        audit_path: Path,
        *,
        actor: str = "llm",
        on_audit: Callable[[Dict[str, Any]], None] | None = None,
        context_provider: Callable[[], Mapping[str, Any]] | None = None,
    ):
        self.client = client
        self.model = getattr(client, "model", type(client).__name__)
        self.audit_path = audit_path
        self.actor = actor
        self.on_audit = on_audit
        self.context_provider = context_provider
        self.call_count = 0
        self._write_lock = Lock()
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)

    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> ChatResult:
        result, _ = self._call(messages, kwargs, parse_json=False)
        return result

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        _, parsed = self._call(messages, kwargs, parse_json=True)
        return parsed

    def _call(
        self,
        messages: List[Dict[str, str]],
        kwargs: Dict[str, Any],
        *,
        parse_json: bool,
    ) -> tuple[ChatResult, Dict[str, Any]]:
        self.call_count += 1
        started_at = datetime.now(timezone.utc).isoformat()
        start = perf_counter()
        try:
            result = self.client.chat(messages, **kwargs)
            parsed = extract_json(result.text) if parse_json else {}
            record = {
                "call_index": self.call_count,
                "actor": self.actor,
                "timestamp": started_at,
                "decision": self._decision_name(messages),
                "model": self.model,
                "request": {
                    "messages": messages,
                    "options": kwargs,
                },
                "response": {
                    "text": result.text,
                    "parsed_json": parsed if parse_json else None,
                    "raw": self._jsonable(result.raw),
                },
                "usage": result.usage,
                "latency_ms": round((perf_counter() - start) * 1000, 3),
                "status": "ok",
                "fallback_used": bool(parse_json and not parsed),
            }
        except Exception as error:
            record = {
                "call_index": self.call_count,
                "actor": self.actor,
                "timestamp": started_at,
                "decision": self._decision_name(messages),
                "model": self.model,
                "request": {
                    "messages": messages,
                    "options": kwargs,
                },
                "response": None,
                "usage": {},
                "latency_ms": round((perf_counter() - start) * 1000, 3),
                "status": "error",
                "fallback_used": True,
                "error": f"{type(error).__name__}:{error}",
            }
            self._attach_context(record)
            self._append(record)
            raise
        self._attach_context(record)
        self._append(record)
        return result, parsed

    def _attach_context(self, record: Dict[str, Any]) -> None:
        if self.context_provider is None:
            return
        record["context"] = dict(self.context_provider())

    def _append(self, record: Dict[str, Any]) -> None:
        with self._write_lock:
            with self.audit_path.open("a", encoding="utf-8") as audit_file:
                audit_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.on_audit is not None:
            self.on_audit(record)

    @staticmethod
    def _decision_name(messages: List[Dict[str, str]]) -> str:
        prompt = messages[-1].get("content", "") if messages else ""
        lowered = prompt.lower()
        if "PROJECT_SPECIFICATION" in prompt:
            return "project_specification"
        if "RUN_CONFIGURATION" in prompt:
            return "run_configuration"
        if prompt.startswith("D2_TOPOLOGY_PROPOSAL"):
            return "D2_topology_proposal"
        if prompt.startswith("D1_POTENTIAL_ESTIMATION"):
            return "D1_potential_estimation"
        if "current_shortlist" in prompt and "acquisition function" in lowered:
            return "A1_A2_merged"
        if "action a1" in lowered or (
            "acquisition function" in lowered and "select" in lowered
        ):
            return "A1_acquisition_selection"
        if "action a2" in lowered or (
            "rerank" in lowered and "candidate" in lowered
        ):
            return "A2_candidate_reranking"
        return "llm_call"

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if value is None:
            return None
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))

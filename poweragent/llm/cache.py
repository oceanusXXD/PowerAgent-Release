"""Local response cache shared by the two actors in a sequential run."""

import json
from copy import deepcopy
from time import perf_counter

from .client import extract_json


class CacheMiss(RuntimeError):
    """An offline run must stop before using a fallback decision."""


class CachedLLM:
    def __init__(self, client, audit_path, cache_path, *, actor, replay,
                 on_audit, context_provider, runtime):
        self.client = client
        self.actor = actor
        self.replay = replay
        self.runtime = runtime
        self.audit_path = audit_path
        self.path = cache_path
        self.on_audit = on_audit
        self.context = context_provider
        self.rows = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["actor"] == actor and row["status"] == "ok":
                        self.rows.append(row)

    def chat_json(self, messages, **options):
        request = {"runtime": self.runtime, "messages": messages, "options": options}
        for row in self.rows:
            if row["request"] == request:
                self._record(row, hit=True)
                return deepcopy(row["parsed_json"])
        if self.replay:
            raise CacheMiss(f"No exact match for {self.actor} {self.context()} in {self.path}")

        start = perf_counter()
        try:
            result = self.client.chat(messages, **options)
        except Exception as error:
            self._record({"status": "error", "error": type(error).__name__}, hit=False)
            raise
        parsed = extract_json(result.text)
        row = {
            "actor": self.actor, "context": self.context(), "request": request,
            "text": result.text, "parsed_json": deepcopy(parsed),
            "usage": result.usage, "service_tier": getattr(result.raw, "service_tier", None),
            "latency_ms": round((perf_counter() - start) * 1000, 3),
            "status": "ok" if parsed else "invalid_json",
        }
        # Retain invalid replies for inspection, but never reuse them.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if parsed:
            self.rows.append(row)
        self._record(row, hit=False)
        return parsed

    def _record(self, row, *, hit):
        audit = {
            "actor": self.actor, "context": self.context(), "cache_hit": hit,
            "status": row["status"], "service_tier": row.get("service_tier"),
            "usage": {} if hit else row.get("usage", {}),
            "latency_ms": 0 if hit else row.get("latency_ms", 0),
            "error": row.get("error"),
        }
        with self.audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(audit, ensure_ascii=False) + "\n")
        self.on_audit(audit)

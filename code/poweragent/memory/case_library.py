"""Case library: historical task reports with tag-based Jaccard retrieval."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List


class CaseLibrary:
    """Persistent case library for cross-run knowledge reuse."""

    def __init__(self, storage_path: str = "var/memory/case_library.json"):
        self.storage_path = storage_path
        self._cases: List[Dict[str, Any]] = []
        self._load()

    def _load(self):
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r") as f:
                    self._cases = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._cases = []

    def _save(self):
        os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
        with open(self.storage_path, "w") as f:
            json.dump(self._cases, f, indent=2)

    def store(self, report: Dict[str, Any]):
        """Store a task report. Deduplicates by task_id if present."""
        task_id = report.get("task_id")
        if task_id:
            self._cases = [c for c in self._cases if c.get("task_id") != task_id]
        self._cases.append(report)
        self._save()

    def retrieve(self, tags: List[str], top_k: int = 2) -> List[Dict[str, Any]]:
        """Retrieve most similar cases by Jaccard similarity on tags."""
        if not tags or not self._cases:
            return []

        query_set = set(t.lower() for t in tags)
        scored = []
        for case in self._cases:
            case_tags = set(t.lower() for t in case.get("tags", []))
            if not case_tags:
                continue
            jaccard = len(query_set & case_tags) / len(query_set | case_tags)
            scored.append((jaccard, case))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [case for _, case in scored[:top_k] if _ > 0]

    @property
    def size(self) -> int:
        return len(self._cases)

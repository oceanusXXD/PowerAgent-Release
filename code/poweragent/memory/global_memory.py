"""Global memory: combines skill library and case library for cross-run knowledge."""

from __future__ import annotations

from typing import Any, Dict, List

from .case_library import CaseLibrary
from .skill_library import SkillLibrary


class GlobalMemory:
    """Two-layer global memory: static skills + persistent cases."""

    def __init__(self, case_library_path: str = "var/memory/case_library.json"):
        self.skills = SkillLibrary()
        self.cases = CaseLibrary(case_library_path)

    def get_skill_context(self, keys: List[str]) -> str:
        return self.skills.get_multiple(keys)

    def retrieve_similar_cases(self, tags: List[str], top_k: int = 2) -> List[Dict[str, Any]]:
        return self.cases.retrieve(tags, top_k)

    def store_report(self, report: Dict[str, Any]):
        self.cases.store(report)

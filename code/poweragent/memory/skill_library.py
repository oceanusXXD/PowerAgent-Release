"""Load agent knowledge from checked-in skill directories."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List


DEFAULT_SKILL_ROOT = Path(__file__).resolve().parents[2] / "skills"
COMPATIBILITY_ALIASES = {
    "resurf": "ldmos-topology",
    "fom": "ldmos-topology",
    "ldmos_physics": "ldmos-topology",
    "tcad_flow": "sentaurus",
    "sentaurus_tcad": "sentaurus",
}


class SkillLibrary:
    """Expose the same files used by the CLI as prompt knowledge."""

    def __init__(self, skill_root: Path | None = None):
        self.skill_root = (skill_root or DEFAULT_SKILL_ROOT).resolve()
        self._skills: Dict[str, str] = {}
        if self.skill_root.is_dir():
            for path in sorted(self.skill_root.glob("*/SKILL.md")):
                self._skills[path.parent.name] = path.read_text(encoding="utf-8")

    def get(self, key: str) -> str:
        canonical = COMPATIBILITY_ALIASES.get(key, key)
        return self._skills.get(canonical, "")

    def get_multiple(self, keys: List[str]) -> str:
        parts = []
        seen = set()
        for key in keys:
            canonical = COMPATIBILITY_ALIASES.get(key, key)
            if canonical in seen:
                continue
            content = self.get(canonical)
            if content:
                parts.append(f"### {canonical.upper()}\n{content}")
                seen.add(canonical)
        return "\n\n".join(parts)

    def available_keys(self) -> List[str]:
        return list(self._skills)

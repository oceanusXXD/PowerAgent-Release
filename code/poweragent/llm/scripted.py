"""Deterministic LLM fixture for the auditable topology-loop smoke run."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from .client import ChatResult


class ScriptedDevelopmentLLM:
    """Exercise the complete agent/PLMABO control path without network calls.

    This client is a development fixture, not a paper baseline.  D2 proposes two
    valid drift-length changes and then one further proposal so that the third
    probe is stopped by D3 at the five-evaluation reserve boundary.
    """

    def __init__(self, *, actor: str):
        self.actor = actor
        self.model = f"scripted-{actor}"
        self._d2_calls = 0

    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> ChatResult:
        del kwargs
        prompt = messages[-1].get("content", "") if messages else ""
        lowered = prompt.lower()

        if prompt.startswith("D2_TOPOLOGY_PROPOSAL"):
            lengths = (6.2, 7.4, 8.6)
            length = lengths[min(self._d2_calls, len(lengths) - 1)]
            self._d2_calls += 1
            text = json.dumps(
                {
                    "explore": 1,
                    "sketch": {
                        "parent_type_id": (
                            "SR-LDMOS"
                            if self._d2_calls == 1
                            else f"SR-LDMOS-Ld{length - 1.2:.1f}um"
                        ),
                        "topology_name": f"LDMOS with {length:.1f} um drift region",
                        "operations": [
                            {
                                "operator": "resize_drift_region",
                                "name": "set_drift_length",
                                "settings": {"drift_length_um": length},
                                "parameter_changes": [],
                            }
                        ],
                        "rationale": (
                            "Exercise one physically distinct development "
                            "topology under the remaining budget."
                        ),
                        "defects_addressed": [
                            "observed surface-field imbalance",
                            "limited observed FOM progress",
                        ],
                    },
                    "reasoning": "Scripted EXPLORE decision for path coverage.",
                }
            )
        elif prompt.startswith("D1_POTENTIAL_ESTIMATION"):
            payload = self._archive_payload(prompt)
            estimates = {}
            for index, record in enumerate(payload.get("records", [])):
                observed = record.get("f_best")
                estimates[str(index)] = float(observed or 0.0)
            text = json.dumps(
                {
                    "estimates": estimates,
                    "reasoning": (
                        "Development fixture uses each current feasible best as "
                        "a conservative all-remaining-budget final-BO forecast."
                    ),
                }
            )
        elif "PROJECT_SPECIFICATION" in prompt or "design specification" in lowered:
            text = (
                "Development specification: maximize feasible FOM with PLMABO. "
                "Treat quantized drift length as a topology factor, keep it out "
                "of the BO vector, and preserve the final-refinement reserve."
            )
        elif "action a1" in lowered or (
            "acquisition function" in lowered and "select" in lowered
        ):
            text = json.dumps(
                {
                    "af": "UCB",
                    "reasoning": "Deterministic exploratory AF for path coverage.",
                }
            )
        elif "action a2" in lowered or (
            "candidate" in lowered and ("rerank" in lowered or "pick" in lowered)
        ):
            text = json.dumps(
                {
                    "pick": 1,
                    "reasoning": "Keep the original BO rank in the fixture.",
                }
            )
        else:
            text = json.dumps({"response": "scripted"})

        return ChatResult(
            text=text,
            usage={"prompt_tokens": 0, "completion_tokens": 0},
        )

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return json.loads(self.chat(messages, **kwargs).text)

    @staticmethod
    def _archive_payload(prompt: str) -> Dict[str, Any]:
        for line in prompt.splitlines():
            if line.startswith("ARCHIVE_JSON="):
                return json.loads(line.removeprefix("ARCHIVE_JSON="))
        return {"records": []}

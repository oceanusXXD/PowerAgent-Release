"""Phase 1: WriteSpecification - generates design document and parameter space."""

from __future__ import annotations

import logging
from typing import Optional

from ..llm.client import LLMClient, MockLLMClient
from ..llm.prompts import RESURF_KNOWLEDGE, SPECIFICATION_PROMPT_TEMPLATE
from ..memory.global_memory import GlobalMemory
from ..simulator.interface import Constraints, Topology

logger = logging.getLogger(__name__)


class SpecificationWriter:
    """Phase 1: Write design specification for the baseline topology."""

    def __init__(self, llm: LLMClient | MockLLMClient,
                 memory: Optional[GlobalMemory] = None):
        self.llm = llm
        self.memory = memory

    def write(self, topology: Topology, constraints: Constraints) -> str:
        """Generate design specification document.

        Returns the design document text (for logging/memory purposes).
        The actual parameter space is already defined by the topology.
        """
        domain_knowledge = RESURF_KNOWLEDGE
        case_context = ""
        if self.memory:
            domain_knowledge = self.memory.get_skill_context(
                ["resurf", "fom", "ldmos_physics"]
            )
            cases = self.memory.retrieve_similar_cases(
                [topology.type_id, topology.voltage_class]
            )
            if cases:
                case_context = "\n".join(
                    f"- {c['summary']}" for c in cases[:2]
                )

        bv_min = constraints.bv_min

        prompt = SPECIFICATION_PROMPT_TEMPLATE.format(
            topology_type=topology.type_id,
            voltage_class=topology.voltage_class,
            bv_min=bv_min,
            domain_knowledge=domain_knowledge,
            case_context=case_context or "No prior cases available.",
        )
        messages = [{"role": "user", "content": prompt}]

        try:
            result = self.llm.chat(messages)
            logger.info(f"Specification written for {topology.type_id} @ {topology.voltage_class}")
            return result.text
        except Exception as e:
            logger.warning(f"Specification LLM failed ({e}), using default")
            return (
                f"Design specification for {topology.type_id} at {topology.voltage_class}.\n"
                f"Objective: Maximize FOM = BV^2/Rsp subject to BV >= {bv_min}V.\n"
                f"Strategy: Optimize RESURF charge balance in drift region."
            )

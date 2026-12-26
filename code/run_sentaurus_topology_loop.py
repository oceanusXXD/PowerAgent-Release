"""Prepare or execute the paper-aligned Sentaurus D1--D3 topology loop."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
from typing import Sequence

from poweragent.declarative.sentaurus_ldmos import (
    BASELINE_PARAMETER_BOUNDS,
    SENTAURUS_RELEASE,
)
from poweragent.llm.runtime_config import build_real_llm, load_llm_config
from poweragent.llm.scripted import ScriptedDevelopmentLLM
from poweragent.simulator.sentaurus_adapter import BASELINE_TYPE_ID, SentaurusTCAD
from poweragent.topology_loop import run_topology_loop


VOLTAGE_BV_MIN = {
    "12V": 12.0,
    "48V": 48.0,
    "120V": 120.0,
    "200V": 200.0,
}
CODE_ROOT = Path(__file__).resolve().parent
DEFAULT_ENV_FILE = CODE_ROOT / ".env"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PowerAgent topology loop with a declarative Sentaurus backend"
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--total-budget", type=int, default=150)
    parser.add_argument("--n-brief", type=int, default=30)
    parser.add_argument("--n-full-min", type=int, default=30)
    parser.add_argument("--n-init", type=int, default=5)
    parser.add_argument(
        "--voltage-class",
        default="120V",
        choices=tuple(VOLTAGE_BV_MIN),
    )
    parser.add_argument("--bv-min", type=float, default=None)
    parser.add_argument("--pool-size", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--model", default=None)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--sentaurus-python", default=None)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument(
        "--work-root",
        type=Path,
        default=CODE_ROOT / "var" / "sentaurus",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use scripted decisions; this does not replace Sentaurus results.",
    )
    return parser.parse_args(argv)


def _paper_context(args: argparse.Namespace) -> dict[str, object]:
    return {
        "simulator": f"Sentaurus {SENTAURUS_RELEASE}",
        "baseline": {
            "label": "T1",
            "device": "single-RESURF silicon LDMOS",
            "RESURF_type": "single",
            "field_plate": "none",
            "field_oxide": "STI",
            "parameter_count": 7,
        },
        "topology_axes": {
            "RESURF": [
                "single",
                "double",
                "triple",
                "segmented double",
                "segmented triple",
            ],
            "field_plate": [
                "none",
                "floating polysilicon",
                "grounded metal",
                "floating metal",
            ],
            "field_oxide": ["none", "LOCOS", "STI", "sloped field oxide"],
            "candidate_pool": False,
        },
        "topology_factor": None,
        "bo_parameters": list(BASELINE_PARAMETER_BOUNDS),
        "budget": {
            "N_max": args.total_budget,
            "n_brief": args.n_brief,
            "n_full_min": args.n_full_min,
            "brief_initialization": f"{args.n_init} LHS",
            "brief_plmabo": f"{args.n_brief - args.n_init} sequential BO evaluations",
            "final_refinement": "all remaining evaluations",
        },
    }


def _prepare_only(args: argparse.Namespace, output_dir: Path) -> int:
    backend = SentaurusTCAD(
        args.work_root,
        sentaurus_python=args.sentaurus_python,
        timeout_seconds=args.timeout,
        execute=False,
        bv_min=args.bv_min,
    )
    topology = backend.get_topology(BASELINE_TYPE_ID, args.voltage_class)
    midpoint = {
        name: (float(lower) + float(upper)) / 2.0
        for name, (lower, upper) in topology.param_bounds.items()
    }
    backend.root = output_dir
    prepared = backend.prepare_evaluation(topology, midpoint)
    payload = {
        "ok": True,
        "executed": False,
        "release": prepared["release"],
        "topology": topology.to_dict(),
        "parameters": midpoint,
        "evaluation_root": str(prepared["evaluation_root"]),
        "project_dir": str(prepared["project_dir"]),
        "artifacts": [str(path) for path in prepared["artifacts"]],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    expected_bv = VOLTAGE_BV_MIN[args.voltage_class]
    if args.bv_min is None:
        args.bv_min = expected_bv
    elif args.bv_min != expected_bv:
        raise SystemExit(
            f"bv_min must equal {expected_bv} for voltage class {args.voltage_class}"
        )
    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        mode = "execute" if args.execute else "prepare"
        output_dir = CODE_ROOT / "var" / "sentaurus_topology_loop" / f"{mode}-{timestamp}"
    output_dir = output_dir.expanduser().resolve()

    if not args.execute:
        return _prepare_only(args, output_dir)

    if args.deterministic:
        agent_llm = ScriptedDevelopmentLLM(actor="outer-agent")
        bo_llm = ScriptedDevelopmentLLM(actor="bo-policy")
        runtime = {
            "provider": "scripted",
            "model": agent_llm.model,
            "purpose": "deterministic agent decisions with real Sentaurus evaluation",
        }
    else:
        llm_config = load_llm_config(
            args.env_file,
            provider=args.provider,
            model=args.model,
        )
        agent_llm = build_real_llm(llm_config)
        bo_llm = build_real_llm(llm_config)
        runtime = {
            "provider": llm_config.provider,
            "model": llm_config.model,
            "purpose": "paper-aligned Sentaurus topology optimization",
        }

    backend_factory = partial(
        SentaurusTCAD,
        sentaurus_python=args.sentaurus_python,
        timeout_seconds=args.timeout,
        execute=True,
    )
    summary = run_topology_loop(
        simulator_root=args.work_root,
        output_dir=output_dir,
        agent_llm=agent_llm,
        bo_llm=bo_llm,
        total_budget=args.total_budget,
        n_brief=args.n_brief,
        n_full_min=args.n_full_min,
        n_init=args.n_init,
        voltage_class=args.voltage_class,
        bv_min=args.bv_min,
        seed=args.seed,
        pool_size=args.pool_size,
        top_k=args.top_k,
        llm_runtime=runtime,
        simulator_factory=backend_factory,
        simulator_name="Sentaurus",
        baseline_type_id=BASELINE_TYPE_ID,
        project_context_override=_paper_context(args),
        topology_knowledge_paths=(
            CODE_ROOT / "skills" / "ldmos-topology" / "SKILL.md",
            CODE_ROOT / "skills" / "sentaurus" / "SKILL.md",
        ),
        paper_evidence=True,
        execution_entry=Path(__file__).resolve(),
        simulator_source=(
            CODE_ROOT / "poweragent" / "simulator" / "sentaurus_adapter.py"
        ),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

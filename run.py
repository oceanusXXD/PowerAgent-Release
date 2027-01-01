"""Run one PowerAgent v2.1 benchmark, reusing matching model outputs."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from poweragent.domains.simulators import BENCHMARK_SUITE_REGISTRY
from poweragent.llm.client import LLMClient
from poweragent.topology_loop import run_domain_topology_loop


def main():
    domains = {name[:4]: name for name in BENCHMARK_SUITE_REGISTRY}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=domains)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--replay", action="store_true", help="Require exact cache hits, never call the API")
    args = parser.parse_args()
    name = domains[args.task]
    run = Path(args.task) / f"seed_{args.seed}"
    output = args.output / run
    if output.exists() and any(output.iterdir()):
        parser.error(f"Choose a new --output directory to preserve {output}")

    base_url = os.getenv("POWERAGENT_BASE_URL", "https://api.openai.com/v1")
    model = os.getenv("POWERAGENT_MODEL", "gpt-6.1-terra")
    settings = dict(model=model, temperature=0.0, max_tokens=16384,
                    reasoning_effort="xhigh", service_tier="fast")
    endpoint = urlsplit(base_url)
    runtime = dict(**settings, provider="openai", host=endpoint.hostname,
                   port=endpoint.port, domain=name, seed=args.seed, budget=args.budget)
    client = None
    if not args.replay:
        key = os.getenv("POWERAGENT_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            parser.error("Set POWERAGENT_API_KEY or use --replay")
        client = LLMClient(base_url=base_url, api_key=key, **settings)

    summary = run_domain_topology_loop(
        BENCHMARK_SUITE_REGISTRY[name](), output_dir=output,
        agent_llm=client, bo_llm=client, llm_runtime=runtime,
        total_budget=args.budget, n_brief=min(30, args.budget), seed=args.seed,
        cache_path=args.cache / run / "responses.jsonl", replay=args.replay,
    )
    print(output / "run_summary.json")
    print(json.dumps({k: summary[k] for k in
                      ("ok", "evals_used", "feasible_evals", "global_best_fom", "llm_usage")}))
    if not summary["ok"]:
        raise SystemExit(summary["invalid_reason"])


if __name__ == "__main__":
    main()

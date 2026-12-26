"""Single-job launcher for PowerAgent-v2.1 (PLMABO-v2.1) A/B validation."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    spec_in = json.loads(sys.argv[1])
    suite_root = Path(spec_in.get("suite_root", "/content/suite_v6_unified"))
    sys.path.insert(0, str(suite_root / "code" / "scripts"))
    sys.path.insert(0, str(suite_root / "code"))
    sys.path.insert(0, str(suite_root / "code" / "optimization"))
    sys.path.insert(0, "/content")

    import v2_patch
    v2_patch.install_v2_patch()
    import run_experiment_suite as res  # noqa: E402

    override = dict(res.PANEL_METHODS["poweragent_plmabo"])
    job = res.JobSpec(
        domain_id=spec_in["domain_id"],
        method_name="poweragent_plmabo_v21",
        seed=int(spec_in.get("seed", 42)),
        output_root=Path(spec_in["output_root"]),
        budget=int(spec_in.get("budget", 150)),
        n_brief=int(spec_in.get("n_brief", 30)),
        n_full_min=int(spec_in.get("n_full_min", 30)),
        n_init=int(spec_in.get("n_init", 5)),
        pool_size=256,
        top_k=6,
        llm_interval=int(spec_in.get("llm_interval", 3)),
        merge_a1_a2=True,
        provider="openai",
        model="gpt-6.1-terra",
        reasoning_effort="xhigh",
        bo_model=None,
        bo_reasoning_effort=None,
        temperature=0.0,
        skip_existing=True,
        override_spec=override,
        subdir_prefix="main",
    )
    summary = res._run_one_job(job)
    summary["v21_patch"] = True
    sp = job.output_root / "main" / job.domain_id / job.method_name / f"seed_{job.seed}" / "run_summary.json"
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    res._report_job(job, summary)
    if not summary.get("ok"):
        raise RuntimeError(f"v21_not_ok:{spec_in['domain_id']}:{summary.get('invalid_reason')}")


if __name__ == "__main__":
    main()

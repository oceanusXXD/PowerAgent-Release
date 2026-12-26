"""Offline unit test for PowerAgent-v2 (PLMABO-v2) patch — 0 API cost."""
from __future__ import annotations

import json
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parent / "code"
sys.path.insert(0, str(_CODE))
sys.path.insert(0, str(_CODE / "optimization"))
sys.path.insert(0, str(_HERE))

from poweragent.domains.base import DomainAdapter, DomainSpec, make_domain_topology
from poweragent.llm.client import ChatResult
from poweragent.simulator.interface import SimResult, Topology
import v2_patch


class MockV2LLM:
    def __init__(self):
        self.calls = 0
        self.d2_calls = 0
        self.hybrid_calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        sys_t = messages[0].get("content", "")
        usr_t = messages[-1].get("content", "")
        if "Hybrid-A2" in sys_t:
            self.hybrid_calls += 1
            v = round(0.05 + 0.03 * (self.hybrid_calls % 10), 3)
            dp = {"x1": v, "x2": 0.1, "x3": round(1.0 - v, 3)}
            return ChatResult(json.dumps({"af": "EI", "pick": 1, "reasoning": "mock hybrid", "direct_params": dp}), {"prompt_tokens": 50, "completion_tokens": 20})
        if '"estimates"' in usr_t:
            return ChatResult(json.dumps({"estimates": {"0": 1.0, "1": 0.2}, "reasoning": "mock D1"}), {"prompt_tokens": 50, "completion_tokens": 20})
        if '"explore"' in usr_t or '"sketch"' in usr_t:
            self.d2_calls += 1
            if self.d2_calls == 1:
                return ChatResult(json.dumps({
                    "explore": 1,
                    "sketch": {
                        "parent_type_id": "t1_base",
                        "topology_name": "t2_expanded",
                        "operations": [{
                            "operator": "add_extra",
                            "name": "extra_stage",
                            "settings": {"enabled": True},
                            "parameter_changes": [
                                {"action": "add", "name": f"z{k}", "bounds": [0.0, 1.0], "unit": "u"} for k in range(1, 7)
                            ],
                        }],
                        "rationale": "expand dims",
                        "defects_addressed": ["dim"],
                    },
                    "reasoning": "mock D2",
                }), {"prompt_tokens": 50, "completion_tokens": 20})
            return ChatResult(json.dumps({"explore": 0, "reasoning": "stop D2"}), {"prompt_tokens": 50, "completion_tokens": 20})
        return ChatResult(json.dumps({"af": "EI", "pick": 1, "reasoning": "ok"}), {"prompt_tokens": 50, "completion_tokens": 20})

    def chat_json(self, messages, **kwargs):
        return json.loads(self.chat(messages, **kwargs).text)


class SynthDomain(DomainAdapter):
    def __init__(self):
        super().__init__()
        self.spec = DomainSpec(
            name="synth_v2_test",
            objective_name="score",
            objective_direction="maximize",
            domain_knowledge="Synthetic test.",
            diagnostic_description="d",
            operators=("add_extra",),
        )

    def operator_templates(self):
        return {
            "add_extra": {
                "name": "extra_stage",
                "settings": {"enabled": True},
                "parameter_changes": [{"action": "add", "name": f"z{k}", "bounds": [0.0, 1.0], "unit": "u"} for k in range(1, 7)],
            }
        }

    def constraints_dict(self):
        return {"domain": self.spec.name}

    def constraint_margins(self, diag):
        return {"m": 0.5 if diag.get("ok") else -0.5}

    def candidate_topologies(self):
        t1 = make_domain_topology(
            name="T1", type_id="t1_base", domain_name=self.spec.name,
            param_bounds={f"x{k}": (0.0, 1.0) for k in range(1, 5)},
            param_units={f"x{k}": "u" for k in range(1, 5)},
            structure_spec={"parent_type_id": None, "operations": []},
        )
        return [t1, t1]

    def evaluate(self, topology: Topology, params):
        has_extra = len(topology.param_names) > 4
        if not has_extra:
            # Flat plateau near 1.0 -> should trigger early T1 stagnation stop!
            score = 1.0 - 0.001 * sum(float(params[k]) ** 2 for k in topology.param_names)
            feas = True
        else:
            # Narrow feasible region (<55%) + higher ceiling (3.0) -> triggers low_fr_sharpened & T2 win!
            score = 3.0 - sum((float(params.get(f"z{k}", 0.5)) - 0.2) ** 2 for k in range(1, 7))
            feas = (float(params.get("z1", 0.5)) < 0.18 and float(params.get("z2", 0.5)) < 0.45)
        return SimResult(params=dict(params), fom=score, bv=0.0, rsp=0.0, efield_peak=0.0, efield_profile=[], feasible=feas, diagnostics={"ok": feas})


v2_patch.install_v2_patch()
from poweragent.topology_loop import run_domain_topology_loop

with tempfile.TemporaryDirectory() as td:
    llm = MockV2LLM()
    res = run_domain_topology_loop(
        SynthDomain(),
        agent_llm=llm,
        bo_llm=llm,
        output_dir=Path(td),
        total_budget=150,
        n_brief=30,
        n_full_min=30,
        n_init=5,
        pool_size=64,
        top_k=4,
        llm_interval=3,
        merge_a1_a2=True,
        inner_policy="plmabo",
        seed=42,
    )
    ev = [json.loads(l) for l in (Path(td) / "evaluations.jsonl").read_text("utf-8").splitlines() if l.strip()]
    t1_n = sum(1 for e in ev if e.get("topology_label") == "T1")
    t2_n = sum(1 for e in ev if e.get("topology_label") == "T2")
    bd = [json.loads(l) for l in (Path(td) / "bo_decision_log.jsonl").read_text("utf-8").splitlines() if l.strip()]
    direct_cnt = sum(1 for d in bd if d.get("hybrid_direct"))
    sharp_cnt = sum(1 for d in bd if d.get("low_fr_sharpened"))
    print("OK:", res["ok"], "reason:", res["invalid_reason"])
    print(f"evals_used={res['evals_used']} T1_n={t1_n} T2_n={t2_n} feas={res['feasible_evals']} calls={res['llm_usage']['calls']}")
    print(f"winner={res['global_best_label']} fom={res['global_best_fom']:.4f} topos={res['topologies_simulated']} dims={res['topology_dims']}")
    print(f"d2_calls={llm.d2_calls} hybrid_calls={llm.hybrid_calls} hybrid_direct_hits={direct_cnt} low_fr_sharpened_steps={sharp_cnt}")
    assert res["ok"] is True, res["invalid_reason"]
    assert res["evals_used"] == 150
    assert res["llm_usage"]["calls"] <= 60, f"too many llm calls: {res['llm_usage']['calls']}"
    assert t1_n < 30, f"expected early T1 stop (<30), got {t1_n}"
    assert res["global_best_label"] == "T2", f"expected T2 win via 2nd-chance sprint, got {res['global_best_label']}"
    assert direct_cnt >= 1, "expected Hybrid-A2 direct_params hit"
    assert sharp_cnt >= 1, "expected low_fr_sharpened to trigger on T2"
    # Verify log-space warping roundtrip on wide-ratio bounds [1e-4, 1e-1]
    import numpy as np
    lo, hi = np.array([1e-4, 0.0]), np.array([1e-1, 10.0])
    x_mid = v2_patch._from_warped_unit(np.array([0.5, 0.5]), lo, hi)
    assert abs(x_mid[0] - (1e-4 * 1e-1) ** 0.5) < 1e-6, f"bad log warp: {x_mid}"
    assert abs(x_mid[1] - 5.0) < 1e-6, f"bad lin warp: {x_mid}"
    print("LOG_WARP_OK:", x_mid)
    print("ALL_V21_UNIT_TESTS_PASS")

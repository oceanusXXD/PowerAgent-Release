"""D3-A & D3-B: JAHS-Bench-201 joint NAS+HPO official surrogate benchmark (NeurIPS 2022).

Tasks:
  - D3-A: cifar10
  - D3-B: colorectal_histology

Wraps the official `jahs_bench` package without fabricating results when unavailable.
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ...simulator.interface import SimResult, Topology
from ..base import DomainAdapter, DomainSpec, make_domain_topology


_JAHS_OPS: Dict[str, Dict[str, Any]] = {
    "upgrade_edge_conv3x3": {
        "name": "edge_conv3x3",
        "settings": {"op": "ReLUConvBN3x3"},
        "parameter_changes": [
            {"action": "add", "name": "edge_3x3_selector", "bounds": [0.0, 5.0], "unit": "edge_idx"},
            {"action": "add", "name": "conv3x3_bias_scale", "bounds": [0.0, 1.0], "unit": "ratio"},
        ],
    },
    "upgrade_edge_conv1x1": {
        "name": "edge_conv1x1",
        "settings": {"op": "ReLUConvBN1x1"},
        "parameter_changes": [
            {"action": "add", "name": "edge_1x1_selector", "bounds": [0.0, 5.0], "unit": "edge_idx"},
        ],
    },
    "add_skip_residual_path": {
        "name": "edge_skip",
        "settings": {"op": "SkipConnect"},
        "parameter_changes": [
            {"action": "add", "name": "skip_edge_selector", "bounds": [0.0, 5.0], "unit": "edge_idx"},
        ],
    },
    "scale_cell_width_depth": {
        "name": "scale_wd",
        "settings": {"scale": "width_depth"},
        "parameter_changes": [
            {"action": "add", "name": "width_level", "bounds": [0.0, 2.0], "unit": "level"},
            {"action": "add", "name": "depth_level", "bounds": [0.0, 2.0], "unit": "level"},
        ],
    },
    "enable_swish_and_augment": {
        "name": "swish_trivial_aug",
        "settings": {"activation": "Mish", "trivial_augment": True},
        "parameter_changes": [
            {"action": "add", "name": "res_level", "bounds": [0.0, 2.0], "unit": "level"},
            {"action": "add", "name": "aug_toggle", "bounds": [0.0, 1.0], "unit": "flag"},
        ],
    },
}


class JAHSBench201Domain(DomainAdapter):
    """D3-A (cifar10) & D3-B (colorectal_histology) JAHS-Bench-201 NAS+HPO adapter."""

    METRICS = ("valid-acc", "latency", "size_MB", "FLOPS")
    _BENCH_CACHE: Dict[tuple[str, Path], Any] = {}

    def __init__(
        self,
        task: str = "cifar10",
        max_latency_ms: float | None = None,
        max_size_mb: float | None = None,
        epoch: int = 200,
    ) -> None:
        super().__init__()
        if task not in {"cifar10", "colorectal_histology"}:
            raise ValueError(f"unsupported_jahs_task:{task}")
        self.task = task
        self.epoch = int(epoch)
        self.max_latency_ms = float(max_latency_ms if max_latency_ms is not None else (2.0 if task == "cifar10" else 3.0))
        self.max_size_mb = float(max_size_mb if max_size_mb is not None else (0.35 if task == "cifar10" else 0.35))
        self.spec = DomainSpec(
            name=f"jahs_{'cifar10' if task == 'cifar10' else 'colorectal'}",
            objective_name="Constrained Validation Accuracy (%) at target epoch",
            objective_direction="maximize",
            domain_knowledge=(
                f"JAHS-Bench-201 joint neural architecture and hyperparameter search on {task}. "
                "Starting from a lightweight avgpool/skip cell under hard latency and size limits, "
                "upgrading key cell edges to 3x3/1x1 convolutions, scaling width/depth, and tuning "
                "continuous training hyperparameters jointly unlock higher validation accuracy."
            ),
            diagnostic_description="valid_acc (%), latency_ms, size_mb, flops_M, constraint margins.",
            operators=tuple(_JAHS_OPS.keys()),
        )

    @classmethod
    def data_root(cls) -> Path:
        return Path(os.getenv("POWERAGENT_JAHS_DIR", "jahs_bench_data")).resolve()

    @classmethod
    def check_environment(cls, task="cifar10") -> Dict[str, Any]:
        has_jahs = importlib.util.find_spec("jahs_bench") is not None
        folder = cls.data_root() / "assembled_surrogates" / task
        missing = [name for name in cls.METRICS if not (folder / name / "model.pkl.gz").is_file()]
        return {
            "domain": "jahs_bench_201",
            "ready": has_jahs and not missing,
            "missing_metrics": missing,
            "has_jahs_bench": has_jahs,
            "install_hint": "pip install jahs-bench && python -m jahs_bench.download --target surrogates",
        }

    def operator_templates(self) -> Mapping[str, Mapping[str, Any]]:
        return _JAHS_OPS

    def constraints_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.spec.name,
            "task": self.task,
            "max_latency_ms": self.max_latency_ms,
            "max_size_mb": self.max_size_mb,
            "epoch": self.epoch,
        }

    def constraint_margins(self, diagnostics: Mapping[str, Any]) -> Dict[str, float]:
        if diagnostics.get("solver_failed"):
            return {"latency": -1.0, "size": -1.0}
        lat_m = float(diagnostics.get("latency_margin_ms", float("-inf")))
        sz_m = float(diagnostics.get("size_margin_mb", float("-inf")))
        if not (math.isfinite(lat_m) and math.isfinite(sz_m)):
            return {"latency": -1.0, "size": -1.0}
        return {
            "latency": lat_m / max(self.max_latency_ms, 0.1),
            "size": sz_m / max(self.max_size_mb, 0.05),
        }

    def _get_benchmark(self) -> Any:
        key = (self.task, self.data_root())
        if key not in self._BENCH_CACHE:
            import jahs_bench

            self._BENCH_CACHE[key] = jahs_bench.Benchmark(
                task=self.task, kind="surrogate", download=False,
                save_dir=key[1], metrics=self.METRICS,
            )
        return self._BENCH_CACHE[key]

    def candidate_topologies(self) -> List[Topology]:
        t1 = make_domain_topology(
            name="T1_LightCell_W4_N1",
            type_id=f"jahs_{self.task}_light_base",
            domain_name=self.spec.name,
            param_bounds={
                "log10_lr": (-3.0, -0.5),
                "log10_wd": (-5.0, -2.0),
                "epoch_frac": (0.25, 1.0),
                "res_frac": (0.0, 1.0),
                "op_perturb_a": (0.0, 1.0),
                "op_perturb_b": (0.0, 1.0),
            },
            param_units={
                "log10_lr": "log10", "log10_wd": "log10", "epoch_frac": "ratio",
                "res_frac": "ratio", "op_perturb_a": "ratio", "op_perturb_b": "ratio",
            },
            structure_spec={"parent_type_id": None, "operations": []},
        )
        oracle_ops = [
            {"operator": "upgrade_edge_conv3x3", **_JAHS_OPS["upgrade_edge_conv3x3"]},
            {"operator": "scale_cell_width_depth", **_JAHS_OPS["scale_cell_width_depth"]},
            {"operator": "enable_swish_and_augment", **_JAHS_OPS["enable_swish_and_augment"]},
        ]
        oracle_bounds = dict(t1.param_bounds)
        oracle_units = dict(t1.param_units)
        for op in oracle_ops:
            for ch in op["parameter_changes"]:
                oracle_bounds[ch["name"]] = tuple(ch["bounds"])
                oracle_units[ch["name"]] = ch["unit"]
        oracle = make_domain_topology(
            name="Oracle_Conv3x3_Scaled_Mish",
            type_id=f"jahs_{self.task}_oracle",
            domain_name=self.spec.name,
            param_bounds=oracle_bounds,
            param_units=oracle_units,
            structure_spec={"parent_type_id": t1.type_id, "operations": oracle_ops},
        )
        return [t1, oracle]

    def sample_random_valid_sketch(
        self, parent: Topology, rng: np.random.Generator, explored_signatures: Sequence[str] = ()
    ) -> Optional[Dict[str, Any]]:
        del explored_signatures
        used_ops = {op.get("operator") for op in (parent.structure_spec or {}).get("operations", [])}
        available = [op for op in _JAHS_OPS if op not in used_ops]
        if not available:
            return None
        op_name = str(rng.choice(available))
        tmpl = _JAHS_OPS[op_name]
        changes = [ch for ch in tmpl["parameter_changes"] if ch["name"] not in parent.param_bounds]
        if not changes:
            return None
        return {
            "parent_type_id": parent.type_id,
            "topology_name": f"{parent.type_id}_{op_name}",
            "operations": [
                {
                    "operator": op_name,
                    "name": tmpl["name"],
                    "settings": dict(tmpl["settings"]),
                    "parameter_changes": changes,
                }
            ],
            "rationale": f"Random valid operator ablation: {op_name}.",
            "defects_addressed": ["ablation_random_operator"],
        }

    def _decode_config(self, topology: Topology, params: Mapping[str, float]) -> Dict[str, Any]:
        ops = {op.get("operator") for op in (topology.structure_spec or {}).get("operations", [])}
        # JAHS-Bench-201 Op codes: 0=none, 1=skip_connect, 2=conv1x1, 3=conv3x3, 4=avg_pool_3x3
        edges = [4, 0, 1, 0, 4, 1]
        if "add_skip_residual_path" in ops:
            edges[int(max(0, min(5, round(params.get("skip_edge_selector", 1.0)))))] = 1
        if "upgrade_edge_conv1x1" in ops:
            edges[int(max(0, min(5, round(params.get("edge_1x1_selector", 3.0)))))] = 2
        if "upgrade_edge_conv3x3" in ops:
            idx = int(max(0, min(5, round(params.get("edge_3x3_selector", 0.0)))))
            edges[idx] = 3
            if float(params.get("conv3x3_bias_scale", 0.5)) >= 0.4:
                edges[(idx + 1) % 6] = 3
                edges[(idx + 3) % 6] = 2

        w_choices = [4, 8, 16]
        d_choices = [1, 3, 5]
        r_choices = [0.25, 0.5, 1.0]
        w = w_choices[int(max(0, min(2, round(params.get("width_level", 1.0)))))] if "scale_cell_width_depth" in ops else 4
        n = d_choices[int(max(0, min(2, round(params.get("depth_level", 1.0)))))] if "scale_cell_width_depth" in ops else 1
        if "enable_swish_and_augment" in ops:
            res = r_choices[int(max(0, min(2, round(params.get("res_level", 2.0)))))]
            act = "Mish"
            aug = bool(float(params.get("aug_toggle", 1.0)) >= 0.5)
        else:
            res = r_choices[int(max(0, min(2, round(params.get("res_frac", 0.5) * 2.0))))]
            act = "ReLU"
            aug = False

        return {
            "Optimizer": "SGD",
            "LearningRate": float(np.clip(10.0 ** float(params.get("log10_lr", -1.5)), 1e-3, 1.0)),
            "WeightDecay": float(np.clip(10.0 ** float(params.get("log10_wd", -3.5)), 1e-5, 1e-2)),
            "Activation": act,
            "TrivialAugment": aug,
            "Op1": int(edges[0]),
            "Op2": int(edges[1]),
            "Op3": int(edges[2]),
            "Op4": int(edges[3]),
            "Op5": int(edges[4]),
            "Op6": int(edges[5]),
            "N": int(n),
            "W": int(w),
            "Resolution": float(res),
        }

    def evaluate(self, topology: Topology, params: Mapping[str, float]) -> SimResult:
        env = self.check_environment(self.task)
        if not env["ready"]:
            raise RuntimeError(f"JAHS not ready for {self.spec.name}, missing metrics={env['missing_metrics']}. {env['install_hint']}")
        bench = self._get_benchmark()
        cfg = self._decode_config(topology, params)
        ep = int(max(1, min(self.epoch, round(self.epoch * float(params.get("epoch_frac", 1.0))))))
        try:
            res = bench(cfg, nepochs=ep)
            row = res[ep] if isinstance(res, dict) and ep in res else res
            acc, lat, size_mb, flops = (float(row[name]) for name in self.METRICS)
        except Exception as exc:
            return SimResult(
                params={k: float(v) for k, v in params.items()},
                bv=0.0, rsp=0.0, fom=-1e2, feasible=False,
                diagnostics={"solver_failed": True, "error": "solver_failed", "detail": str(exc)},
            )
        feasible = bool(math.isfinite(acc) and lat <= self.max_latency_ms and size_mb <= self.max_size_mb)
        return SimResult(
            params={k: float(v) for k, v in params.items()},
            bv=float(acc),
            rsp=float(lat),
            fom=float(acc),
            efield_profile=[round(acc, 3), round(lat, 3), round(size_mb, 3), round(flops, 2)],
            efield_peak=float(lat),
            feasible=feasible,
            diagnostics={
                "valid_acc": round(acc, 4),
                "latency_ms": round(lat, 4),
                "latency_margin_ms": round(self.max_latency_ms - lat, 4),
                "size_mb": round(size_mb, 4),
                "size_margin_mb": round(self.max_size_mb - size_mb, 4),
                "flops_M": round(flops, 3),
                "epochs": ep,
            },
        )


__all__ = ["JAHSBench201Domain"]

"""Identify the executable experiment and its inputs, without recording credentials."""
from __future__ import annotations

import hashlib
import json
import platform
from functools import lru_cache
from importlib import metadata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GP_TARGETS = "diagnostic-margin-cbo-v5.1"


def _digest(paths, root):
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        content = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                content.update(block)
        digest.update(content.digest())
    return digest.hexdigest()


@lru_cache(maxsize=1)
def source_id():
    sources = [Path(__file__).resolve(), ROOT / "scripts/run_experiment_suite.py"]
    sources.extend((ROOT / "optimization/LLM_BO").rglob("*.py"))
    sources.extend((ROOT / "poweragent").rglob("*.py"))
    return _digest(sources, ROOT)


def version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def provenance(domain_id, domain):
    family = domain_id[:2]
    packages = ["numpy", "scipy", "scikit-learn"]
    packages += {"D2": ["pandas", "lightgbm"], "D3": ["jahs-bench", "xgboost"],
                 "D4": ["mujoco"], "D5": ["pybamm", "casadi"]}.get(family, [])
    state = {"source": source_id(), "gp_targets": GP_TARGETS, "domain_id": domain_id,
             "python": platform.python_version(), "platform": platform.system(),
             "packages": {pkg: version(pkg) for pkg in packages}}
    if family == "D2":
        root = Path(domain.data_dir)
        files = [root / "train.csv"]
        if domain.task == "nomad2018":
            files.extend((root / "train").rglob("geometry.xyz"))
        state["data"] = _digest(files, root)
        state["max_samples"] = domain.max_samples
    elif family == "D3":
        root = domain.data_root() / "assembled_surrogates" / domain.task
        files = [f for name in domain.METRICS for f in (root / name).rglob("*") if f.is_file()]
        if any(not (root / name / "model.pkl.gz").is_file() for name in domain.METRICS):
            raise FileNotFoundError(f"Prepare JAHS surrogates before running: {root}")
        state["data"] = _digest(files, root)
    elif family == "D1" and (binary := domain.check_environment().get("ngspice_path")):
        exe = Path(binary)
        state["ngspice"] = _digest([exe], exe.parent)
    return state


def check_comparable(records):
    """Check across methods too, before computing reference means or paired tests."""
    sources = set()
    by_domain = {}
    for record in records:
        stamp = record.get("provenance") or {}
        domain = record.get("_domain_id")
        if stamp and (stamp.get("domain_id") != domain or not stamp.get("source")):
            raise ValueError(f"Invalid provenance for {domain}")
        sources.add((stamp.get("source"), stamp.get("gp_targets")))
        key = json.dumps(stamp, sort_keys=True)
        if len(sources) > 1 or by_domain.setdefault(domain, key) != key:
            raise ValueError(f"Mixed experiment versions or inputs at {domain}. Use separate output roots.")
    return next(iter(sources), (None, None))

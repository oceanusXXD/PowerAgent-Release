import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from optimization.LLM_BO.paper_optimizers import PaperOptimizer
from scripts import run_experiment_suite as suite
from scripts.suite_version import GP_TARGETS, provenance, source_id


def test_jahs_requests_only_required_metrics(monkeypatch, tmp_path):
    from poweragent.domains.simulators import JAHSBench201Domain

    def load(**kwargs):
        assert set(kwargs["metrics"]) == {"valid-acc", "latency", "size_MB", "FLOPS"}
        assert not kwargs["download"] and kwargs["save_dir"] == tmp_path
        return "ok"

    monkeypatch.setenv("POWERAGENT_JAHS_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "jahs_bench", SimpleNamespace(Benchmark=load))
    assert JAHSBench201Domain()._get_benchmark() == "ok"


def test_jahs_data_checks_per_task(monkeypatch, tmp_path):
    from poweragent.domains.simulators import JAHSBench201Domain as Adapter

    monkeypatch.setenv("POWERAGENT_JAHS_DIR", str(tmp_path))
    for name in Adapter.METRICS:
        folder = tmp_path / "assembled_surrogates/cifar10" / name
        folder.mkdir(parents=True)
        (folder / "model.pkl.gz").touch()
    assert not Adapter.check_environment("cifar10")["missing_metrics"]
    assert not Adapter.check_environment("colorectal_histology")["ready"]


def test_penalty_changes_training_targets_only():
    observations = [SimpleNamespace(fom=y, feasible=ok, diagnostics={})
                    for y, ok in [(0.08, False), (-0.023, True), (-0.039, True)]]
    y, best = PaperOptimizer._gp_targets(SimpleNamespace(observations=observations))
    assert best == -0.023 and y[0] < min(y[1:])
    np.testing.assert_array_equal(y[1:], [-0.023, -0.039])
    assert observations[0].fom == 0.08


def test_data_fingerprint_tracks_training_input(tmp_path):
    domain = SimpleNamespace(task="nomad2018", data_dir=tmp_path, max_samples=None)
    csv = tmp_path / "train.csv"
    csv.write_text("id\n1\n")
    a = provenance("D2-A", domain)
    csv.write_text("id\n2\n")
    b = provenance("D2-A", domain)
    geom = tmp_path / "train/2/geometry.xyz"
    geom.parent.mkdir(parents=True)
    geom.write_text("geometry")
    c = provenance("D2-A", domain)
    assert len({x["data"] for x in (a, b, c)}) == 3
    assert a["source"] == source_id() and a["gp_targets"] == GP_TARGETS


@pytest.mark.parametrize("change", ["legacy", "source", "gp_targets", "data"])
def test_no_cross_method_mixing(tmp_path, change):
    for method in ("baseline_std_bo", "oracle_std_bo"):
        folder = tmp_path / "main" / "D2-A" / method / "seed_42"
        folder.mkdir(parents=True)
        stamp = {"domain_id": "D2-A", "source": "s", "gp_targets": GP_TARGETS, "data": "d"}
        if method == "oracle_std_bo":
            if change == "legacy":
                stamp = {}
            else:
                stamp[change] = "other"
        record = {"ok": True, "evals_used": 150, "seed": 42, "provenance": stamp}
        (folder / "run_summary.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Mixed experiment"):
        suite.summarize_results(tmp_path, min_seeds=1)
    assert not (tmp_path / "summary_metrics.json").exists()


def test_cli_preserves_bundled_data_and_rejects_llm_in_cpu_mode(monkeypatch):
    for args in (["--mode", "summarize", "--output-root", str(suite.ROOT / "outputs/suite_10benchmarks")],
                 ["--mode", "run-cpu-only", "--methods", "poweragent_plmabo"]):
        monkeypatch.setattr(sys, "argv", ["suite", *args])
        with pytest.raises(SystemExit) as exc:
            suite.main()
        assert exc.value.code == 2


@pytest.mark.parametrize("name", ["run_summary.json", "evaluations.jsonl"])
def test_legacy_and_partial_runs_cannot_be_overwritten(tmp_path, name):
    domain = "D4-A_robogrammar_steps"
    job = suite.JobSpec(domain, "baseline_std_bo", 42, tmp_path, 150, 30, 30,
                        5, 256, 6, 1, False, "openai", None, None, None, None, 0, True)
    file = tmp_path / "main" / domain / job.method_name / "seed_42" / name
    file.parent.mkdir(parents=True)
    file.write_text("{}")
    with pytest.raises(ValueError, match="fresh --output-root"):
        suite._run_one_job(job)
    assert file.read_text() == "{}"

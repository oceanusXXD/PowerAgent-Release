"""Recompute 9-domain rankings, Gain%, and Friedman/Wilcoxon/Holm stats from results_summary/main_table_v51_vs_v21_s42.csv."""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean
from scipy.stats import friedmanchisquare, wilcoxon

CSV_PATH = Path(__file__).resolve().parent.parent / "results_summary" / "main_table_v51_vs_v21_s42.csv"


def main() -> None:
    scores: dict[str, dict[str, float]] = {}
    gains: dict[str, dict[str, float]] = {}
    doms = []
    with CSV_PATH.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d, m = r["domain"], r["method"]
            if d not in doms:
                doms.append(d)
            scores.setdefault(m, {})[d] = float(r["fom"])
            bref = float(r["baseline_ref"])
            gains.setdefault(m, {})[d] = (float(r["fom"]) - bref) / abs(bref) * 100.0

    all_v2 = [m for m in sorted(scores) if m != "poweragent_plmabo"]
    auto_v2 = [m for m in all_v2 if not m.startswith("oracle_")]

    print("=== ALL-15 MEAN RANK (with v2.1) ===")
    rows = []
    for m in all_v2:
        rks = [1 + sum(1 for o in all_v2 if o != m and scores[o][d] > scores[m][d]) for d in doms]
        rows.append((mean(rks), m, mean(gains[m][d] for d in doms), rks))
    for mr, m, mg, rks in sorted(rows):
        print(f"  {m:24s} avg_rk={mr:.2f} mean_gain={mg:+7.1f}% {rks}")

    fr_stat, fr_p = friedmanchisquare(*[
        [1 + sum(1 for o in auto_v2 if o != m and scores[o][d] > scores[m][d]) for d in doms]
        for m in auto_v2
    ])
    print(f"\nFriedman (AUTO-13, v2.1): chi2={fr_stat:.3f}, p={fr_p:.3e}")

    print("\n=== WILCOXON + HOLM (v2.1 vs 12 auto baselines, Gain%) ===")
    raw = []
    for m in auto_v2:
        if m == "poweragent_plmabo_v21":
            continue
        diffs = [gains["poweragent_plmabo_v21"][d] - gains[m][d] for d in doms]
        w = sum(x > 1e-9 for x in diffs)
        t = sum(abs(x) <= 1e-9 for x in diffs)
        l = sum(x < -1e-9 for x in diffs)
        nz = [x for x in diffs if abs(x) > 1e-9]
        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox") if nz else None
        raw.append((m, float(res.statistic) if res else 0.0, float(res.pvalue) if res else 1.0, w, t, l))
    raw_sorted = sorted(raw, key=lambda x: x[2])
    holm = {}
    rmax = 0.0
    for i, (m, st, p, w, t, l) in enumerate(raw_sorted):
        rmax = max(rmax, min(1.0, p * (len(raw_sorted) - i)))
        holm[m] = rmax
    for m, st, p, w, t, l in raw:
        print(f"  v2.1 vs {m:22s} W={st:4.1f} p={p:.4f} p_Holm={holm[m]:.4f} W/T/L={w}/{t}/{l}")


if __name__ == "__main__":
    main()

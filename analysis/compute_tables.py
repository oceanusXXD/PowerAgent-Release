"""Recompute both PowerAgent leaderboards from the published seed-42 results."""
import argparse
import csv
from math import inf, sqrt
from pathlib import Path
from statistics import mean

from scipy.stats import friedmanchisquare, studentized_range, wilcoxon

CSV_PATH = Path(__file__).resolve().parents[1] / "results_summary/main_table_v51_vs_v21_s42.csv"
V21 = "poweragent_plmabo_v21"
V51 = "poweragent_plmabo"


def compare(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    nonzero = [x for x in diffs if abs(x) > 1e-9]
    wins = sum(x > 0 for x in nonzero)
    wtl = f"{wins}/{len(diffs) - len(nonzero)}/{len(nonzero) - wins}"
    w, p = wilcoxon(nonzero, alternative="two-sided", method="exact") if nonzero else (0, 1)
    delta = mean((x > y) - (x < y) for x in a for y in b)
    return p, w, wtl, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-ranks", action="store_true", help="Update the four rank columns in the CSV")
    args = parser.parse_args()
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    domains = list(dict.fromkeys(r["domain"] for r in rows))
    methods = sorted({r["method"] for r in rows} - {V21, V51})
    scores = {(r["method"], r["domain"]): float(r["fom"]) for r in rows}
    base = {r["domain"]: float(r["baseline_ref"]) for r in rows}
    gains = {m: [(scores[m, d] - base[d]) / abs(base[d]) * 100 for d in domains]
             for m in methods + [V21, V51]}

    for version, target in [("v21", V21), ("v51", V51)]:
        all15 = methods + [target]
        auto13 = [m for m in all15 if not m.startswith("oracle_")]
        for board, group in [("all15", all15), ("auto13", auto13)]:
            print(f"\n=== {version} {board} | {' '.join(domains)} ===")
            ranks = {m: [1 + sum(scores[o, d] > scores[m, d] for o in group) for d in domains]
                     for m in group}
            for m in sorted(group, key=lambda m: mean(ranks[m])):
                print(f"{m:25} rank={mean(ranks[m]):5.2f} gain={mean(gains[m]):+6.1f}% {ranks[m]}")
            for row in rows:
                m = row["method"]
                row[f"rank_{board}_{version}"] = ranks[m][domains.index(row["domain"])] if m in group else ""

        # Friedman assigns midranks within each domain, including tied scores.
        chi2, p = friedmanchisquare(*[[scores[m, d] for d in domains] for m in auto13])
        k = len(auto13)
        cd = studentized_range.ppf(0.95, k, inf) * sqrt(k * (k + 1) / (12 * len(domains)))
        print(f"Friedman {version} auto13: chi2={chi2:.3f} p={p:.5g} Nemenyi CD={cd:.2f}")
        print(f"Wilcoxon + Holm ({version} vs 12 autonomous baselines, Gain%)")
        tests = sorted((*compare(gains[target], gains[m]), m) for m in auto13 if m != target)
        adjusted = 0.0
        significant = 0
        for i, (p, w, wtl, delta, m) in enumerate(tests):
            adjusted = max(adjusted, min(1.0, p * (len(tests) - i)))
            significant += int(adjusted < 0.05)
            print(f"{m:25} W={w:4.1f} p={p:.4f} p_Holm={adjusted:.4f} delta={delta:+.3f} W/T/L={wtl}")
        print(f"{version} Holm p<0.05: {significant}/{len(tests)}")

    print("\nv2.1 additional paired comparisons (outside Holm family)")
    for m in [V51, "oracle_std_bo", "oracle_plmabo"]:
        p, w, wtl, _ = compare(gains[V21], gains[m])
        print(f"{m:25} W={w:4.1f} p={p:.7f} W/T/L={wtl}")

    if args.write_ranks:
        fields = [key for key in rows[0] if not key.endswith("_in_own_ver")]
        with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()

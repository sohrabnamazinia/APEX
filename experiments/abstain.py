"""Can APEX tell a healthy workflow from a perturbed one, and decline to name a unit?

Reads the saved diagnoses of perturbed instances (eval_axebench.py) and of the unperturbed
workflow (eval_healthy.py) and reports two things:

  separation  the area under the ROC curve of the strongest failure evidence of an
              examination, max over units of -F(u), as a detector of a perturbed workflow.
              It needs no threshold.
  abstention  two ways of naming no unit. With `--threshold`, APEX names a unit only when
              the strongest failure evidence reaches a cut-off; the cut-off is the one with the
              best balanced accuracy on the development part and is reported on the rest.
              With `--closing`, the localizer is run with instructions that allow an empty
              answer (apex.select._ABSTAIN). Either way the report gives how often no unit is
              named on healthy workflows, how often a unit is still named on perturbed ones,
              and the top-1 accuracy there.

The development part (`--part dev`) is every fourth examination of each file and the test part
(`--part test`) is the others.

Usage:
    python -m experiments.abstain --perturbed outputs/experiments/main_final.json \\
        --healthy outputs/experiments/healthy_main.json --threshold --part test \\
        --out outputs/experiments/abstain_main.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apex.llm import METER, get_examiner_llm
from apex.select import judge_select, mark_unobserved_tools


def strongest_failure(diagnosis: dict) -> float:
    return max((-i["failure"] for i in mark_unobserved_tools(diagnosis).values()), default=0.0)


def auroc(positives: list, negatives: list) -> float:
    """Probability that a perturbed examination scores above a healthy one (ties count half)."""
    if not positives or not negatives:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def part_of(rows: list, part: str) -> list:
    rows = sorted(rows, key=lambda r: r["id"])
    if part == "dev":
        return rows[::4]
    if part == "test":
        return [r for k, r in enumerate(rows) if k % 4]
    return rows


def best_cutoff(positives: list, negatives: list) -> float:
    """The cut-off on the strongest failure evidence with the best balanced accuracy."""
    values = sorted(set(positives) | set(negatives))
    cuts = [(a + b) / 2 for a, b in zip(values, values[1:])] or values
    return max(cuts, key=lambda c: (sum(p >= c for p in positives) / max(1, len(positives))
                                    + sum(n < c for n in negatives) / max(1, len(negatives))))


def main(perturbed_path: str, healthy_path: str, closing: str, part: str, out_path: str,
         threshold: bool = False) -> None:
    all_perturbed = [r for r in json.load(open(perturbed_path))["results"] if "diagnosis" in r]
    all_healthy = json.load(open(healthy_path))["results"]
    perturbed, healthy = part_of(all_perturbed, part), part_of(all_healthy, part)
    pos = [strongest_failure(r["diagnosis"]) for r in perturbed]
    neg = [strongest_failure(r["diagnosis"]) for r in healthy]
    report = {"perturbed": perturbed_path, "healthy": healthy_path, "part": part,
              "n_perturbed": len(perturbed), "n_healthy": len(healthy),
              "auroc": auroc(pos, neg),
              "auroc_by_kind": {k: auroc([p for p, r in zip(pos, perturbed)
                                          if r["unit_kind"] == k], neg)
                                for k in sorted({r["unit_kind"] for r in perturbed})}}
    print(f"separation ({part}): AUROC {report['auroc']:.3f} over {len(pos)} perturbed and "
          f"{len(neg)} healthy examinations", flush=True)
    for k, v in report["auroc_by_kind"].items():
        print(f"  {k:>7}: {v:.3f}")

    if threshold:
        cut = best_cutoff([strongest_failure(r["diagnosis"]) for r in part_of(all_perturbed, "dev")],
                          [strongest_failure(r["diagnosis"]) for r in part_of(all_healthy, "dev")])
        named = [p >= cut for p in pos]
        hits = [n and r["predictions"]["apex"][:1] == [r["unit"]]
                for n, r in zip(named, perturbed)]
        report["threshold"] = {
            "cutoff": cut, "healthy_abstained": sum(n < cut for n in neg),
            "perturbed_named": sum(named), "perturbed_top1": sum(hits),
            "by_kind": {k: {"n": sum(r["unit_kind"] == k for r in perturbed),
                            "named": sum(n for n, r in zip(named, perturbed)
                                         if r["unit_kind"] == k),
                            "top1": sum(h for h, r in zip(hits, perturbed)
                                        if r["unit_kind"] == k)}
                        for k in sorted({r["unit_kind"] for r in perturbed})}}
        print(f"abstention (cut-off {cut:.3f} from the development part, {part}): no unit named "
              f"on {report['threshold']['healthy_abstained']}/{len(healthy)} healthy; a unit "
              f"named on {sum(named)}/{len(perturbed)} perturbed, top-1 {sum(hits)}/"
              f"{len(perturbed)}", flush=True)

    if closing:
        llm = get_examiner_llm()

        def select(r: dict) -> list:
            return judge_select(r["diagnosis"], llm, abstain=closing)["ranked"]

        with ThreadPoolExecutor(max_workers=16) as ex:
            ranked_p = list(ex.map(select, perturbed))
            ranked_h = list(ex.map(select, healthy))
        named = [bool(x) for x in ranked_p]
        hits = [x[:1] == [r["unit"]] for x, r in zip(ranked_p, perturbed)]
        report.update({
            "closing": closing,
            "healthy_abstained": sum(not x for x in ranked_h),
            "perturbed_named": sum(named),
            "perturbed_top1": sum(hits),
            "by_kind": {k: {"n": sum(r["unit_kind"] == k for r in perturbed),
                            "named": sum(n for n, r in zip(named, perturbed)
                                         if r["unit_kind"] == k),
                            "top1": sum(h for h, r in zip(hits, perturbed)
                                        if r["unit_kind"] == k)}
                        for k in sorted({r["unit_kind"] for r in perturbed})},
            "healthy_rows": [{"id": r["id"], "ranked": x} for r, x in zip(healthy, ranked_h)],
            "perturbed_rows": [{"id": r["id"], "unit": r["unit"], "unit_kind": r["unit_kind"],
                                "ranked": x} for r, x in zip(perturbed, ranked_p)],
            "usage": METER.snapshot()})
        print(f"abstention ({closing}, {part}): no unit named on "
              f"{report['healthy_abstained']}/{len(healthy)} healthy; a unit named on "
              f"{report['perturbed_named']}/{len(perturbed)} perturbed, top-1 "
              f"{report['perturbed_top1']}/{len(perturbed)}", flush=True)
    if out_path:
        json.dump(report, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--perturbed", required=True)
    ap.add_argument("--healthy", required=True)
    ap.add_argument("--closing", default="", help="plain | consistent | explained")
    ap.add_argument("--part", default="all", choices=("all", "dev", "test"))
    ap.add_argument("--threshold", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    main(a.perturbed, a.healthy, a.closing, a.part, a.out, a.threshold)

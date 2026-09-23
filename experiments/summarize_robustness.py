"""Localization accuracy across workflow topologies (appendix H).

Reads the per-arm evaluation files produced by robustness.py + eval_axebench.py (+ reselect,
so every arm is scored with the same final selector) and prints one row per topology.

Usage:
    python -m experiments.summarize_robustness mesh=outputs/experiments/rob_mesh_apex_final.json ...
"""
from __future__ import annotations

import json
import sys

from experiments.summarize_main import cost, wilson


def main(args: list) -> None:
    runs = dict(a.split("=", 1) for a in args)
    kinds = ("agent", "edge", "memory", "tool")
    out = {}
    print(f"{'topology':>10} {'n':>3} {'overall':>18} " + " ".join(f"{k:>8}" for k in kinds)
          + f" {'aspect':>7} {'probes':>7} {'$/inst':>7}")
    for label, path in runs.items():
        d = json.load(open(path))
        rows = d["results"]
        hit = [(r["unit_kind"], r["predictions"].get("apex", [])[:1] == [r["unit"]]) for r in rows]
        k, n = sum(h for _, h in hit), len(hit)
        lo, hi = wilson(k, n)
        per = {kd: [h for x, h in hit if x == kd] for kd in kinds}
        asp = [r["aspect_eval"]["match"] for r in rows if "aspect_eval" in r]
        probes = [r.get("n_probes") for r in rows if r.get("n_probes")]
        usd = cost(d.get("usage", {})) / n if n else 0.0
        out[label] = {"k": k, "n": n, "acc": k / n if n else 0, "ci95": [lo, hi],
                      "by_kind": {kd: (sum(v) / len(v) if v else None) for kd, v in per.items()},
                      "n_by_kind": {kd: len(v) for kd, v in per.items()},
                      "aspect_match": (sum(asp) / len(asp)) if asp else None,
                      "mean_probes": (sum(probes) / len(probes)) if probes else None,
                      "usd_per_instance": usd}
        print(f"{label:>10} {n:>3} {k/n*100:5.1f}% [{lo*100:4.1f},{hi*100:4.1f}] "
              + " ".join(f"{sum(v)/len(v)*100:7.1f}%" if v else f"{'-':>8}" for v in per.values())
              + f" {(sum(asp)/len(asp)*100 if asp else 0):6.1f}%"
              + f" {(sum(probes)/len(probes) if probes else 0):7.1f}"
              + f" {usd:7.3f}")
    json.dump(out, open("outputs/experiments/robustness_table.json", "w"), indent=1)
    print("saved -> outputs/experiments/robustness_table.json")


if __name__ == "__main__":
    main(sys.argv[1:])

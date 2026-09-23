"""Compare full APEX with its ablations on the same instances.

Full APEX is read from the main run (its diagnoses on the ablation subset), each ablation
from its own run; every condition is scored with the same final selector (reselect.py),
so the only difference between rows is the component the ablation removes.

Usage:
    python -m experiments.summarize_ablation full=outputs/experiments/main165_apex_final.json \
        flat=outputs/experiments/abl_flat_final.json single_round=... random=...
"""
from __future__ import annotations

import json
import sys

from experiments.summarize_main import cost, wilson


def main(args: list) -> None:
    runs = dict(a.split("=", 1) for a in args)
    subset = {i["id"] for i in json.load(open("outputs/axebench/axebench_abl45.json"))["instances"]}
    kinds = ("agent", "edge", "memory", "tool")
    print(f"ABLATION (n = {len(subset)} instances, same for every row)")
    print(f"{'condition':>14} {'overall':>18} " + " ".join(f"{k:>8}" for k in kinds)
          + f" {'aspect':>7} {'probes':>7}")
    out = {}
    for label, path in runs.items():
        d = json.load(open(path))
        rows = [r for r in d["results"] if r["id"] in subset]
        hit = [(r["unit_kind"], r["predictions"].get("apex", [])[:1] == [r["unit"]]) for r in rows]
        k, n = sum(h for _, h in hit), len(hit)
        lo, hi = wilson(k, n)
        per = {kd: [h for x, h in hit if x == kd] for kd in kinds}
        asp = [r["aspect_eval"]["match"] for r in rows if "aspect_eval" in r]
        probes = [r.get("n_probes") for r in rows if r.get("n_probes")]
        out[label] = {"k": k, "n": n, "acc": k / n if n else 0, "ci95": [lo, hi],
                      "by_kind": {kd: sum(v) / len(v) if v else None for kd, v in per.items()},
                      "aspect_match": sum(asp) / len(asp) if asp else None,
                      "mean_probes": sum(probes) / len(probes) if probes else None}
        print(f"{label:>14} {k/n*100:5.1f}% [{lo*100:4.1f},{hi*100:4.1f}] "
              + " ".join(f"{sum(v)/len(v)*100:7.1f}%" if v else f"{'-':>8}" for v in per.values())
              + f" {(sum(asp)/len(asp)*100 if asp else 0):6.1f}% "
              + f"{(sum(probes)/len(probes) if probes else 0):6.1f}")
    json.dump(out, open("outputs/experiments/ablation_table.json", "w"), indent=1)
    print("saved -> outputs/experiments/ablation_table.json")


if __name__ == "__main__":
    main(sys.argv[1:])

"""Merge the per-method evaluation runs into the main table, with confidence intervals and cost.

Each method family was run as its own process (so that each process's usage meter measures
that method alone); this joins them on instance id and reports:

  * top-1 localization accuracy, overall and per unit kind, with Wilson 95% intervals;
  * for each method, how often the unit it names is an agent and how often that agent is the
    perturbed unit (a method that can name only agents names one on every instance, so it is
    also wrong on every instance whose perturbed unit is not an agent);
  * aspect identification (match rate and mean match score) over correctly localized
    instances;
  * cost per diagnosed instance, from the metered token counts, and APEX's probe budget.

Usage:
    python -m experiments.summarize_main main=outputs/experiments/main_final.json \
        all_at_once=... step_by_step=... binary_search=... [--out table.json]
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict

# USD per 1M tokens (input, output), list prices at the time of the experiments.
PRICES = {"gpt-5-mini": (0.25, 2.00), "gpt-4o-mini": (0.15, 0.60)}


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cost(usage: dict) -> float:
    if "cost_usd" in usage:              # a run that metered its own cost
        return float(usage["cost_usd"])
    total = 0.0
    for model, u in usage.items():
        price = next((v for k, v in PRICES.items() if model.startswith(k)), (0, 0))
        total += u["prompt_tokens"] / 1e6 * price[0] + u["completion_tokens"] / 1e6 * price[1]
    return total


def main(args: list, out_path: str) -> None:
    runs = dict(a.split("=", 1) for a in args)
    rows: dict = {}
    method_cost: dict = {}
    n_inst: dict = {}
    for label, path in runs.items():
        d = json.load(open(path))
        n_inst[label] = len(d["results"])
        c = cost(d.get("usage", {}))
        if "methods" not in d:
            # A method run with its authors' code: one predicted agent per instance.
            d["methods"] = [d["method"]]
            for r in d["results"]:
                r["predictions"] = {d["method"]: [r["pred_agent"]] if r.get("pred_agent") else []}
        for m in d["methods"]:
            # random costs nothing; it rides along in the APEX process
            method_cost[m] = 0.0 if m == "random" else c / max(1, len(d["results"]))
        for r in d["results"]:
            row = rows.setdefault(r["id"], {"unit": r["unit"], "kind": r["unit_kind"],
                                            "pred": {}})
            row["pred"].update(r["predictions"])
            for k in ("aspect_eval", "n_probes", "n_rounds"):
                if k in r:
                    row[k] = r[k]

    # Score every method on the same instances: those every run covers.
    common = [i for i, r in rows.items() if all(m in r["pred"] for m in
              {m for rr in rows.values() for m in rr["pred"]})]
    rows = {i: rows[i] for i in common}

    methods = sorted({m for r in rows.values() for m in r["pred"]},
                     key=lambda m: (m not in ("apex", "apex_rule"), m))
    kinds = sorted({r["kind"] for r in rows.values()})
    not_agents = {r["unit"] for r in rows.values() if r["kind"] != "agent"}
    out = {"n": len(rows), "methods": {}}
    print(f"MAIN TABLE  (n = {len(rows)} instances)")
    print(f"{'method':>18} {'overall':>20} " + " ".join(f"{k:>9}" for k in kinds)
          + f" {'named agent correct':>20} {'$/inst':>8}")
    for m in methods:
        hits = [(r["kind"], bool(r["pred"].get(m)) and r["pred"][m][0] == r["unit"])
                for r in rows.values() if m in r["pred"]]
        k_, n_ = sum(h for _, h in hits), len(hits)
        lo, hi = wilson(k_, n_)
        per = {}
        for kind in kinds:
            kk = [h for kd, h in hits if kd == kind]
            per[kind] = (sum(kk), len(kk))
        named = [r for r in rows.values() if r["pred"].get(m)
                 and r["pred"][m][0] not in not_agents and "->" not in r["pred"][m][0]]
        right = sum(r["pred"][m][0] == r["unit"] for r in named)
        out["methods"][m] = {"acc": k_ / n_ if n_ else 0, "k": k_, "n": n_, "ci95": [lo, hi],
                             "agent_named": len(named), "agent_named_correct": right,
                             "by_kind": {k: {"k": a, "n": b, "acc": a / b if b else 0}
                                         for k, (a, b) in per.items()},
                             "usd_per_instance": method_cost.get(m)}
        print(f"{m:>18} {k_/n_*100:5.1f}% [{lo*100:4.1f},{hi*100:4.1f}] " +
              " ".join(f"{a/b*100:8.1f}%" if b else f"{'-':>9}" for a, b in per.values()) +
              f" {f'{right}/{len(named)}':>12} {right / max(1, len(named)) * 100:6.1f}%" +
              f" {method_cost.get(m) or 0:8.4f}")

    asp = [r["aspect_eval"] for r in rows.values() if "aspect_eval" in r]
    if asp:
        mr = sum(a["match"] for a in asp) / len(asp)
        ms = sum(a["score"] for a in asp) / len(asp)
        out["aspect"] = {"n": len(asp), "match_rate": mr, "mean_score": ms}
        print(f"\nASPECT (over {len(asp)} correctly localized): match rate {mr*100:.1f}%, "
              f"mean score {ms:.1f}/100")
    probes = [r["n_probes"] for r in rows.values() if r.get("n_probes")]
    if probes:
        out["apex_probes"] = {"mean": sum(probes) / len(probes), "max": max(probes)}
        print(f"APEX probes per instance: mean {sum(probes)/len(probes):.1f}, max {max(probes)}")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    table = "outputs/experiments/main_table.json"
    if "--out" in argv:
        table = argv[argv.index("--out") + 1]
        del argv[argv.index("--out"):argv.index("--out") + 2]
    main(argv, table)

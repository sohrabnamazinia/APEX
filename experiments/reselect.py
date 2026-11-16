"""Re-apply the final selector to saved APEX diagnoses.

Selection reads only the per-unit diagnosis that the examination produced, so it can be
re-run offline without re-executing anything. This applies one selector uniformly to every
instance of an evaluation file, and recomputes the aspect evaluation for the instances the
new selection localizes correctly.

With `--changed-only`, an instance keeps its saved selection when the selector would be
shown exactly what it was shown before, and only the others are selected again. This is how
a change to the diagnosis that the selector reads (apex.select.mark_unobserved_tools) is
applied to a finished run without resampling the instances it does not touch.

Usage:
    python -m experiments.reselect outputs/experiments/main.json
    python -m experiments.reselect outputs/experiments/main_final.json --changed-only \\
        --out outputs/experiments/main_final2.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apex.llm import METER, get_examiner_llm
from apex.select import judge_select, mark_unobserved_tools, rule_select
from experiments.aspects import diagnosed_assertion, score_aspect, weakest_assertion


def main(path: str, out: str = "", changed_only: bool = False) -> None:
    d = json.load(open(path))
    bench = json.load(open(d["benchmark"])) if os.path.exists(d.get("benchmark", "")) else None
    aspects = {i["id"]: i.get("aspect") for i in bench["instances"]} if bench else {}
    users: dict = {}                     # tool -> the agents permitted to use it
    for agent in (bench["instances"][0]["workflow"]["agents"] if bench else []):
        for tool in agent.get("tools", []):
            users.setdefault(tool, []).append(agent["id"])
    llm = get_examiner_llm()

    def one(r: dict) -> dict:
        if "diagnosis" not in r:
            return r
        if users and "apex_rule" in r["predictions"]:
            # The arithmetic selector is deterministic, so it is simply recomputed.
            r["predictions"]["apex_rule"] = rule_select(r["diagnosis"], users)["ranked"]
        if changed_only and mark_unobserved_tools(r["diagnosis"]) == r["diagnosis"]:
            return r
        ranked = judge_select(r["diagnosis"], llm)["ranked"]
        r["predictions"]["apex"] = ranked
        r.pop("aspect_eval", None)
        aspect = aspects.get(r["id"])
        if aspect and ranked[:1] == [r["unit"]]:
            a = weakest_assertion(r["diagnosis"], r["unit"])
            if a:
                r["aspect_eval"] = {**score_aspect(aspect, diagnosed_assertion(r["diagnosis"],
                                                                         r["unit"]), llm),
                                    "assertion": a}
        return r

    with ThreadPoolExecutor(max_workers=16) as ex:
        d["results"] = list(ex.map(one, d["results"]))
    d["reselected"] = True
    d["reselect_usage"] = METER.snapshot()
    out = out or path.replace(".json", "_final.json")
    json.dump(d, open(out, "w"), indent=1)
    scored = [r for r in d["results"] if "diagnosis" in r]
    hits = sum(r["predictions"]["apex"][:1] == [r["unit"]] for r in scored)
    print(f"apex top-1: {hits}/{len(scored)}  -> {out}")
    for kind in sorted({r["unit_kind"] for r in scored}):
        rows = [r for r in scored if r["unit_kind"] == kind]
        print(f"  {kind:>7}: {sum(r['predictions']['apex'][:1] == [r['unit']] for r in rows)}"
              f"/{len(rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out", default="")
    ap.add_argument("--changed-only", action="store_true")
    a = ap.parse_args()
    main(a.path, a.out, a.changed_only)

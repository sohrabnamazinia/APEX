"""Re-apply the final selector to saved APEX diagnoses.

Selection reads only the per-unit diagnosis that the examination produced, so it can be
re-run offline without re-executing anything. This applies one selector uniformly to every
instance of an evaluation file, and recomputes the aspect evaluation for the instances the
new selection localizes correctly.

Usage:
    python -m experiments.reselect outputs/experiments/main.json
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apex.llm import METER, get_examiner_llm
from apex.select import judge_select
from experiments.aspects import diagnosed_assertion, score_aspect, weakest_assertion


def main(path: str) -> None:
    d = json.load(open(path))
    bench = json.load(open(d["benchmark"])) if os.path.exists(d["benchmark"]) else None
    aspects = {i["id"]: i.get("aspect") for i in bench["instances"]} if bench else {}
    llm = get_examiner_llm()

    def one(r: dict) -> dict:
        if "diagnosis" not in r:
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
    out = path.replace(".json", "_final.json")
    json.dump(d, open(out, "w"), indent=1)
    hits = sum(r["predictions"]["apex"][:1] == [r["unit"]] for r in d["results"] if "diagnosis" in r)
    print(f"apex top-1: {hits}/{len(d['results'])}  -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])

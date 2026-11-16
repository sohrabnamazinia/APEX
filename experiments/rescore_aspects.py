"""Recompute the aspect evaluation of a finished run, leaving every prediction untouched.

Only the instances whose weak unit was localized correctly are scored, as in the main
evaluation. With `--missing-only`, an instance that already has an aspect evaluation keeps it
and only the correctly localized instances without one are scored.

Usage:
    python -m experiments.rescore_aspects outputs/experiments/main_final.json \
        --bench data/axebench.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apex.llm import get_examiner_llm
from experiments.aspects import diagnosed_assertion, score_aspect, weakest_assertion


def main(path: str, bench_path: str, out_path: str, missing_only: bool = False) -> None:
    d = json.load(open(path))
    aspects = {i["id"]: i.get("aspect") for i in json.load(open(bench_path))["instances"]}
    llm = get_examiner_llm()

    def one(r: dict) -> dict:
        if missing_only and "aspect_eval" in r:
            return r
        r.pop("aspect_eval", None)
        aspect = aspects.get(r["id"])
        if "diagnosis" in r and aspect and r["predictions"].get("apex", [])[:1] == [r["unit"]]:
            flagged = diagnosed_assertion(r["diagnosis"], r["unit"])
            if flagged:
                r["aspect_eval"] = {**score_aspect(aspect, flagged, llm),
                                    "assertion": weakest_assertion(r["diagnosis"], r["unit"])}
        return r

    with ThreadPoolExecutor(max_workers=16) as ex:
        d["results"] = list(ex.map(one, d["results"]))
    scored = [r["aspect_eval"] for r in d["results"] if "aspect_eval" in r]
    m = sum(a["match"] for a in scored)
    print(f"aspect match: {m}/{len(scored)} = {100 * m / max(1, len(scored)):.1f}%")
    json.dump(d, open(out_path, "w"), indent=1)
    print(f"  saved -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--missing-only", action="store_true")
    a = ap.parse_args()
    main(a.path, a.bench, a.out or a.path.replace(".json", "_aspects.json"), a.missing_only)

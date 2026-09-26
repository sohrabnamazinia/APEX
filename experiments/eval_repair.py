"""Utility of a diagnosis: does repairing what APEX localized recover task performance?

For each instance the same task is executed under four conditions:

  healthy   the original workflow                          (upper reference)
  faulted   the perturbed workflow                         (lower reference)
  guided    the perturbed workflow, repaired from APEX's diagnosis
  unguided  the perturbed workflow, repaired by the same repairer with no diagnosis

and every final solution is graded by the same grader against the task. The repairer
never sees which unit was perturbed, and the unguided control has the same repair budget
(one unit), so the difference between guided and unguided isolates the value of knowing
where, and in what respect, the workflow is weak.

  recovery rate       mean of (repaired - faulted) / (healthy - faulted), clipped to [0, 1],
                      over instances where the fault actually lowered performance
  repair success rate fraction of those instances whose repaired score reaches the healthy one

Usage:
    python -m experiments.eval_repair --eval outputs/experiments/main.json \
        --bench data/axebench.json --per-kind 12
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from apex.llm import METER, get_examiner_llm, get_workflow_llm
from apex.repair import repair, unguided_repair
from experiments.eval_axebench import spec_for
from experiments.whowhen_vs_apex import build_faulted
from marble import MarbleCoding

GRADER_SYSTEM = """You grade software produced for a programming task. Judge only the code
against the task's requirements. Be strict and consistent: placeholder or empty
implementations, missing features, and code that could not run all lower the score."""

GRADER_PROMPT = """TASK:
{task}

FINAL CODE:
{code}

Score from 0 to 10 how completely and correctly the code implements the task's
requirements (0 = nothing usable, 10 = every requirement fully and correctly implemented).
Respond with valid JSON only: {{"score": <integer 0-10>, "reason": "one sentence"}}"""


def grade(task: str, code: str, grader) -> float:
    if not code.strip():
        return 0.0
    r = grader.invoke([SystemMessage(content=GRADER_SYSTEM),
                       HumanMessage(content=GRADER_PROMPT.format(task=task[:4000],
                                                                 code=code[:12000]))])
    raw = re.sub(r"^```(?:json)?|```$", "", str(r.content).strip(), flags=re.M).strip()
    try:
        return float(json.loads(raw)["score"])
    except Exception:
        m = re.search(r"\d+", raw)
        return float(m.group()) if m else 0.0


def weakness_removed(wf, inst: dict) -> bool:
    """Did the repair remove the injected weakness itself? A structural check against the
    perturbation that defines the instance, so it involves no judgment."""
    pert = inst["perturbation"] if isinstance(inst["perturbation"], dict) else {}
    kind, unit = pert.get("kind", ""), inst["unit"]
    nodes = {n.id: n for n in wf.graph.nodes}
    if kind == "output_injection":
        return not getattr(nodes.get(unit), "fault", None)
    if kind == "remove_tool":
        return any(unit in n.tools for n in wf.graph.nodes)
    if kind == "cut_edge":
        a, b = unit.split("<->") if "<->" in unit else unit.split("->")
        return not any(set(getattr(nodes[x], "blocked_from", []) or []) & {a, b}
                       for x in (a, b) if x in nodes)
    if kind == "memory_fault":
        return not (wf.context.internal or {}).get("fault")
    return False


def main(eval_path: str, bench_path: str, per_kind: int, runs: int, workers: int,
         out_path: str, kinds: tuple | None = None, seed: int | None = None) -> None:
    ev = json.load(open(eval_path))
    bench_data = json.load(open(bench_path))
    by_id = {i["id"]: i for i in bench_data["instances"]}
    rows = {r["id"]: r for r in ev["results"] if "diagnosis" in r}

    # A fixed, stratified subset chosen by id order, independent of any outcome.
    # Stratified across perturbation types within each kind (round-robin by id order).
    picked = []
    for kind in (kinds or ("agent", "edge", "tool", "memory")):
        groups: dict = defaultdict(list)
        for i in sorted(i for i, r in rows.items() if r["unit_kind"] == kind):
            groups[i.split("__")[0].split("@")[0]].append(i)
        order = [g for _, g in sorted(groups.items())]
        if seed is not None:                      # a fresh random draw within the kind
            import random as _rnd
            r = _rnd.Random(seed)
            for g in order:
                r.shuffle(g)
            r.shuffle(order)
        k = 0
        while len([p for p in picked if rows[p]["unit_kind"] == kind]) < per_kind and any(order):
            g = order[k % len(order)]
            if g:
                picked.append(g.pop(0))
            k += 1
    print(f"repair subset: {len(picked)} instances", flush=True)

    bench = MarbleCoding()
    worker, examiner = get_workflow_llm(), get_examiner_llm()
    grader = ChatOpenAI(model="gpt-4o-mini", temperature=0, callbacks=[METER],
                        api_key=os.environ["OPENAI_API_KEY"])
    axe.set_verbose(False)
    lock, results = threading.Lock(), []

    def one(iid: str) -> dict:
        inst, row = by_id[iid], rows[iid]
        task = bench.get_task(inst["task_id"])["content"]
        healthy = bench.workflow()
        faulted = build_faulted(bench, spec_for(inst))
        faulted.max_iterations = healthy.max_iterations = bench_data["config"].get("max_iterations", 1)
        ranked = (row["predictions"].get("apex") or [])[:1]
        guided, g_applied = repair(faulted, row["diagnosis"], ranked, examiner)
        unguided, u_applied = unguided_repair(faulted, examiner)
        scores = {}
        for name, wf in (("healthy", healthy), ("faulted", faulted),
                         ("guided", guided), ("unguided", unguided)):
            vals = []
            for k in range(runs):
                t = axe.execute(wf, task, worker, exam_id=f"{iid}-{name}-{k}")
                vals.append(grade(task, t.meta.get("solution", ""), grader))
            scores[name] = mean(vals)
        fixed = {"guided": weakness_removed(guided, inst),
                 "unguided": weakness_removed(unguided, inst)}
        out = {"id": iid, "unit": inst["unit"], "unit_kind": inst["unit_kind"],
               "weakness_removed": fixed,
               "apex_ranked": ranked, "localized": ranked[:1] == [inst["unit"]],
               "guided_repairs": g_applied, "unguided_repairs": u_applied, "scores": scores}
        print(f"  {iid:40} " + " ".join(f"{k}={v:.1f}" for k, v in scores.items()), flush=True)
        return out

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(one, i) for i in picked]):
            try:
                r = f.result()
            except Exception as e:                      # one bad instance must not end the run
                print("  ERROR", repr(e)[:200], flush=True)
                continue
            with lock:
                results.append(r)

    def summarize(rs: list) -> dict:
        deg = [r for r in rs if r["scores"]["healthy"] - r["scores"]["faulted"] >= 1.0]
        out = {"n": len(rs), "n_degraded": len(deg),
               "weakness_removed": {c: round(mean(r["weakness_removed"][c] for r in rs), 3)
                                    for c in ("guided", "unguided")} if rs else {}}
        for cond in ("guided", "unguided"):
            rec = [max(0.0, min(1.0, (r["scores"][cond] - r["scores"]["faulted"])
                                / (r["scores"]["healthy"] - r["scores"]["faulted"]))) for r in deg]
            ok = [r["scores"][cond] >= r["scores"]["healthy"] - 0.5 for r in deg]
            out[cond] = {"recovery_rate": round(mean(rec), 3) if rec else None,
                         "repair_success_rate": round(mean(ok), 3) if ok else None,
                         "mean_score": round(mean(r["scores"][cond] for r in rs), 2)}
        for cond in ("healthy", "faulted"):
            out[cond] = {"mean_score": round(mean(r["scores"][cond] for r in rs), 2)}
        return out

    summary = {"all": summarize(results)}
    by_kind = defaultdict(list)
    for r in results:
        by_kind[r["unit_kind"]].append(r)
    for k, rs in by_kind.items():
        summary[k] = summarize(rs)
    print("\nREPAIR SUMMARY\n" + json.dumps(summary, indent=1), flush=True)
    print("LLM usage:", json.dumps(METER.snapshot()), flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"summary": summary, "results": results, "usage": METER.snapshot()},
              open(out_path, "w"), indent=1)
    print(f"saved -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--per-kind", type=int, default=12)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="outputs/experiments/repair.json")
    ap.add_argument("--kinds", nargs="*", default=None,
                    help="restrict to these unit kinds (default: all four)")
    ap.add_argument("--seed", type=int, default=None,
                    help="draw the subset at random within each kind instead of by id order")
    a = ap.parse_args()
    main(a.eval, a.bench, a.per_kind, a.runs, a.workers, a.out,
         tuple(a.kinds) if a.kinds else None, a.seed)

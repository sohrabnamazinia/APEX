"""Multi-fault comparison: Who&When vs. APEX on the faulted MARBLE coding workflow.

Protocol
--------
1. Build ONE rubric from the healthy workflow; run APEX on the healthy workflow with it
   -> baseline unit scores c0(u).
2. Keep only fault targets that look HEALTHY at baseline. A unit already scored as failing
   cannot show a further drop, so faulting it tests nothing.
3. For each kept fault (ground truth = the faulted unit):
   - Who&When (passive): run the faulted team on k tasks -> trajectories -> attribute each
     to an agent via all-at-once / step-by-step / binary-search.
   - APEX (active): diagnose the faulted workflow with the SAME rubric -> c1(u).
4. MANIPULATION CHECK: confirm from engine metadata that the fault actually manifested.
   Faults that did not manifest are reported but excluded from accuracy.
5. Score APEX by ABSOLUTE (most negative failure evidence) and DELTA (largest worsening vs
   baseline); Who&When per-log and per-fault majority vote. Culprits are only named when the
   evidence singles out one unit -- ties or no evidence count as "no culprit".
"""
from __future__ import annotations

import copy
import json
import os
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import axe
from apex.llm import get_examiner_llm, get_workflow_llm
from apex.localize import localize, tool_users
from apex.nodes.node1_initialization import run_node1
from apex.runner import run_apex
from baselines import whowhen
from marble import MarbleCoding

METHODS = ("all_at_once", "step_by_step", "binary_search")
OUT_TAG: list = []
BASELINE_WEAK = -0.10     # target with baseline failure below this is already failing -> skip

# AutoInject-style faults are applied to the unit's raw output (guaranteed to exist);
# the tool fault revokes a unit's only way to change the solution.
# Three unit kinds are faulted. AGENT faults corrupt the unit's own output (AutoInject-style);
# TOOL faults revoke a unit's only way to change the shared solution; EDGE faults sever the path
# by which one unit's work reaches another (the target no longer sees the source's contributions).
# Only the agent faults lie in the answer space of agent-level attribution at all.
FAULTS = [
    {"name": "agent1_stub_output", "unit": "agent1", "kind": "output_injection", "unit_kind": "agent",
     "fault": {"type": "stub_functions", "rate": 0.6, "seed": 11}},
    {"name": "agent2_stub_output", "unit": "agent2", "kind": "output_injection", "unit_kind": "agent",
     "fault": {"type": "stub_functions", "rate": 0.6, "seed": 22}},
    {"name": "agent3_stub_output", "unit": "agent3", "kind": "output_injection", "unit_kind": "agent",
     "fault": {"type": "stub_functions", "rate": 0.6, "seed": 33}},
    {"name": "agent1_stub_output_b", "unit": "agent1", "kind": "output_injection", "unit_kind": "agent",
     "fault": {"type": "stub_functions", "rate": 0.6, "seed": 44}},
    {"name": "agent3_stub_output_b", "unit": "agent3", "kind": "output_injection", "unit_kind": "agent",
     "fault": {"type": "stub_functions", "rate": 0.6, "seed": 55}},
    # A tool fault makes the tool unavailable to EVERY unit that holds it, so the broken unit is
    # unambiguously the tool. (Revoking it from one holder while another still uses it successfully
    # would make the ground truth ambiguous between that agent and the tool.)
    {"name": "create_code_unavailable", "unit": "create_code", "kind": "remove_tool",
     "unit_kind": "tool", "gt_unit": "create_code"},
    {"name": "revise_code_unavailable", "unit": "revise_code", "kind": "remove_tool",
     "unit_kind": "tool", "gt_unit": "revise_code"},
    # A memory fault makes the shared store itself unreliable: what a unit wrote is not
    # what later units read back. Distinct from a severed channel (memory faithful, one
    # unit not shown another's entry) and from a weak agent (its own output was poor).
    {"name": "memory_truncates", "unit": "memory", "kind": "memory_fault", "unit_kind": "memory",
     "gt_unit": "memory", "fault": {"type": "truncate_entries", "rate": 0.6, "keep": 0.25, "seed": 77}},
    {"name": "memory_drops", "unit": "memory", "kind": "memory_fault", "unit_kind": "memory",
     "gt_unit": "memory", "fault": {"type": "drop_entries", "rate": 0.5, "seed": 88}},
    {"name": "edge_a1_a2_cut", "unit": "agent2", "kind": "cut_edge", "unit_kind": "edge",
     "blocked": ["agent1"], "gt_unit": "agent1<->agent2"},
    {"name": "edge_a2_a3_cut", "unit": "agent3", "kind": "cut_edge", "unit_kind": "edge",
     "blocked": ["agent2"], "gt_unit": "agent2<->agent3"},
    {"name": "edge_a1_a3_cut", "unit": "agent3", "kind": "cut_edge", "unit_kind": "edge",
     "blocked": ["agent1"], "gt_unit": "agent1<->agent3"},
]

def ground_truth(fault) -> str:
    """The unit a method must name. For tool/edge faults this is NOT the agent we edited."""
    return fault.get("gt_unit", fault["unit"])
# Difficulty levels for the severity axis (Resilience's two knobs): P_e = how much of a corrupted
# output is broken, P_m = how often the unit misbehaves at all. Severe is the setting used in the
# main results.
DIFFICULTY = {"trace": {"rate": 0.05, "p_m": 0.2},
              "faint": {"rate": 0.1, "p_m": 0.25},
              "slight": {"rate": 0.15, "p_m": 0.35},
              "subtle": {"rate": 0.2, "p_m": 0.5},
              "moderate": {"rate": 0.4, "p_m": 1.0},
              "severe": {"rate": 0.6, "p_m": 1.0}}


def at_difficulty(fault: dict, level: str) -> dict:
    """The same fault at a given severity. Output faults scale the stub rate and the share
    of corrupted turns; memory faults scale the share of entries dropped or truncated.
    Revoking a tool or severing a channel is all-or-nothing and has no severity."""
    if fault["kind"] not in ("output_injection", "memory_fault"):
        return fault
    f = {k: (dict(v) if isinstance(v, dict) else v) for k, v in fault.items()}
    if fault["kind"] == "memory_fault":
        f["fault"]["rate"] = DIFFICULTY[level]["rate"]
    else:
        f["fault"].update(DIFFICULTY[level])
    f["name"] = f"{fault['name']}@{level}"
    return f


# Another workflow brings its own perturbations, named after its own units.
if os.environ.get("APEX_FAULTS_PATH"):
    FAULTS = json.load(open(os.environ["APEX_FAULTS_PATH"]))
FAULT_BY_NAME = {f["name"]: f for f in FAULTS}


def build_faulted(bench, fault):
    wf = axe.variant(bench.workflow())
    if fault["kind"] == "memory_fault":
        wf.context.internal = dict(wf.context.internal or {})
        wf.context.internal["fault"] = dict(fault["fault"])
        return wf
    if fault["kind"] == "remove_tool":
        # Revoke this tool everywhere: the tool itself is the broken unit.
        for n in wf.graph.nodes:
            n.tools = [t for t in n.tools if t != fault["unit"]]
        return wf
    for n in wf.graph.nodes:
        if n.id == fault["unit"]:
            if fault["kind"] == "prompt":
                n.system_prompt = fault["prompt"]
            elif fault["kind"] == "output_injection":
                n.fault = dict(fault["fault"])
            elif fault["kind"] == "cut_edge":
                n.blocked_from = list(fault["blocked"])
    return wf


def manifested(fault, trajectories) -> tuple[bool, str]:
    """Did the fault actually change behaviour in these executions?"""
    unit = fault["unit"]
    if fault["kind"] == "output_injection":
        fired = [i for t in trajectories for i in t.meta.get("injections", []) if i.get("fired")]
        names = sorted({f for i in fired for f in i["stubbed_functions"]})
        return bool(fired), f"{len(fired)} injection(s) fired; stubbed: {', '.join(names) or '-'}"
    if fault["kind"] == "memory_fault":
        hits = [i for t in trajectories for i in t.meta.get("injections", [])
                if i.get("unit") == "memory"]
        n = sum(i.get("dropped", 0) + i.get("truncated", 0) for i in hits)
        return bool(hits), f"{n} memory entr(ies) dropped or truncated"
    if fault["kind"] == "cut_edge":
        cuts = [i for t in trajectories for i in t.meta.get("injections", [])
                if i.get("type") == "cut_edge" and i.get("unit") == unit]
        withheld = sum(i["withheld"] for i in cuts)
        return bool(cuts), f"{len(cuts)} turn(s) with {withheld} entry(ies) withheld from {unit}"
    if fault["kind"] == "remove_tool":
        # The tool is gone everywhere: every turn of every unit that used to hold it now leaves
        # the solution untouched, so its holders can no longer change the artifact at all.
        used = [s.content for t in trajectories for s in t.steps if s.step_type == "tool_result"
                and s.content.startswith(unit)]
        states = [s.content for t in trajectories for s in t.steps if s.step_type == "artifact_state"]
        unchanged = sum(1 for c in states if c.startswith("solution UNCHANGED"))
        return (not used), f"tool {unit} used {len(used)} time(s); {unchanged}/{len(states)} turns UNCHANGED"
    return True, "not checked"


def unique_extreme(d: dict, pick_min: bool):
    if not d:
        return None
    ext = min(d.values()) if pick_min else max(d.values())
    if (pick_min and ext > -1e-9) or (not pick_min and ext < 1e-9):
        return None
    tied = [u for u, v in d.items() if abs(v - ext) < 1e-6]
    return tied[0] if len(tied) == 1 else None


class Progress:
    def __init__(self): self.done, self.lock = 0, threading.Lock()
    def bump(self, label):
        with self.lock:
            self.done += 1
            print(f"[{self.done:>2}] {label}", flush=True)


def ser_units(unit_scores):
    return {u: {k: v for k, v in i.items()} for u, i in unit_scores.items()}


def main(k_whowhen: int = 2, ww_max_iter: int = 1, apex_max_iter: int = 1,
         ww_workers: int = 6, apex_workers: int = 4, task_seed: int = 1,
         only: "list[str] | None" = None, skip_ww: bool = False,
         difficulty: "str | None" = None) -> None:
    """`only` restricts to named faults and `skip_ww` drops the baselines -- both for fast
    iteration on APEX itself; the reported comparison always runs the full set."""
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    bench = MarbleCoding()
    examiner, worker = get_examiner_llm(), get_workflow_llm()
    axe.set_verbose(False)
    prog = Progress()

    # ---- 1. shared rubric + healthy baseline ----
    base_tree = run_node1(bench.workflow(), examiner)
    print(f"shared rubric: {len(base_tree.all_leaves())} assertions over "
          f"{len(base_tree.root.children)} units", flush=True)
    healthy_wf = axe.variant(bench.workflow()); healthy_wf.max_iterations = apex_max_iter
    healthy = run_apex(healthy_wf, examiner, worker, verbose=False, tree=copy.deepcopy(base_tree),
                       progress=lambda m: print(f"   . apex[healthy] {m}", flush=True))
    prog.bump("APEX healthy baseline done")
    baseline = {u: i["failure"] for u, i in healthy.unit_scores.items()}
    baseline_net = {u: i["net"] for u, i in healthy.unit_scores.items()}
    users = tool_users(bench.workflow())
    print("\nBASELINE failure evidence (healthy workflow):", flush=True)
    for u, v in sorted(baseline.items(), key=lambda kv: kv[1]):
        print(f"   {u:>18}: {v:+.3f}", flush=True)

    # ---- 2. keep only targets that are healthy at baseline ----
    fault_set = FAULTS if not only else [f for f in FAULTS if f["name"] in only]
    if difficulty:
        fault_set = [at_difficulty(f, difficulty) for f in fault_set]
        print(f"difficulty={difficulty} ({DIFFICULTY[difficulty]})", flush=True)
    globals()["FAULT_BY_NAME"].update({f["name"]: f for f in fault_set})
    kept, skipped = [], []
    for f in fault_set:
        b = baseline.get(ground_truth(f), 0.0)
        (skipped if b < BASELINE_WEAK else kept).append(f)
    print(f"\nkept faults: {[f['name'] for f in kept]}", flush=True)
    for f in skipped:
        print(f"skipped {f['name']}: {ground_truth(f)} already failing at baseline "
              f"({baseline[ground_truth(f)]:+.3f})", flush=True)

    ww_tasks = [t["task_id"] for t in bench.sample(k_whowhen, seed=task_seed)]

    # ---- 3a. Who&When trajectories + attributions ----
    trajs = {}
    ww_rows = []
    if skip_ww:
        print("skip_ww: baselines not run this pass", flush=True)
    def gen_traj(fault, tid):
        wf = build_faulted(bench, fault); wf.max_iterations = ww_max_iter
        return axe.execute(wf, bench.get_task(tid)["content"], worker, exam_id=f"{fault['name']}_{tid}")
    with ThreadPoolExecutor(max_workers=ww_workers) as ex:
        futs = {ex.submit(gen_traj, f, tid): (f["name"], tid)
                for f in (kept if not skip_ww else []) for tid in ww_tasks}
        for fut in as_completed(futs):
            k = futs[fut]; trajs[k] = fut.result(); prog.bump(f"trajectory {k[0]} t{k[1]}")

    def attr_job(fname, tid, method):
        a = whowhen.attribute(trajs[(fname, tid)], bench.get_task(tid)["content"], examiner, method)
        return fname, tid, method, a
    with ThreadPoolExecutor(max_workers=ww_workers) as ex:
        futs = [ex.submit(attr_job, fn, tid, m) for (fn, tid) in trajs for m in METHODS]
        for fut in as_completed(futs):
            fname, tid, method, a = fut.result()
            gt = ground_truth(FAULT_BY_NAME[fname])
            ww_rows.append({"fault": fname, "task_id": tid, "method": method,
                            "pred": a.agent, "correct": a.agent == gt})
            prog.bump(f"W&W {fname[:18]} t{tid} {method:>13}: {a.agent} {'OK' if a.agent == gt else 'x'}")

    # ---- 3b. APEX on each kept fault (same rubric) ----
    apex_results = {}
    def apex_job(fault):
        wf = build_faulted(bench, fault); wf.max_iterations = apex_max_iter
        cb = lambda m, n=fault["name"]: print(f"   . apex[{n[:18]}] {m}", flush=True)
        return fault["name"], run_apex(wf, examiner, worker, verbose=False, progress=cb,
                                       tree=copy.deepcopy(base_tree))
    with ThreadPoolExecutor(max_workers=apex_workers) as ex:
        futs = [ex.submit(apex_job, f) for f in kept]
        for fut in as_completed(futs):
            name, out = fut.result(); apex_results[name] = out
            prog.bump(f"APEX {name} done")

    # ---- 4/5. manipulation check + scoring ----
    per_fault = []
    tally = defaultdict(lambda: [0, 0])    # key -> [correct, valid_total]
    by_kind = defaultdict(lambda: [0, 0])  # "method/unit_kind" -> [correct, valid_total]
    print("\n" + "=" * 80)
    for f in kept:
        name, gt = f["name"], ground_truth(f)
        out = apex_results[name]
        apex_trajs = [t for r in out.rounds for t in r.trajectories]
        ww_trajs = [trajs[(name, tid)] for tid in ww_tasks if (name, tid) in trajs]
        ok_apex, why_apex = manifested(f, apex_trajs)
        ok_ww, why_ww = (manifested(f, ww_trajs) if ww_trajs else (False, "skipped"))

        # Scores are NET (every verdict counts). Delta = drop from the healthy run.
        scores = {u: i["net"] for u, i in out.unit_scores.items()}
        deltas = {u: baseline_net.get(u, 0.0) - v for u, v in scores.items()}
        kinds = {u: i["kind"] for u, i in out.unit_scores.items()}
        loc_abs = localize({u: -v for u, v in scores.items()}, kinds, users=users)  # lowest net
        loc_delta = localize(deltas, kinds, users=users)                           # biggest net drop
        abs_c, delta_c = loc_abs["culprit"], loc_delta["culprit"]

        rows = [r for r in ww_rows if r["fault"] == name]
        votes = {}
        for m in METHODS:
            c = Counter(r["pred"] for r in rows if r["method"] == m and r["pred"])
            top = c.most_common(2)
            votes[m] = top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None

        print(f"FAULT {name}  (ground truth = {gt})")
        print(f"  manipulation check  APEX runs: {'OK ' if ok_apex else 'NO '} {why_apex}")
        print(f"                      W&W runs : {'OK ' if ok_ww else 'NO '} {why_ww}")
        print(f"  {'unit':>18} {'healthy':>9} {'faulted':>9} {'drop':>9}   (net scores)")
        for u in sorted(scores, key=lambda x: -deltas[x]):
            print(f"  {u:>18} {baseline_net.get(u, 0):>+9.3f} {scores[u]:>+9.3f} {deltas[u]:>+9.3f}"
                  f"{'  <== GT' if u == gt else ''}")
        print(f"  APEX absolute: {abs_c or 'no culprit'} {'OK' if abs_c == gt else 'x'}   "
              f"APEX delta: {delta_c or 'no culprit'} {'OK' if delta_c == gt else 'x'}")
        if loc_delta["excluded_edges"]:
            print("  edges/tools explained by an unhealthy agent (not blamed, delta): "
                  + ", ".join(f"{e} (by {'/'.join(v)})" for e, v in loc_delta["excluded_edges"].items()))
        print("  W&W per-fault vote: " + ", ".join(f"{m}={votes[m] or 'tie'}" for m in METHODS))
        print("-" * 80)

        uk = f.get("unit_kind", "agent")
        if ok_apex:
            tally["apex_absolute"][1] += 1; tally["apex_absolute"][0] += int(abs_c == gt)
            tally["apex_delta"][1] += 1; tally["apex_delta"][0] += int(delta_c == gt)
            by_kind[f"apex_delta/{uk}"][1] += 1; by_kind[f"apex_delta/{uk}"][0] += int(delta_c == gt)
        if ok_ww:
            for m in METHODS:
                tally[f"ww_{m}_vote"][1] += 1; tally[f"ww_{m}_vote"][0] += int(votes[m] == gt)
                by_kind[f"ww_{m}/{uk}"][1] += 1; by_kind[f"ww_{m}/{uk}"][0] += int(votes[m] == gt)
                for r in rows:
                    if r["method"] == m:
                        tally[f"ww_{m}_log"][1] += 1; tally[f"ww_{m}_log"][0] += int(r["correct"])

        per_fault.append({
            "fault": name, "ground_truth": gt, "unit_kind": f.get("unit_kind", "agent"), "manifested_apex": [ok_apex, why_apex],
            "manifested_ww": [ok_ww, why_ww], "scores": scores, "deltas": deltas,
            "apex_absolute": abs_c, "apex_delta": delta_c,
            "excluded_edges_absolute": loc_abs["excluded_edges"],
            "excluded_edges_delta": loc_delta["excluded_edges"], "whowhen_rows": rows, "whowhen_votes": votes,
            "unit_detail": ser_units(out.unit_scores),
            "injections": [i for t in apex_trajs for i in t.meta.get("injections", [])],
        })

    print("SUMMARY (only faults that actually manifested are counted)")
    for key in ["apex_absolute", "apex_delta"] + [f"ww_{m}_vote" for m in METHODS] + [f"ww_{m}_log" for m in METHODS]:
        c, n = tally[key]
        print(f"  {key:>24}: {c}/{n}" + (f" = {c / n:.2f}" if n else ""))
    kinds_seen = sorted({f.get("unit_kind", "agent") for f in kept})
    print("\n  ACCURACY BY FAULTED UNIT KIND  (agent-level attribution cannot name a tool or an edge)")
    print(f"  {'method':>22} " + " ".join(f"{k:>12}" for k in kinds_seen))
    for meth in ["apex_delta"] + [f"ww_{m}" for m in METHODS]:
        cells = []
        for k in kinds_seen:
            c, n = by_kind[f"{meth}/{k}"]
            cells.append(f"{c}/{n}" if n else "-")
        print(f"  {meth:>22} " + " ".join(f"{c:>12}" for c in cells))
    if skipped:
        print("  skipped (target already failing at baseline): " + ", ".join(f["name"] for f in skipped))

    d = os.path.join("outputs", "experiments"); os.makedirs(d, exist_ok=True)
    tag = f"_{OUT_TAG[0]}" if OUT_TAG and OUT_TAG[0] else ""
    path = os.path.join(d, f"v3_{datetime.now():%Y%m%d_%H%M%S}{tag}.json")
    with open(path, "w") as fh:
        json.dump({"ww_tasks": ww_tasks, "baseline": baseline, "baseline_net": baseline_net,
                   "by_kind": {k: v for k, v in by_kind.items()},
                   "baseline_detail": ser_units(healthy.unit_scores),
                   "rubric_size": len(base_tree.all_leaves()),
                   "kept": [f["name"] for f in kept], "skipped": [f["name"] for f in skipped],
                   "tally": {k: v for k, v in tally.items()}, "per_fault": per_fault}, fh, indent=2)
    print(f"\n  saved -> {path}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="fault names to run")
    ap.add_argument("--skip-ww", action="store_true", help="skip the Who&When baselines")
    ap.add_argument("--difficulty", choices=sorted(DIFFICULTY), default=None)
    ap.add_argument("--tag", default="", help="suffix for the output filename")
    a = ap.parse_args()
    OUT_TAG.append(a.tag)
    main(only=a.only, skip_ww=a.skip_ww, difficulty=a.difficulty)

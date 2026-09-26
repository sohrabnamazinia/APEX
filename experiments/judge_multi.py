"""Score the blind assertion sheet against SEVERAL annotators.

    python -m experiments.judge_multi --labels a.json b.json c.json d.json e.json

Each label file maps item_id -> holds | fails | n/a. Annotators may skip items, so the
number of labels per item varies; Fleiss' kappa is computed in the form that allows a
different number of raters per subject.

Reports:
  * Fleiss' kappa among the annotators (are the human labels consistent enough to be a
    reference at all),
  * agreement between the judge and the annotators' majority vote, overall and per unit
    kind, with Cohen's kappa,
  * the same agreement re-weighted to the natural mix of judge verdicts, because the
    sheet is stratified over verdict classes and so over-represents fails and n/a.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

SHEET = "outputs/experiments/judge_sheet.json"
KEY = "outputs/experiments/judge_key.json"
DUMP_MIX = {"holds": 112, "fails": 68, "n/a": 58}   # the judge's verdicts over all 238
CATS = ["holds", "fails", "n/a"]

_ALIAS = {"hold": "holds", "h": "holds", "true": "holds",
          "fail": "fails", "f": "fails", "false": "fails",
          "na": "n/a", "n_a": "n/a", "n": "n/a", "not applicable": "n/a",
          "not_applicable": "n/a", "n\\/a": "n/a"}


def _norm(v):
    if v is None:
        return None
    v = str(v).strip().lower()
    return _ALIAS.get(v, v) if v in _ALIAS or v in CATS else None


def _load(path: str) -> dict:
    """Accept {item_id: verdict}, {"labels": {...}}, or [{item_id, verdict|label}, ...]."""
    d = json.load(open(path))
    if isinstance(d, dict) and "labels" in d:
        d = d["labels"]
    if isinstance(d, list):
        out = {}
        for r in d:
            iid = r.get("item_id") or r.get("id")
            out[iid] = r.get("verdict") or r.get("label") or r.get("answer")
        d = out
    return {k: _norm(v) for k, v in d.items() if _norm(v)}


def fleiss_kappa(rows: list[list[int]]) -> float:
    """rows[i][c] = how many annotators put item i in category c. Items with fewer than
    two labels carry no pairwise information and are dropped."""
    rows = [r for r in rows if sum(r) >= 2]
    if not rows:
        return float("nan")
    N = len(rows)
    p_bar = sum(
        (sum(n * (n - 1) for n in r)) / (sum(r) * (sum(r) - 1)) for r in rows
    ) / N
    total = sum(sum(r) for r in rows)
    p_e = sum((sum(r[c] for r in rows) / total) ** 2 for c in range(len(CATS)))
    return (p_bar - p_e) / (1 - p_e) if p_e < 1 else float("nan")


def cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] / n * cb[c] / n for c in CATS)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main(label_paths: list[str], sheet_path: str, key_path: str, out_path: str | None) -> None:
    sheet = json.load(open(sheet_path))
    kinds = {i["item_id"]: i["unit_kind"] for i in sheet["items"]}
    key = json.load(open(key_path))
    judge = key["verdicts"] if isinstance(key, dict) and "verdicts" in key else key
    judge = {k: _norm(v if isinstance(v, str) else v.get("verdict")) for k, v in judge.items()}

    annotators = {p: _load(p) for p in label_paths}
    for p, lab in annotators.items():
        print(f"  {p}: {len(lab)} labels")

    item_ids = [i["item_id"] for i in sheet["items"]]
    counts, majority, ties = [], {}, []
    for iid in item_ids:
        votes = [lab[iid] for lab in annotators.values() if lab.get(iid)]
        counts.append([votes.count(c) for c in CATS])
        if votes:
            top = Counter(votes).most_common()
            if len(top) > 1 and top[0][1] == top[1][1]:
                ties.append(iid)
            majority[iid] = top[0][0]

    kappa_f = fleiss_kappa(counts)
    scored = [(iid, judge[iid], majority[iid]) for iid in item_ids
              if iid in majority and judge.get(iid)]
    hits = sum(j == m for _, j, m in scored)
    n = len(scored)

    by_kind: dict = defaultdict(lambda: [0, 0])
    by_judge: dict = defaultdict(lambda: [0, 0])
    for iid, j, m in scored:
        e = by_kind[kinds[iid]]; e[1] += 1; e[0] += int(j == m)
        e = by_judge[j]; e[1] += 1; e[0] += int(j == m)

    # Re-weight to the judge's natural verdict mix: the sheet over-samples fails and n/a.
    tot = sum(DUMP_MIX.values())
    rew = sum(DUMP_MIX[c] / tot * (by_judge[c][0] / by_judge[c][1])
              for c in CATS if by_judge[c][1])
    covered = sum(DUMP_MIX[c] for c in CATS if by_judge[c][1]) / tot
    rew = rew / covered if covered else float("nan")

    print("\n" + "=" * 64)
    print(f"annotators           : {len(annotators)}")
    print(f"items with a majority: {len(majority)}/{len(item_ids)}   ties: {len(ties)}")
    print(f"Fleiss' kappa        : {kappa_f:.3f}")
    print(f"judge vs majority    : {hits}/{n} = {100*hits/n:.1f}%"
          f"   Cohen's kappa {cohen_kappa([(j, m) for _, j, m in scored]):.3f}")
    print(f"re-weighted to mix   : {100*rew:.1f}%")
    print("\nper unit kind:")
    for k, (c, t) in sorted(by_kind.items()):
        print(f"  {k:>8}: {c}/{t} = {100*c/t:.1f}%")
    print("per judge verdict:")
    for c in CATS:
        if by_judge[c][1]:
            h, t = by_judge[c]
            print(f"  {c:>8}: {h}/{t} = {100*h/t:.1f}%")
    if ties:
        print(f"\nties (no majority winner, first vote kept): {ties}")

    if out_path:
        json.dump({"n_annotators": len(annotators), "fleiss_kappa": kappa_f,
                   "judge_vs_majority": {"hits": hits, "n": n, "pct": 100*hits/n},
                   "reweighted_pct": 100*rew,
                   "by_kind": {k: v for k, v in by_kind.items()},
                   "by_judge_verdict": {k: v for k, v in by_judge.items()},
                   "ties": ties,
                   "majority": majority}, open(out_path, "w"), indent=1)
        print(f"\n  saved -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--sheet", default=SHEET)
    ap.add_argument("--key", default=KEY)
    ap.add_argument("--out", default="outputs/experiments/judge_validation_multi.json")
    a = ap.parse_args()
    main(a.labels, a.sheet, a.key, a.out)

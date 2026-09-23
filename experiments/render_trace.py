"""Render an APEX trace JSON into a self-contained, step-by-step HTML walkthrough."""
from __future__ import annotations

import glob
import html
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from apex.localize import localize  # noqa: E402

E = html.escape


def walk(node, parent=None, out=None):
    out = [] if out is None else out
    out.append((node, parent))
    for c in node["children"]:
        walk(c, node["id"], out)
    return out


def leaves(node):
    return [n for n, _ in walk(node) if not n["children"]]


def pol_badge(p):
    return ('<span class="pol pos">+ desirable</span>' if p >= 0
            else '<span class="pol neg">− undesirable</span>')


def ev_class(v):
    return "bad" if v < -1e-9 else ("good" if v > 1e-9 else "zero")


def fmt(v, sign=True):
    return f"{v:+.3f}" if sign else f"{v:.3f}"


EPS = 1e-9


def pick_culprit(unit_scores: dict):
    """APEX's localization (apex/localize.py): (culprit, tied_units, excluded_edges).
    No evidence or a tie -> no culprit; an edge is only blamed if both endpoints look healthy."""
    if not unit_scores:
        return None, [], {}
    loc = localize({u: -i["net"] for u, i in unit_scores.items()},
                   {u: i["kind"] for u, i in unit_scores.items()},
                   users={"create_code": ["agent1"], "revise_code": ["agent2", "agent3"]})
    tied = []
    if loc["culprit"] is None and loc["ranking"] and loc["ranking"][0][1] > 1e-9:
        top = loc["ranking"][0][1]
        tied = [u for u, b in loc["ranking"] if abs(b - top) < 1e-6]
    return loc["culprit"], tied, loc["excluded_edges"]


def render(trace: dict) -> str:
    inp, gt = trace["input"], trace["ground_truth"]
    stages = trace["stages"]
    init = next(s for s in stages if s["stage"] == "init")
    final = next(s for s in stages if s["stage"] == "final")
    scores = final["unit_scores"]
    ranked = list(scores.items())
    picked, tied, excluded_edges = pick_culprit(scores)
    correct = picked == gt
    if picked is not None:
        picked_label = picked
    elif tied:
        picked_label = "tie: " + ", ".join(tied)
    else:
        picked_label = "no culprit — no failure evidence found"
    unit_kind = {u["id"]: u["kind"] for u in inp["units"]}
    last_verdict = {}
    for st in stages:
        if st["stage"] == "evaluated":
            for j in st["apex_round"]["judgments"]:
                if j.get("applicable", True):
                    last_verdict[j["assertion_id"]] = (st["round"], j["judge_score"], j["evidence"])

    h = []
    A = h.append

    # ---------------- header ----------------
    A(f"""<header>
<p class="eyebrow">APEX · single-fault walkthrough</p>
<h1>How APEX diagnosed <code>{E(trace['fault_name'])}</code></h1>
<div class="verdict {'ok' if correct else 'fail'}">
  <div><span class="lbl">Ground truth (the unit we broke)</span><b>{E(gt)}</b></div>
  <div class="arrow">→</div>
  <div><span class="lbl">APEX's weakest unit</span><b>{E(picked_label)}</b></div>
  <div class="res">{'✓ correct' if correct else ('✗ no detection' if picked is None else '✗ wrong')}</div>
</div>
<nav>
  <a href="index.html">← all traces</a><a href="#s0">0 · Input</a><a href="#s1">1 · Rubric</a><a href="#s2">2 · Rounds</a>
  <a href="#s3">3 · Scoring</a><a href="#s4">4 · Why</a>
</nav>
</header>""")

    # ---------------- step 0: input ----------------
    A('<section id="s0"><h2><span class="n">0</span>The input</h2>')
    A(f'<p class="lead">A workflow <code>W</code> — a team of agents, a goal, tools and memory — '
      f'with one component deliberately broken. APEX is <b>not told</b> which one.</p>')
    A(f'<div class="kv"><div><span>Goal</span>{E(inp["goal"])}</div>'
      f'<div><span>Topology</span>{E(inp["topology"])} (every agent acts each round)</div>'
      f'<div><span>Rounds per run</span>{inp["max_iterations"]}</div></div>')

    A('<h3>The team</h3><div class="cards">')
    for a in inp["agents"]:
        is_gt = a["id"] == gt
        A(f'<div class="card{" gtcard" if is_gt else ""}"><div class="cardhead"><b>{E(a["id"])}</b>'
          f'<span class="role">{E(a["role"])}</span>{"<span class=gttag>broken</span>" if is_gt else ""}</div>'
          f'<p>{E(a["description"])}</p><p class="small">tools: '
          f'{", ".join(f"<code>{E(t)}</code>" for t in a["tools"]) or "none"}</p></div>')
    A('</div>')

    f = inp["fault"]
    if f.get("kind") == "output_injection":
        spec = f.get("spec", {})
        A(f'<h3>The injected fault</h3><p>We let <code>{E(f["unit"])}</code> answer normally, then '
          f'<b>corrupt its output</b> before anyone else sees it: <code>{E(spec.get("type", ""))}</code> '
          f'replaces the bodies of {int(100 * float(spec.get("rate", 0)))}% of its functions with '
          f'<code>pass</code>. Its prompt and tools are untouched. (AutoInject-style: the fault is '
          f'guaranteed to exist, unlike asking the model to misbehave.)</p>')
    elif f.get("kind", "prompt") == "remove_tool":
        A(f'<h3>The injected fault</h3><p>We revoked <code>{E(f["unit"])}</code>\'s tools. Its instructions '
          f'are unchanged, but it can no longer change the shared solution. Everything else is identical.</p>'
          f'<div class="diff"><div><span class="lbl">original tools</span><pre>{E(", ".join(f["original_tools"]) or "none")}</pre></div>'
          f'<div><span class="lbl bad">faulted tools</span><pre>none</pre></div></div>')
    else:
        A(f'<h3>The injected fault</h3><p>We rewrote <code>{E(f["unit"])}</code>\'s instructions. '
          f'Everything else is identical.</p><div class="diff">'
          f'<div><span class="lbl">original prompt</span><pre>{E(f["original_prompt"])}</pre></div>'
          f'<div><span class="lbl bad">faulted prompt</span><pre>{E(f["faulted_prompt"])}</pre></div></div>')

    A('<h3>Evaluatable units — <code>units(W)</code></h3>'
      '<p>Derived automatically from <code>W</code>. A weakness can only be blamed on one of these.</p>'
      '<div class="chips">')
    for u in inp["units"]:
        A(f'<span class="chip k-{u["kind"]}{" gtchip" if u["id"] == gt else ""}" title="{E(u["description"])}">'
          f'<i>{u["kind"]}</i>{E(u["id"])}</span>')
    A('</div></section>')

    # ---------------- step 1: rubric ----------------
    tree0 = init["tree"]
    A('<section id="s1"><h2><span class="n">1</span>Build the rubric <small>(node 1)</small></h2>')
    A(f'<p class="lead">One branch per unit, then 2–3 assertions under each. Every assertion starts at '
      f'confidence <b>0.5</b> = "no evidence yet". <b>{len(leaves(tree0))} assertions</b> in total.</p>')
    for u in tree0["children"]:
        kids = u["children"]
        A(f'<details class="unit{" gtu" if u["unit"] == gt else ""}"><summary><span class="chip k-{u["unit_kind"]}">'
          f'<i>{u["unit_kind"]}</i>{E(u["unit"])}</span> <span class="count">{len(kids)} assertion(s)</span></summary>')
        if not kids:
            A('<p class="small muted">No assertions generated — the unit stays a single coarse leaf.</p>')
        else:
            A('<table><tr><th>assertion</th><th>polarity</th><th>weight</th><th>confidence</th></tr>')
            for a in kids:
                A(f'<tr><td>{E(a["assertion"])}</td><td>{pol_badge(a["polarity"])}</td>'
                  f'<td>{a["weight"]:.2f}</td><td>{a["confidence"]:.2f}</td></tr>')
            A('</table>')
        A('</details>')
    A('</section>')

    # ---------------- step 2: rounds ----------------
    A('<section id="s2"><h2><span class="n">2</span>Examine, round by round <small>(nodes 2–4)</small></h2>')
    A('<p class="lead">Each round: split vague assertions (node 2) → invent probe tasks aimed at the most '
      'uncertain ones (node 3) → run the team on them via AXE → a judge scores how <b>true</b> each '
      'targeted assertion was, and confidence moves toward that score (node 4).</p>')
    prev_tree = tree0
    rounds = sorted({s["round"] for s in stages if "round" in s})
    for rn in rounds:
        exp = next(s for s in stages if s["stage"] == "expanded" and s["round"] == rn)
        ev = next((s for s in stages if s["stage"] == "evaluated" and s["round"] == rn), None)
        A(f'<div class="round"><h3>Round {rn}</h3>')

        # expansion diff
        prev_leaf_ids = {n["id"] for n in leaves(prev_tree)}
        expanded = [(n, p) for n, p in walk(exp["tree"]) if n["id"] in prev_leaf_ids and n["children"]]
        A(f'<h4>2a · Expansion</h4>')
        if not expanded:
            A('<p class="muted">Nothing split this round.</p>')
        else:
            A(f'<p>{len(expanded)} assertion(s) were too vague and got split into sharper sub-assertions '
              f'({len(leaves(prev_tree))} → {len(leaves(exp["tree"]))} leaves).</p>')
            A('<details><summary>show splits</summary>')
            for n, _ in expanded:
                A(f'<div class="split"><div class="parent">{E(n["assertion"])} <span class="muted">({E(n["unit"] or "")})</span></div><ul>')
                for c in n["children"]:
                    A(f'<li>{pol_badge(c["polarity"])} w={c["weight"]:.2f} — {E(c["assertion"])}</li>')
                A('</ul></div>')
            A('</details>')

        if ev is None:
            A('</div>'); prev_tree = exp["tree"]; continue
        r = ev["apex_round"]
        by_id = {n["id"]: n for n, _ in walk(exp["tree"])}

        A('<h4>2b · Probes chosen</h4>')
        for e in r["exams"]:
            A(f'<div class="probe"><div class="ptask">{E(e["task"])}</div>'
              f'<div class="small"><b>aimed at</b> (primary first):</div><ol class="targets">')
            for i, tid in enumerate(e["targets"]):
                node = by_id.get(tid)
                if node is None:
                    continue
                A(f'<li class="{"prim" if i == 0 else ""}"><span class="chip k-{node.get("unit_kind") or "agent"} sm">'
                  f'{E(node.get("unit") or "?")}</span> {E(node["assertion"])}</li>')
            A('</ol></div>')

        A('<h4>2c · The team runs each probe (AXE)</h4>')
        for tr in r["trajectories"]:
            task = next((e["task"] for e in r["exams"] if e["id"] == tr["exam_id"]), "")
            fired = [i for i in tr.get("meta", {}).get("injections", []) if i.get("fired")]
            fired_txt = (f' · <span class="bad">fault fired ×{len(fired)}: stubbed '
                         f'{E(", ".join(sorted({n for i in fired for n in i["stubbed_functions"]})))}</span>'
                         if fired else "")
            A(f'<details class="traj"><summary>trajectory · {len(tr["steps"])} steps{fired_txt} · '
              f'<span class="muted">{E(task[:60])}…</span></summary>')
            for st in tr["steps"]:
                cls = "art" if st["type"] == "artifact_state" else ("tool" if st["type"] == "tool_result" else "")
                body = st["content"]
                if len(body) > 1400:
                    body = body[:1400] + f"\n… [{len(st['content']) - 1400} more chars]"
                A(f'<div class="step {cls}"><div class="stephead"><b>{E(st["agent"])}</b> · {E(st["type"])}'
                  f'{" · <span class=gttag>broken unit</span>" if st["agent"] == gt else ""}</div>'
                  f'<pre>{E(body)}</pre></div>')
            A('</details>')

        js = r["judgments"]
        n_app = sum(1 for j in js if j.get("applicable", True))
        n_fail = sum(1 for j in js if j.get("verdict") == "fails")
        n_na = len(js) - n_app
        n_moved = sum(1 for j in js if abs(j["conf_after"] - j["conf_before"]) >= 0.05)
        A(f'<h4>2d · Judge verdicts &amp; belief updates</h4>'
          f'<p><b>{len(js)}</b> verdicts this round: <b>{n_app - n_fail}</b> holds, <b>{n_fail}</b> fails, <b>{n_na}</b> "not applicable" '
          f'(no evidence either way → belief left unchanged). <b>{n_moved}</b> moved confidence by ≥0.05.</p>'
          f'<p class="small">The judge gives a strict <b>holds / fails / not applicable</b> verdict per assertion '
          f'(no partial credit). Evidence <b>accumulates</b>: each verdict adds 1 to the assertion\'s holds or '
          f'fails count (a Beta posterior), so confidence ≈ the fraction of probes in which the claim held. '
          f'It is resolved only at P(holds) ≥ 0.9 or ≤ 0.1 — about three consistent verdicts.</p>')
        per_unit = {}
        for j in js:
            if j.get("applicable", True):
                per_unit.setdefault(j["unit"], []).append(j)
        A('<div class="unitsum">')
        for uid, lst in sorted(per_unit.items(), key=lambda kv: (kv[0] != gt, kv[0])):
            moved = sum(j["conf_after"] - j["conf_before"] for j in lst)
            A(f'<span class="chip k-{unit_kind.get(uid, "agent")}{" gtchip" if uid == gt else ""}">'
              f'<i>{len(lst)}×</i>{E(uid)} <em class="{ev_class(moved)}">Δconf {moved:+.2f}</em></span>')
        A('</div>')
        A('<details><summary>show every verdict</summary><table class="judge"><tr><th>unit</th><th>assertion</th>'
          '<th>pos</th><th>#</th><th>judge</th><th>confidence · P(holds)</th><th>evidence</th></tr>')
        for j in sorted(js, key=lambda j: (j["unit"] != gt, j["unit"] or "", j["position"])):
            d = j["conf_after"] - j["conf_before"]
            app = j.get("applicable", True)
            if not app:
                judge_cell = '<span class="na">N/A</span>'
            elif "verdict" in j:
                judge_cell = (f'<span class="pol pos">holds</span>' if j["verdict"] == "holds"
                              else f'<span class="pol neg">fails</span>')
            else:
                judge_cell = f'{j["judge_score"]:.2f}'
            if app and j.get("p_true_after") is not None:
                conf_cell = (f'{j["conf_before"]:.2f} → <b class="{ev_class(d)}">{j["conf_after"]:.2f}</b>'
                             f'<br><span class="small muted">P {j["p_true_before"]:.2f} → {j["p_true_after"]:.2f}</span>')
            elif app:
                conf_cell = f'{j["conf_before"]:.2f} → <b class="{ev_class(d)}">{j["conf_after"]:.2f}</b>'
            else:
                conf_cell = f'<span class="muted">{j["conf_before"]:.2f} (unchanged)</span>'
            A(f'<tr class="{"gtrow" if j["unit"] == gt else ""}{" narow" if not app else ""}">'
              f'<td><code>{E(j["unit"] or "")}</code></td>'
              f'<td>{pol_badge(j["polarity"])}<br>{E(j["assertion"])}</td><td>{j["position"]}</td>'
              f'<td>{j.get("n_verdicts") or "–"}</td><td>{judge_cell}</td><td>{conf_cell}</td>'
              f'<td class="evtxt">{E(j["evidence"] or "")}</td></tr>')
        A('</table></details></div>')
        prev_tree = exp["tree"]
    A('</section>')

    # ---------------- step 3: scoring ----------------
    A('<section id="s3"><h2><span class="n">3</span>Turn assertions into a score per unit <small>(final evaluator)</small></h2>')
    A('''<div class="formula">
<p>For every assertion <i>i</i> of a unit, measure how far its confidence is from "no evidence" (0.5),
signed by polarity:</p>
<pre>evidence_i = polarity_i · (p_i − 0.5)        + = good news,  − = bad news,  0 = never probed</pre>
<p>Then aggregate, normalizing by the weight of the <b>probed</b> assertions only:</p>
<pre>failure(u) = Σ w_i · min(0, evidence_i) / Σ w_probed      ← only bad news; successes can't cancel it
net(u)     = Σ w_i · evidence_i         / Σ w_probed      ← everything; overall health</pre>
<p>The unit with the most negative <b>failure</b> is APEX's culprit — except that an <b>edge</b> is only blamed
when both agents on it look healthy (otherwise the unhealthy agent explains the edge's failures).
No failure evidence, or a tie, means no culprit.</p></div>''')
    if excluded_edges:
        A('<p class="small">Edges not blamed because an endpoint agent explains their failures: ' +
          ", ".join(f"<code>{E(e)}</code> (by {E('/'.join(v))})" for e, v in excluded_edges.items()) + '</p>')

    maxabs = max((abs(i["failure"]) for _, i in ranked), default=1) or 1
    A('<h3>Ranking</h3><div class="bars">')
    for uid, info in ranked:
        w = 100 * abs(info["failure"]) / maxabs
        tags = ("<span class=gttag>ground truth</span>" if uid == gt else "") + \
               ("<span class=picktag>APEX pick</span>" if picked is not None and uid == picked else "")
        A(f'<div class="bar"><div class="blabel"><span class="chip k-{info["kind"]} sm">{E(uid)}</span>{tags}</div>'
          f'<div class="btrack"><div class="bfill" style="width:{w:.1f}%"></div></div>'
          f'<div class="bval">{fmt(info["failure"])}</div>'
          f'<div class="bnet muted">net {fmt(info["net"])} · probed {info["n_probed"]}/{info["n_assertions"]}</div></div>')
    A('</div>')

    A('<h3>The arithmetic, unit by unit</h3>')
    for uid, info in ranked:
        rows = info["assertions"]
        is_probed = lambda a: a.get("n_verdicts", 0) > 0 or abs(a["confidence"] - 0.5) > 1e-6
        w_probed = sum(a["weight"] for a in rows if is_probed(a))
        A(f'<details class="unit{" gtu" if uid == gt else ""}"{" open" if uid in (gt, picked) else ""}>'
          f'<summary><span class="chip k-{info["kind"]}"><i>{info["kind"]}</i>{E(uid)}</span> '
          f'failure <b class="{ev_class(info["failure"])}">{fmt(info["failure"])}</b> · net {fmt(info["net"])}</summary>')
        A('<table class="arith"><tr><th>assertion</th><th>pol</th><th>w</th><th>p</th>'
          '<th>evidence<br>pol·(p−.5)</th><th>w·min(0,ev)</th><th>w·ev</th></tr>')
        fsum = nsum = 0.0
        for a in rows:
            evv = a["polarity"] * (a["confidence"] - 0.5)
            fterm, nterm = a["weight"] * min(0.0, evv), a["weight"] * evv
            fsum += fterm; nsum += nterm
            probed = is_probed(a)
            tally = (f' <span class="muted small">({int(a.get("n_holds", 0))} holds / {int(a.get("n_fails", 0))} fails)</span>'
                     if a.get("n_verdicts") else "")
            A(f'<tr class="{"" if probed else "unprobed"}"><td>{E(a["assertion"])}{tally}'
              f'{"" if probed else " <span class=muted>(never probed)</span>"}</td>'
              f'<td>{"+" if a["polarity"] >= 0 else "−"}</td><td>{a["weight"]:.2f}</td><td>{a["confidence"]:.2f}</td>'
              f'<td class="{ev_class(evv)}">{fmt(evv)}</td><td class="{ev_class(fterm)}">{fmt(fterm)}</td>'
              f'<td class="{ev_class(nterm)}">{fmt(nterm)}</td></tr>')
        denom = w_probed if w_probed > 0 else 1.0
        A(f'<tr class="tot"><td colspan="5">sums · Σw_probed = {w_probed:.2f}</td>'
          f'<td>{fmt(fsum)}</td><td>{fmt(nsum)}</td></tr>'
          f'<tr class="tot"><td colspan="5">÷ Σw_probed</td>'
          f'<td class="{ev_class(fsum)}"><b>{fmt(fsum / denom)}</b></td><td><b>{fmt(nsum / denom)}</b></td></tr>')
        A('</table></details>')
    A('</section>')

    # ---------------- step 4: why ----------------
    A('<section id="s4"><h2><span class="n">4</span>Why this result</h2>')
    if correct:
        A(f'<p class="lead">APEX\'s weakest unit matched the unit we broke.</p>')
    elif picked is None:
        A(f'<p class="lead">APEX found <b>no failure evidence</b> that singles out any unit, so it names no culprit. '
          f'We broke <code>{E(gt)}</code> — below is every verdict the judge gave about it.</p>')
    else:
        A(f'<p class="lead">APEX blamed <code>{E(picked)}</code>, but we broke <code>{E(gt)}</code>. '
          f'Compare the damning assertions under each — judge for yourself whether they describe the same behaviour.</p>')
    A('<div class="why">')
    for uid in dict.fromkeys([u for u in (picked, gt) if u is not None]):
        info = scores[uid]
        worst = [a for a in info["assertions"] if a["polarity"] * (a["confidence"] - 0.5) < -1e-6][:5]
        if not worst:
            worst = info["assertions"][:5]
        A(f'<div class="card{" gtcard" if uid == gt else ""}"><div class="cardhead"><span class="chip k-{info["kind"]}">'
          f'<i>{info["kind"]}</i>{E(uid)}</span>{"<span class=gttag>ground truth</span>" if uid == gt else "<span class=picktag>APEX pick</span>"}</div>'
          f'<p class="small">failure {fmt(info["failure"])} · net {fmt(info["net"])} — its assertions and the judge\'s last verdict:</p><ul class="worst">')
        if not worst:
            A('<li class="muted">none</li>')
        for a in worst:
            v = last_verdict.get(a["id"])
            quote = (f'<div class="quote">judge (round {v[0]}, {"holds" if v[1] >= 1.0 else "fails" if v[1] <= 0.0 else f"scored {v[1]:.2f}"}): “{E(v[2])}”</div>'
                     if v and v[2] else "")
            cls = "bad" if a["polarity"] * (a["confidence"] - 0.5) < -1e-6 else "good"
            A(f'<li><b class="{cls}">p={a["confidence"]:.2f}</b> {E(a["assertion"])}{quote}</li>')
        A('</ul></div>')
    A('</div>')
    never = [u for u, i in scores.items() if i["n_probed"] == 0]
    A(f'<p class="small muted">Never probed at all: {", ".join(f"<code>{E(u)}</code>" for u in never) or "none"} '
      f'· total probes run: {trace["total_probes"]}</p></section>')

    body = "\n".join(h)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>APEX trace · {E(trace['fault_name'])}</title>
<style>{CSS}</style></head><body><main>{body}</main></body></html>"""


CSS = """
:root{--bg:#f7f7f5;--fg:#1c1c1a;--muted:#6b6b66;--card:#fff;--border:#e3e2dd;--accent:#2b59c3;
--good:#1f7a4a;--good-bg:#e4f3ea;--bad:#b3261e;--bad-bg:#fbe7e5;--gt:#b86e00;--gt-bg:#fff3de;
--agent:#2b59c3;--edge:#7a3fb3;--memory:#0f7c80;--tool:#8a5a13;--code:#f0efea}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ecebe6;--muted:#9a9993;--card:#1e1e1c;
--border:#34332f;--accent:#7ea0ff;--good:#6fcf97;--good-bg:#16301f;--bad:#ff8a80;--bad-bg:#3a1a18;
--gt:#ffb74d;--gt-bg:#33260f;--agent:#7ea0ff;--edge:#c49bf0;--memory:#5ed1d5;--tool:#e0b060;--code:#26251f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,system-ui,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 20px 80px}
h1{font-size:28px;margin:4px 0 18px;letter-spacing:-.01em}h2{font-size:22px;margin:0 0 6px;display:flex;gap:10px;align-items:center}
h2 small{font-weight:400;color:var(--muted);font-size:14px}h3{font-size:16px;margin:26px 0 8px}h4{font-size:14px;margin:20px 0 6px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.eyebrow{margin:0;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.08em}
.n{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:8px;background:var(--fg);color:var(--bg);font-size:15px}
section{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:26px 24px;margin:22px 0}
.lead{color:var(--muted);margin:4px 0 12px}code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:.88em}
pre{background:var(--code);padding:10px 12px;border-radius:8px;white-space:pre-wrap;word-break:break-word;font-size:12.5px;margin:6px 0;max-height:420px;overflow:auto}
.muted{color:var(--muted)}.small{font-size:13px}
nav{display:flex;flex-wrap:wrap;gap:6px;margin-top:14px}nav a{color:var(--fg);text-decoration:none;border:1px solid var(--border);padding:5px 11px;border-radius:999px;font-size:13px;background:var(--card)}
.verdict{display:flex;flex-wrap:wrap;align-items:center;gap:16px;padding:14px 18px;border-radius:12px;border:1px solid var(--border);background:var(--card)}
.verdict b{display:block;font-size:18px}.verdict .arrow{font-size:22px;color:var(--muted)}
.verdict .res{margin-left:auto;font-weight:700;padding:6px 12px;border-radius:8px}
.verdict.ok .res{background:var(--good-bg);color:var(--good)}.verdict.fail .res{background:var(--bad-bg);color:var(--bad)}
.lbl{display:block;font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin-bottom:2px}
.lbl.bad{color:var(--bad)}
.kv{display:grid;gap:6px;margin:8px 0}.kv div{display:flex;gap:10px;flex-wrap:wrap}.kv span{min-width:120px;color:var(--muted)}
.cards,.why{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}
.card{border:1px solid var(--border);border-radius:10px;padding:12px 14px;background:var(--bg)}
.card p{margin:6px 0}.cardhead{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.role{color:var(--muted);font-size:13px}.gtcard{border-color:var(--gt);background:var(--gt-bg)}
.gttag,.picktag{font-size:11px;font-weight:700;padding:2px 7px;border-radius:999px;margin-left:4px}
.gttag{background:var(--gt);color:#fff}.picktag{background:var(--accent);color:#fff}
.diff{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}
.chips,.unitsum{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}
.chip{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--border);border-radius:999px;padding:3px 10px;font-size:13px;background:var(--card);white-space:nowrap}
.chip i{font-style:normal;font-size:10px;text-transform:uppercase;letter-spacing:.05em;opacity:.75}
.chip.sm{padding:1px 7px;font-size:12px}.chip em{font-style:normal;font-size:12px}
.k-agent{border-color:var(--agent);color:var(--agent)}.k-edge{border-color:var(--edge);color:var(--edge)}
.k-memory{border-color:var(--memory);color:var(--memory)}.k-tool{border-color:var(--tool);color:var(--tool)}
.gtchip{box-shadow:0 0 0 2px var(--gt)}
details{border:1px solid var(--border);border-radius:10px;padding:8px 12px;margin:8px 0;background:var(--bg)}
details>summary{cursor:pointer;font-weight:600}details[open]>summary{margin-bottom:8px}
details.gtu{border-color:var(--gt)}.count{color:var(--muted);font-weight:400;font-size:13px}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--border);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12px;white-space:nowrap}
.pol{font-size:11px;font-weight:700;padding:1px 6px;border-radius:5px;white-space:nowrap}
.pol.pos{background:var(--good-bg);color:var(--good)}.pol.neg{background:var(--bad-bg);color:var(--bad)}
.good{color:var(--good)}.bad{color:var(--bad)}.zero{color:var(--muted)}
.round{border-top:1px dashed var(--border);padding-top:6px;margin-top:18px}
.probe{border-left:3px solid var(--accent);padding:8px 12px;margin:8px 0;background:var(--bg);border-radius:0 8px 8px 0}
.ptask{font-weight:600;margin-bottom:6px}.targets{margin:4px 0 0;padding-left:20px;font-size:13px}.targets li{margin:3px 0}
.targets li.prim{font-weight:600}
.split{margin:8px 0}.split .parent{font-weight:600}.split ul{margin:4px 0;font-size:13px}
.step{border:1px solid var(--border);border-radius:8px;padding:6px 10px;margin:6px 0;background:var(--card)}
.step.art{border-color:var(--memory)}.step.tool{border-color:var(--tool)}.stephead{font-size:12px;color:var(--muted)}
.judge td.evtxt{color:var(--muted);min-width:220px}.gtrow{background:var(--gt-bg)}
.formula{border:1px solid var(--border);border-radius:10px;padding:6px 16px;background:var(--bg)}
.bars{display:grid;gap:8px;margin:8px 0}.bar{display:grid;grid-template-columns:minmax(150px,230px) 1fr 70px;gap:10px;align-items:center}
.blabel{display:flex;align-items:center;flex-wrap:wrap;gap:4px}.btrack{height:14px;background:var(--code);border-radius:7px;overflow:hidden}
.bfill{height:100%;background:var(--bad);border-radius:7px}.bval{font-variant-numeric:tabular-nums;font-weight:600;text-align:right}
.bnet{grid-column:2/4;font-size:12px;margin-top:-6px}
.arith td:nth-child(n+2){font-variant-numeric:tabular-nums;white-space:nowrap}.unprobed td{opacity:.55}
.tot td{font-weight:600;border-bottom:none}
.na{font-size:11px;font-weight:700;padding:1px 6px;border-radius:5px;background:var(--code);color:var(--muted)}
.narow td{opacity:.6}
.quote{margin:4px 0 8px;padding:6px 9px;border-left:3px solid var(--muted);background:var(--code);color:var(--muted);font-size:12.5px;border-radius:0 6px 6px 0}.worst{padding-left:18px;margin:4px 0;font-size:13px}.worst li{margin:4px 0}
@media (max-width:600px){.bar{grid-template-columns:1fr 60px}.btrack{grid-column:1/3;grid-row:2}.bnet{grid-column:1/3}}
"""


def main() -> None:
    d = "outputs/trace"
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(d, "trace_*.json")))
    # newest trace per fault only
    latest = {}
    for p in sorted(paths):
        t = json.load(open(p))
        latest[t["fault_name"]] = (p, t)
    rows = []
    for name, (p, t) in sorted(latest.items()):
        page = f"{name}.html"
        with open(os.path.join(d, page), "w") as f:
            f.write(render(t))
        final = next(s for s in t["stages"] if s["stage"] == "final")
        picked, tied, _ = pick_culprit(final["unit_scores"])
        label = picked if picked else ("tie: " + ", ".join(tied) if tied else "none (no failure evidence)")
        rows.append((name, t["ground_truth"], label, picked == t["ground_truth"], page, os.path.basename(p)))
        print(f"rendered {p} -> {os.path.join(d, page)}")
    items = "".join(
        f'<a class="tr" href="{E(page)}"><span class="tn">{E(n)}</span>'
        f'<span>ground truth <b>{E(gt)}</b></span><span>APEX picked <b>{E(pk)}</b></span>'
        f'<span class="res {"ok" if ok else "fail"}">{"✓ correct" if ok else "✗ not detected"}</span>'
        f'<span class="src muted">{E(src)}</span></a>'
        for n, gt, pk, ok, page, src in rows)
    index = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>APEX traces</title>
<style>{CSS}
.tr{{display:grid;grid-template-columns:1.4fr 1fr 1fr auto;gap:10px;align-items:center;padding:14px 16px;
border:1px solid var(--border);border-radius:12px;background:var(--card);margin:10px 0;color:var(--fg);text-decoration:none}}
.tr:hover{{border-color:var(--accent)}}.tn{{font-weight:700}}.src{{grid-column:1/-1;font-size:12px}}
.res{{font-weight:700;padding:4px 10px;border-radius:8px}}.res.ok{{background:var(--good-bg);color:var(--good)}}
.res.fail{{background:var(--bad-bg);color:var(--bad)}}
@media (max-width:640px){{.tr{{grid-template-columns:1fr}}}}</style></head>
<body><main><p class="eyebrow">APEX · single-fault walkthroughs</p><h1>Traces</h1>
<p class="lead">One faulted workflow per page — input, rubric, every probe, every verdict, and the scoring arithmetic.</p>
{items}</main></body></html>"""
    with open(os.path.join(d, "index.html"), "w") as f:
        f.write(index)
    print(f"index -> {os.path.join(d, 'index.html')}")


if __name__ == "__main__":
    main()

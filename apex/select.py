"""Localization: choose the weak unit(s) from the scored rubric.

Scoring is arithmetic (see RubricTree.unit_scores); selection is agentic. The examiner
is given every unit's score together with the assertions and evidence behind it, and
returns a ranked list of the units it holds responsible. This mirrors the rest of APEX,
where the examiner also decides when an assertion is resolved or should be expanded, and
it yields a ranked set rather than a single name -- several units can be implicated at
once, and a single-culprit answer is ill-posed when distinct repairs would each fix the
workflow.

`rule_select` is the cheaper arithmetic alternative kept for the ablation: take the worst
unit, setting aside an edge or tool whose badness a unit it depends on already accounts
for (see localize()).
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from apex.localize import localize

SYSTEM = """You are diagnosing an agentic workflow. You are given every evaluatable unit of the
workflow -- its agents, the channels along which their work is handed on, the shared memory, and
the tools through which they act -- together with the assertions tested about each unit, how often
each held, and the evidence the judge recorded.

Identify which unit or units are weak. Reason about what kind of unit each piece of evidence
implicates:
- an AGENT is weak when the work it produces is itself poor, missing or hollow;
- a TOOL is weak when content submitted to it does not reach the shared solution intact;
- a CHANNEL is weak when one unit's work never reaches the unit that needed it, so that unit
  proceeds in ignorance of it;
- MEMORY is weak when what was stored is not what is later available.

A unit that merely suffered the consequences of another unit's weakness is not itself weak: prefer
the unit that explains the others. Read the observations, not only the counts: when several units
fail, ask which failure came first and would account for the rest (a channel that withheld work
explains a downstream agent redoing it; a tool whose calls never took effect explains an agent whose
work never landed; memory that dropped entries explains agents that lacked earlier work). In
particular:
- if an agent's own output is complete but its turn left the shared solution unchanged, or its work
  never reached the solution, the weak unit is the TOOL it acts through, not the agent;
- if a unit lacks the contributions of SEVERAL earlier units, or entries arrive cut short, the weak
  unit is the shared MEMORY; if exactly one pair of units fails to see each other's work while the
  other units do see it, the weak unit is the CHANNEL between that pair;
- an agent is weak when the work in its own output is itself hollow, wrong or missing.
Always name at least one unit: the one the evidence implicates most. Rank the units you implicate, most likely first, and include a
unit only if the evidence supports it."""

PROMPT = """UNITS AND EVIDENCE:

{table}

Respond with valid JSON only:
{{"ranked_units": ["most likely unit id", "..."], "reason": "one sentence"}}"""


def _structure(unit_scores: dict) -> str:
    """How many channels show failures: the one fact that separates a single weak channel
    (one pair affected) from weak memory (every pair affected)."""
    edges = [u for u, i in unit_scores.items() if i.get("kind") == "edge"]
    failing = [u for u in edges if unit_scores[u].get("failure", 0) < -1e-9]
    if not edges:
        return ""
    return (f"CHANNELS WITH FAILED ASSERTIONS: {len(failing)} of {len(edges)}"
            f" ({', '.join(failing) or 'none'}).\n\n")


def _table(unit_scores: dict) -> str:
    """Rank by FAILURE, not net health.

    `net` sums all evidence, so an assertion that holds cancels one that fails: a unit with
    one damning failure and one unrelated success can look average. `failure` sums only the
    negative evidence, so a success can never mask a failure -- which is what localization
    needs. Both are shown, since the judge should see that a unit is otherwise healthy.
    """
    rows = []
    for unit, info in sorted(unit_scores.items(), key=lambda kv: kv[1]["failure"]):
        rows.append(f"- {unit}  [{info['kind']}]  failure={info['failure']:+.3f}  "
                    f"overall={info['net']:+.3f}  (failure is 0 when nothing about the unit "
                    f"failed; more negative = stronger evidence against it)")
        for a in info.get("assertions", []):
            held, n = a.get("n_holds", 0), a.get("n_verdicts", 0)
            rows.append(f"      held in {held:.0f}/{n} probes | {a['assertion']}")
            # What the judge actually saw, for assertions that did not hold every time:
            # the selector needs it to tell a unit that caused a problem from one that
            # merely suffered its consequences.
            if n and held < n:
                for obs in a.get("observations", [])[-2:]:
                    rows.append(f"          observed -> {obs}")
    return "\n".join(rows)


def judge_select(unit_scores: dict, llm: Any, top_k: int = 3) -> dict:
    """Ask the examiner which units are weak. Returns {"ranked", "reason"}."""
    if not unit_scores:
        return {"ranked": [], "reason": "no units scored"}
    response = llm.invoke([SystemMessage(content=SYSTEM),
                           HumanMessage(content=PROMPT.format(table=_structure(unit_scores) + _table(unit_scores)))])
    raw = re.sub(r"^```(?:json)?|```$", "", str(response.content).strip(), flags=re.M).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {"ranked": [], "reason": "unparseable response"}
    ranked = [u for u in data.get("ranked_units", []) if u in unit_scores][:top_k]
    if not ranked:                       # never return an empty diagnosis
        ranked = [min(unit_scores, key=lambda u: unit_scores[u]["failure"])]
    return {"ranked": ranked, "reason": str(data.get("reason", ""))}


def rule_select(unit_scores: dict, users: Optional[dict] = None) -> dict:
    """Arithmetic alternative (ablation): the single worst unit, or none if tied."""
    culprit = localize({u: -i["failure"] for u, i in unit_scores.items()},
                       {u: i["kind"] for u, i in unit_scores.items()},
                       users=users)["culprit"]
    return {"ranked": [culprit] if culprit else [], "reason": "worst net score"}

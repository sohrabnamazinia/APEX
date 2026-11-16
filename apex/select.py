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
import os
import re
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from apex.localize import localize

# The selector's instructions, in the four parts that the ablations remove one at a time.
_INTRO = """You are diagnosing an agentic workflow. You are given every evaluatable unit of the
workflow -- its agents, the channels along which their work is handed on, the shared memory, and
the tools through which they act -- together with the assertions tested about each unit, how often
each held, and the evidence the judge recorded.

Identify which unit or units are weak. """

_KINDS = """Reason about what kind of unit each piece of evidence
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
work never landed; memory that dropped entries explains agents that lacked earlier work). """

_RULES = """In
particular:
- if an agent's own output is complete but its turn left the shared solution unchanged, or its work
  never reached the solution, the weak unit is the TOOL it acts through, not the agent;
- if a unit lacks the contributions of SEVERAL earlier units, or entries arrive cut short, the weak
  unit is the shared MEMORY; if exactly one pair of units fails to see each other's work while the
  other units do see it, the weak unit is the CHANNEL between that pair;
- an agent is weak when the work in its own output is itself hollow, wrong or missing.
"""

_FORCED = """Always name at least one unit: the one the evidence implicates most. Rank the units you implicate, most likely first, and include a
unit only if the evidence supports it."""

# Closing instructions that let the selector name no unit (see experiments/abstain.py).
_ABSTAIN = {
    "plain": """If the evidence does not show any unit to be weak, return an empty list. Otherwise
rank the units you implicate, most likely first, and include a unit only if the evidence supports
it.""",
    "consistent": """A workflow can be healthy. A single assertion that failed once among probes that
otherwise held is not enough to call a unit weak. Name a unit only if the evidence against it is
consistent across probes; if no unit meets that bar, return an empty list. Otherwise rank the units
you implicate, most likely first.""",
    "explained": """A workflow can be healthy, and an examination of a healthy workflow still records
some failed assertions. Name a unit only if you can state what is weak about it and the recorded
observations show it; if you cannot do that for any unit, return an empty list. Otherwise rank the
units you implicate, most likely first.""",
}

SYSTEM = _INTRO + _KINDS + _RULES + _FORCED

# A fact about how workflows execute that the selector needs to read a missing tool call.
ENGINE_NOTE = ("A unit does not choose whether its tool runs: the workflow applies the tool to the "
               "unit's output on every turn.")


def system_prompt(abstain: str = "") -> str:
    """The selector's instructions under the current ablation, if any.

    `APEX_ABLATION=localizer_no_rules` drops the list of symptoms; `localizer_plain` also drops
    the description of what each kind of unit looks like when it is weak. `abstain` picks a
    closing that allows an empty answer.
    """
    ablation = os.environ.get("APEX_ABLATION", "")
    close = _ABSTAIN[abstain] if abstain else _FORCED
    if ablation == "localizer_plain":
        return _INTRO + close
    if ablation == "localizer_no_rules":
        return _INTRO + _KINDS.rstrip() + "\n" + close
    return _INTRO + _KINDS + _RULES + close

PROMPT = """UNITS AND EVIDENCE:

{table}

Respond with valid JSON only:
{{"ranked_units": ["most likely unit id", "..."], "reason": "one sentence"}}"""


UNOBSERVED_FAILURE = -0.5   # the failure evidence of an assertion that failed in every probe


def mark_unobserved_tools(unit_scores: dict) -> dict:
    """Record a tool that was never observed in use as failing evidence about that tool.

    An assertion about a tool can be judged only when the tool runs. If none of a tool's
    assertions received a verdict in the whole examination while other units were judged,
    no unit's content ever passed through the tool, so it did not take effect in any probe.
    That observation is recorded with the evidence of an assertion that failed in every
    probe. The failure score of every unit is computed as before.
    """
    judged = any(i.get("n_probed", 0) > 0 for i in unit_scores.values())
    marked = {}
    for unit, info in unit_scores.items():
        if (judged and info.get("kind") == "tool" and info.get("assertions")
                and info.get("n_probed", 0) == 0):
            info = {**info, "failure": UNOBSERVED_FAILURE, "net": UNOBSERVED_FAILURE,
                    "unobserved": True}
        marked[unit] = info
    return marked


def _structure(unit_scores: dict) -> str:
    """How many channels show failures: the one fact that separates a single weak channel
    (one pair affected) from weak memory (every pair affected)."""
    edges = [u for u, i in unit_scores.items() if i.get("kind") == "edge"]
    failing = [u for u in edges if unit_scores[u].get("failure", 0) < -1e-9]
    lines = ""
    if edges:
        lines += (f"CHANNELS WITH FAILED ASSERTIONS: {len(failing)} of {len(edges)}"
                  f" ({', '.join(failing) or 'none'}).\n")
    unobserved = [u for u, i in unit_scores.items() if i.get("unobserved")]
    if unobserved:
        # Units do not choose whether their tool runs (the engine applies it to their output on
        # every turn), so an observation that a unit "did not invoke" such a tool is about the
        # tool. The selector is told so; otherwise it reads the missing call as the unit's fault.
        it = "it" if len(unobserved) == 1 else "them"
        lines += (f"TOOLS NEVER OBSERVED IN USE: {', '.join(unobserved)}. No call to {it} appears "
                  f"in any probe, so no unit's content reached the shared solution through {it}. "
                  f"{ENGINE_NOTE} A unit observed not to have invoked such a tool therefore "
                  f"had no working tool to invoke.\n")
    return lines + "\n" if lines else ""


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
        if info.get("unobserved"):
            rows.append("      never observed in use: none of its assertions could be judged in "
                        "any probe, because no unit's content passed through this tool")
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


def judge_select(unit_scores: dict, llm: Any, top_k: int = 3, abstain: str = "") -> dict:
    """Ask the examiner which units are weak. Returns {"ranked", "reason"}.

    With `abstain` set to one of the closings in `_ABSTAIN`, the examiner may name no unit and
    an empty ranking is returned as it is.
    """
    if not unit_scores:
        return {"ranked": [], "reason": "no units scored"}
    unit_scores = mark_unobserved_tools(unit_scores)
    response = llm.invoke([SystemMessage(content=system_prompt(abstain)),
                           HumanMessage(content=PROMPT.format(table=_structure(unit_scores) + _table(unit_scores)))])
    raw = re.sub(r"^```(?:json)?|```$", "", str(response.content).strip(), flags=re.M).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {"ranked": [], "reason": "unparseable response"}
    ranked = [u for u in data.get("ranked_units", []) if u in unit_scores][:top_k]
    if not ranked and not abstain:       # never return an empty diagnosis unless allowed to
        ranked = [min(unit_scores, key=lambda u: unit_scores[u]["failure"])]
    return {"ranked": ranked, "reason": str(data.get("reason", ""))}


def rule_select(unit_scores: dict, users: Optional[dict] = None) -> dict:
    """Arithmetic alternative (ablation): the single worst unit, or none if tied."""
    unit_scores = mark_unobserved_tools(unit_scores)
    culprit = localize({u: -i["failure"] for u, i in unit_scores.items()},
                       {u: i["kind"] for u, i in unit_scores.items()},
                       users=users)["culprit"]
    return {"ranked": [culprit] if culprit else [], "reason": "worst net score"}

"""Who&When baselines -- automated failure attribution (Zhang et al., ICML 2025).

Passive, post-hoc attribution: given a single execution trajectory (a "failure log"),
identify which agent (and which step) is responsible for the failure. Three methods from
the paper:

  - all_at_once  : one LLM call over the whole log -> (agent, step)
  - step_by_step : scan steps incrementally, stop at the first decisive error
  - binary_search: halve the log repeatedly to localize the step

These operate on the target workflow's trajectory τ (the same object AXE produces) -- never
on APEX's internal machinery. They run on the same examiner LLM as APEX.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

from apex.models import Trajectory

# --- shared -----------------------------------------------------------------


@dataclass
class Attribution:
    method: str
    agent: Optional[str]   # predicted failure-responsible agent id
    step: Optional[int]    # predicted 1-indexed decisive error step
    reason: str = ""


def _steps_text(traj: Trajectory, lo: int = 0, hi: Optional[int] = None) -> str:
    hi = len(traj.steps) if hi is None else hi
    lines = []
    for i in range(lo, hi):
        s = traj.steps[i]
        lines.append(f"[Step {i + 1}] agent={s.agent_id} type={s.step_type}\n{s.content}")
    return "\n\n".join(lines)


def _agents(traj: Trajectory) -> list[str]:
    seen: list[str] = []
    for s in traj.steps:
        if s.agent_id not in seen:
            seen.append(s.agent_id)
    return seen


def _complete(llm: Any, system: str, user: str) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage
    return llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())


_SYSTEM = """You are an expert at debugging LLM multi-agent systems. You analyze an execution
log of a multi-agent workflow that FAILED to fully solve its task, and you identify which
agent is most responsible for the failure and at which step the decisive error occurred.
Reason carefully about each agent's actions, then answer. Respond with valid JSON only."""


# --- 1. all-at-once ---------------------------------------------------------


def all_at_once(traj: Trajectory, task: str, llm: Any) -> Attribution:
    agents = _agents(traj)
    user = f"""TASK THE WORKFLOW WAS SOLVING:
{task}

AGENTS IN THE SYSTEM: {agents}

FULL EXECUTION LOG:
{_steps_text(traj)}

Identify the single agent most responsible for the failure and the step of the decisive
error. Return JSON only:
{{"agent": "<agent_id>", "step": <int>, "reason": "<brief>"}}"""
    try:
        d = _parse_json(_complete(llm, _SYSTEM, user))
        return Attribution("all_at_once", d.get("agent"), _as_int(d.get("step")), d.get("reason", ""))
    except Exception as e:
        return Attribution("all_at_once", None, None, f"parse error: {e}")


def all_at_once_multi(trajs: list, tasks: list, llm: Any) -> Attribution:
    """All-at-once over several executions of the same workflow, one log per run.

    Gives the post-hoc method as many executions as an APEX examination spends, so a
    comparison with APEX separates the value of choosing probes from the value of more runs.
    """
    agents: list[str] = []
    for t in trajs:
        agents += [a for a in _agents(t) if a not in agents]
    runs = "\n\n".join(f"===== RUN {r + 1} =====\nTASK: {task}\n\n{_steps_text(t)}"
                        for r, (t, task) in enumerate(zip(trajs, tasks)))
    user = f"""The same workflow was executed on {len(trajs)} tasks. Its outputs fall short of
what the tasks require, and the cause is the same weakness in every run.

AGENTS IN THE SYSTEM: {agents}

EXECUTION LOGS:
{runs}

Identify the single agent most responsible for the failures. Return JSON only:
{{"agent": "<agent_id>", "reason": "<brief>"}}"""
    try:
        d = _parse_json(_complete(llm, _SYSTEM, user))
        return Attribution("all_at_once_multi", d.get("agent"), None, d.get("reason", ""))
    except Exception as e:
        return Attribution("all_at_once_multi", None, None, f"parse error: {e}")


# --- 2. step-by-step --------------------------------------------------------


def step_by_step(traj: Trajectory, task: str, llm: Any) -> Attribution:
    """Walk the log prefix by prefix; stop at the first step judged a decisive error."""
    for i in range(len(traj.steps)):
        user = f"""TASK THE WORKFLOW WAS SOLVING:
{task}

EXECUTION LOG UP TO THE CURRENT STEP:
{_steps_text(traj, 0, i + 1)}

Does the CURRENT step (Step {i + 1}, agent={traj.steps[i].agent_id}) contain a decisive
error that would cause the workflow to fail? Return JSON only:
{{"error_here": true|false, "reason": "<brief>"}}"""
        try:
            d = _parse_json(_complete(llm, _SYSTEM, user))
        except Exception:
            continue
        if d.get("error_here") is True:
            return Attribution("step_by_step", traj.steps[i].agent_id, i + 1, d.get("reason", ""))
    return Attribution("step_by_step", None, None, "no decisive error found")


# --- 3. binary-search -------------------------------------------------------


def binary_search(traj: Trajectory, task: str, llm: Any) -> Attribution:
    lo, hi = 0, len(traj.steps)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        user = f"""TASK THE WORKFLOW WAS SOLVING:
{task}

EXECUTION LOG SEGMENT (Steps {lo + 1}–{mid}):
{_steps_text(traj, lo, mid)}

Does the decisive error that causes the failure occur within THIS segment (Steps {lo + 1}–{mid})?
Return JSON only: {{"error_in_segment": true|false}}"""
        try:
            d = _parse_json(_complete(llm, _SYSTEM, user))
            in_seg = bool(d.get("error_in_segment"))
        except Exception:
            in_seg = False
        if in_seg:
            hi = mid
        else:
            lo = mid
    step = lo
    agent = traj.steps[step].agent_id if step < len(traj.steps) else None
    return Attribution("binary_search", agent, step + 1, "binary-search localized")


def _as_int(v) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


METHODS = {
    "all_at_once": all_at_once,
    "step_by_step": step_by_step,
    "binary_search": binary_search,
}


def attribute(traj: Trajectory, task: str, llm: Any, method: str = "all_at_once") -> Attribution:
    return METHODS[method](traj, task, llm)

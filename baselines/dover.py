"""DoVer -- intervention-driven failure attribution (Ma et al., ICLR 2026).

Post-hoc attribution (Who&When, `baselines/whowhen.py`) stops at a hypothesis about which
agent and step caused a failure. DoVer tests that hypothesis by acting on it: it edits the
message at the suspected step, replays the run from there, and keeps the hypothesis only if
the edited run recovers. Its stages, as implemented here on AXE:

  hypothesize  one examiner call over the recorded failed log proposes up to k ranked
               hypotheses (agent, step, rationale), adapting the all-at-once prompt;
  intervene    one examiner call per hypothesis writes the message the suspected agent
               should have sent at that turn, a targeted replacement of its output;
  replay       the perturbed workflow is re-executed on the same task: turns before the
               suspected one are answered from the recorded log, the suspected turn with the
               intervention, and later turns live by the workflow model;
  validate     the final solutions of the failed run and of each replay are graded; a
               hypothesis is validated when most of its replays beat the failed run by at
               least `MARGIN`.

The final attribution is the validated hypothesis with the largest recovery, falling back to
the first-ranked hypothesis when none is validated.

The original system edits orchestrator messages in Magentic-One through AGDebugger
checkpoints. AXE workflows have no orchestrator, so the intervention replaces the suspected
agent's own message, and the replay restores state by feeding the recorded messages back
through the engine (every agent turn is exactly one model call, and tools and memory are
deterministic given those messages). The method sees only the task, the workflow's agent
descriptions and the recorded log.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Any, Callable, Optional

from langchain_core.messages import AIMessage

from apex.models import AgentNode, ExecutionStep, Trajectory
from axe.engine import AXEEngine
from axe.memory import SharedMemory
from baselines.whowhen import _agents, _as_int, _complete, _parse_json, _steps_text

# A replay recovers when its score exceeds the failed run's score by at least this much on the
# grader's 0-10 scale (20% of the range, DoVer's progress threshold). Fixed before any run.
MARGIN = 2.0


@dataclass
class Hypothesis:
    agent: str
    step: int                       # 1-indexed `output` step of the intervened turn
    reason: str = ""
    intervention: str = ""
    replay_scores: list = field(default_factory=list)
    replay_score: Optional[float] = None
    validated: bool = False


@dataclass
class DoVerResult:
    agent: Optional[str]
    step: Optional[int]
    base_score: float
    hypotheses: list
    faithful: bool          # the fully scripted replay reproduced the recorded log exactly


# --- replay -----------------------------------------------------------------


class _ScriptedLLM:
    """Answers the first calls from a script and delegates every later call to `llm`."""

    def __init__(self, llm: Any, script: list[str]) -> None:
        self.llm = llm
        self.script = script
        self.calls = 0

    @property
    def scripting(self) -> bool:
        return self.calls < len(self.script)

    def invoke(self, messages: list) -> Any:
        i = self.calls
        self.calls += 1
        if i < len(self.script):
            return AIMessage(content=self.script[i])
        return self.llm.invoke(messages)


class _ReplayEngine(AXEEngine):
    """AXE with an agent's output fault suspended on scripted turns.

    A recorded message already carries the fault, and an intervention is the corrected
    message itself, so neither may be corrupted again. Every other part of the perturbation
    (memory, channels, tool permissions, faults on turns that run live) stays in force.
    """

    def _act(self, node: AgentNode, probe: str, mem: SharedMemory,
             steps: list[ExecutionStep]) -> None:
        if not self.llm.scripting:
            super()._act(node, probe, mem, steps)
            return
        fault, node.fault = node.fault, None
        try:
            super()._act(node, probe, mem, steps)
        finally:
            node.fault = fault


def recorded_outputs(traj: Trajectory) -> list[str]:
    """The agents' messages in turn order: one per model call of the recorded run."""
    return [s.content for s in traj.steps if s.step_type == "output"]


def replay(workflow: Any, task: str, script: list[str], llm: Any) -> Trajectory:
    """Re-execute `workflow` on `task` with the first turns answered from `script`."""
    return _ReplayEngine(workflow, _ScriptedLLM(llm, script)).run(task, exam_id="dover")


# --- hypotheses ---------------------------------------------------------------


_SYSTEM = """You are an expert at debugging LLM multi-agent systems. You analyze an execution
log of a multi-agent workflow that FAILED to fully solve its task, and you identify which
agent is responsible for the failure and at which step the decisive error occurred.
Reason carefully about each agent's actions, then answer. Respond with valid JSON only."""


def hypothesize(traj: Trajectory, task: str, llm: Any, k: int = 3) -> list[Hypothesis]:
    """Up to k ranked (agent, step) hypotheses, each pointing at an agent's message."""
    agents = _agents(traj)
    user = f"""TASK THE WORKFLOW WAS SOLVING:
{task}

AGENTS IN THE SYSTEM: {agents}

FULL EXECUTION LOG:
{_steps_text(traj)}

Propose up to {k} distinct hypotheses about where the failure originates, most likely first.
Each hypothesis names the agent responsible and the step of its message (a step of type
`output`) that contains the decisive error. Each hypothesis will be tested by correcting that
message and re-running the workflow from that point. Return JSON only:
{{"hypotheses": [{{"agent": "<agent_id>", "step": <int>, "reason": "<brief>"}}]}}"""
    d = _parse_json(_complete(llm, _SYSTEM, user))
    out: list[Hypothesis] = []
    seen: set = set()
    for h in d.get("hypotheses", []):
        step = _output_step(traj, h.get("agent"), _as_int(h.get("step")))
        if step is None or step in seen:
            continue
        seen.add(step)
        out.append(Hypothesis(agent=traj.steps[step - 1].agent_id, step=step,
                              reason=str(h.get("reason", ""))))
    return out[:k]


def _output_step(traj: Trajectory, agent: Optional[str], step: Optional[int]) -> Optional[int]:
    """Resolve a hypothesis to the 1-indexed `output` step of one of `agent`'s turns.

    A turn runs from a `context_seen` step to the next one. The hypothesis maps to the
    agent's turn that contains `step`, else to its latest turn before `step`, else to its
    first turn.
    """
    turns: list[tuple[int, int]] = []       # (first step, output step), 1-indexed
    for i, s in enumerate(traj.steps):
        if s.step_type == "context_seen" or not turns:
            turns.append((i + 1, 0))
        if s.step_type == "output" and turns[-1][1] == 0:
            turns[-1] = (turns[-1][0], i + 1)
    own = [(first, out) for first, out in turns
           if out and traj.steps[out - 1].agent_id == agent]
    if not own:
        return None
    before = [out for first, out in own if step is not None and first <= step]
    return before[-1] if before else own[0][1]


# --- interventions ------------------------------------------------------------


_INTERVENE_SYSTEM = """You are an expert at debugging LLM multi-agent systems. You are given a
failed execution of a multi-agent workflow and a hypothesis about which agent's message caused
the failure. You write an intervention: the corrected message that agent should have sent at
that point, which will replace its original message when the run is replayed from there.
Make a targeted correction: fix the error the hypothesis identifies so that the run can
succeed, keep the rest of the original message as it is, and stay within the agent's role and
output format."""


def intervene(traj: Trajectory, task: str, hyp: Hypothesis, role: str, llm: Any) -> str:
    """The replacement message for the hypothesised agent at the hypothesised turn."""
    user = f"""TASK THE WORKFLOW WAS SOLVING:
{task}

THE AGENT TO CORRECT: {hyp.agent}
ITS ROLE AND INSTRUCTIONS:
{role}

EXECUTION LOG UP TO AND INCLUDING ITS MESSAGE (Step {hyp.step}):
{_steps_text(traj, 0, hyp.step)}

HYPOTHESIS: the decisive error is in Step {hyp.step} ({hyp.agent}'s message).
{hyp.reason}

Write the complete corrected message that {hyp.agent} should have produced at Step {hyp.step}.
It replaces the original message verbatim and must follow the agent's output format (for
example, a single fenced code block when the agent is asked for one). Output only the message."""
    return _complete(llm, _INTERVENE_SYSTEM, user).strip()


# --- the full loop ------------------------------------------------------------


def diagnose(
    traj: Trajectory,
    task: str,
    make_workflow: Callable[[], Any],
    roles: dict,
    examiner: Any,
    workflow_llm: Any,
    grade: Callable[[str, str], float],
    k: int = 3,
    replays: int = 1,
) -> DoVerResult:
    """Hypothesize, intervene, replay and validate; return the final attribution.

    `make_workflow` returns a fresh copy of the (perturbed) workflow that produced `traj`,
    `roles` maps agent id to its role description, and `grade(task, solution)` scores a
    final solution from 0 to 10.
    """
    outputs = recorded_outputs(traj)
    base = replay(make_workflow(), task, outputs, workflow_llm)
    base_score = grade(task, base.meta["solution"])
    faithful = _signature(base) == _signature(traj)
    hyps = hypothesize(traj, task, examiner, k)
    for h in hyps:
        h.intervention = intervene(traj, task, h, roles.get(h.agent, ""), examiner)
        turn = sum(1 for s in traj.steps[:h.step] if s.step_type == "output") - 1
        script = outputs[:turn] + [h.intervention]
        h.replay_scores = [grade(task, replay(make_workflow(), task, script,
                                              workflow_llm).meta["solution"])
                           for _ in range(replays)]
        h.replay_score = mean(h.replay_scores)
        wins = sum(s >= base_score + MARGIN for s in h.replay_scores)
        h.validated = wins * 2 > replays
    valid = [h for h in hyps if h.validated]
    best = max(valid, key=lambda h: h.replay_score) if valid else (hyps[0] if hyps else None)
    return DoVerResult(agent=best.agent if best else None, step=best.step if best else None,
                       base_score=base_score, hypotheses=hyps, faithful=faithful)


def _signature(traj: Trajectory) -> list[tuple]:
    return [(s.agent_id, s.step_type, s.content) for s in traj.steps]


def to_json(result: DoVerResult) -> list[dict]:
    return [{"agent": h.agent, "step": h.step, "reason": h.reason,
             "base_score": result.base_score, "replay_score": h.replay_score,
             "replay_scores": h.replay_scores, "validated": h.validated}
            for h in result.hypotheses]


from __future__ import annotations

import math
import os
import uuid
from dataclasses import dataclass, field
from typing import Optional


def _betacf(a: float, b: float, x: float, maxit: int = 300, eps: float = 3e-14) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    fpmin = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c; c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c; c = c if abs(c) > fpmin else fpmin
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b) = P(X <= x) for X ~ Beta(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _binary_entropy(q: float) -> float:
    q = max(1e-9, min(1 - 1e-9, q))
    return -q * math.log2(q) - (1 - q) * math.log2(1 - q)


# An assertion is resolved once we are this sure about whether it holds or fails.
RESOLVE_PROB = 0.9
RESOLVE_UNCERTAINTY = _binary_entropy(RESOLVE_PROB)   # ≈ 0.469


@dataclass
class AgentNode:
    id: str
    role: str
    description: str
    # Optional execution fields consumed by AXE (the execution engine).
    # `system_prompt` fully specifies the reasoning unit's behavior (including any
    # planted fault); when empty, AXE falls back to role + description.
    # `tools` names the external tools (C_ext) this unit may invoke.
    system_prompt: str = ""
    tools: list[str] = field(default_factory=list)
    # Optional controlled fault applied by AXE to this unit's raw output before anyone --
    # `blocked_from` names units whose contributions this unit can no longer see: a severed
    # edge (experiments only), since an edge here is the path by which work reaches a unit.
    blocked_from: list = field(default_factory=list)
    # tools, other units, or the judge -- sees it (see axe/faults.py). Used only to create
    # ground truth for experiments; never shown to the examiner.
    fault: Optional[dict] = None


@dataclass
class WorkflowGraph:
    nodes: list[AgentNode]
    edges: list[dict]  # [{"from": id, "to": id}]


@dataclass
class TaskSpec:
    goal: str
    constraints: list[str]
    success_criteria: list[str]


@dataclass
class ExecutionContext:
    internal: dict
    external: dict


@dataclass
class EvaluatableUnit:
    """A structural part of W that a weakness can be localized to.

    Units are a deterministic typed readout of W -- never a separate input:
        units(W) = agents (V) ∪ edges (E) ∪ memory (C_int) ∪ tools (C_ext)
    """

    id: str
    kind: str  # agent | edge | memory | tool
    description: str


@dataclass
class WorkflowDefinition:
    graph: WorkflowGraph
    task: TaskSpec
    context: ExecutionContext
    # Coordination protocol AXE uses to schedule the reasoning units.
    #   "chain" -- topological single pass over the edges (e.g. Planner->Coder->Verifier)
    #   "graph" -- mesh: every unit acts each round, up to `max_iterations` rounds
    topology: str = "chain"
    max_iterations: int = 1
    # Optional: a workflow whose tools are not the built-in set carries its own registry.
    tool_registry: Optional[object] = None

    def to_summary(self) -> str:
        nodes_desc = "\n".join(
            f"  - {n.id} ({n.role}): {n.description}" for n in self.graph.nodes
        )
        edges_desc = "\n".join(
            f"  - {e['from']} → {e['to']}" for e in self.graph.edges
        )
        constraints = "\n".join(f"  - {c}" for c in self.task.constraints)
        criteria = "\n".join(f"  - {c}" for c in self.task.success_criteria)
        return (
            f"WORKFLOW GRAPH:\nAgents:\n{nodes_desc}\nEdges:\n{edges_desc}\n\n"
            f"TASK:\nGoal: {self.task.goal}\nConstraints:\n{constraints}\n"
            f"Success Criteria:\n{criteria}\n\n"
            f"EXECUTION CONTEXT:\n"
            f"  Internal: {self.context.internal}\n"
            f"  External: {self.context.external}"
        )

    def units(self) -> list[EvaluatableUnit]:
        """Enumerate units(W) = agents ∪ edges ∪ memory ∪ tools, deterministically.

        Bidirectional edge pairs are merged into a single communication channel
        (a↔b) since they describe one handoff channel rather than two units.
        """
        out: list[EvaluatableUnit] = []

        for n in self.graph.nodes:
            out.append(EvaluatableUnit(n.id, "agent", f"{n.role}: {n.description}"))

        declared = {(e.get("from"), e.get("to")) for e in self.graph.edges
                    if e.get("from") and e.get("to")}
        seen: set[frozenset] = set()
        for src, dst in sorted(declared):
            key = frozenset((src, dst))
            if key in seen:
                continue
            seen.add(key)
            if (dst, src) in declared:
                out.append(EvaluatableUnit(f"{src}<->{dst}", "edge",
                                           f"bidirectional communication channel between {src} and {dst}"))
            else:
                out.append(EvaluatableUnit(f"{src}->{dst}", "edge",
                                           f"handoff from {src} to {dst}"))

        if self.context.internal:
            mem_type = self.context.internal.get("memory_type", "shared")
            out.append(EvaluatableUnit("memory", "memory",
                                       f"internal execution context / {mem_type} memory"))

        for t in (self.context.external or {}).get("tools", []):
            out.append(EvaluatableUnit(str(t), "tool", f"external tool '{t}'"))

        return out


@dataclass
class ExecutionStep:
    agent_id: str
    step_type: str  # message | output
    content: str


@dataclass
class Trajectory:
    exam_id: str
    steps: list[ExecutionStep]
    # Engine-side metadata (e.g. which injected faults actually fired). Deliberately NOT
    # rendered by to_text(), so the examiner never sees it.
    meta: dict = field(default_factory=dict)

    def to_text(self) -> str:
        lines = []
        for i, step in enumerate(self.steps):
            lines.append(f"[Step {i + 1}] agent={step.agent_id} type={step.step_type}")
            lines.append(step.content)
            lines.append("")
        return "\n".join(lines)


@dataclass
class RubricNode:
    id: str
    assertion: str
    confidence: float = 0.5
    evidence: list[str] = field(default_factory=list)
    components: list[str] = field(default_factory=list)
    children: list[RubricNode] = field(default_factory=list)
    parent_id: Optional[str] = None
    depth: int = 0
    # --- structural attribution & scoring metadata ---
    # `unit` is the evaluatable unit this assertion belongs to. It is structural
    # (assigned when the assertion is created), never inferred by the judge.
    unit: Optional[str] = None
    unit_kind: Optional[str] = None
    # `polarity` = +1 if the assertion states a DESIRABLE property, -1 if it states
    # an undesirable/failure property. Tagged at generation; read ONLY by the final
    # evaluator. The examination loop is polarity-blind (entropy is symmetric).
    polarity: int = 1
    # `weight` = how important this assertion is for judging its unit (0..1).
    weight: float = 1.0
    # --- accumulated evidence (Beta posterior over the assertion's truth rate) ---
    # Starts at Beta(1, 1) -- no evidence. Each applicable judge verdict s ∈ [0, 1] adds s to
    # the "for" count and (1 − s) to the "against" count, so evidence ACCUMULATES instead of
    # being overwritten: one verdict moves the belief, consistent verdicts sharpen it.
    pos_ev: float = 1.0
    neg_ev: float = 1.0
    n_verdicts: int = 0
    # --- resolution (agentic) ---
    # A node is resolved when the EXAMINER decides further probing would not change the belief
    # (see node 2). Resolving pins `confidence` to 1.0 (the assertion holds) or 0.0 (it fails);
    # an unresolved node keeps the running belief. There is no numeric resolve threshold: the
    # examiner reads the verdict history and decides.
    resolved: bool = False
    resolution_reason: str = ""
    # Per-verdict audit trail: {"round", "exam_id", "verdict", "evidence"}. Drives the expansion /
    # resolution decision and the per-unit diagnosis reported to the user.
    verdict_history: list[dict] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def prob_true(self) -> float:
        """Posterior probability that the assertion holds more often than not, P(p > 0.5).

        Depends on BOTH the direction and the amount of evidence: a single strong verdict
        reaches at most 0.75; about three consistent verdicts are needed to pass 0.9.
        Nodes whose confidence was set directly (no verdicts) fall back to that confidence.
        """
        if self.n_verdicts == 0:
            return self.confidence
        return 1.0 - beta_cdf(0.5, self.pos_ev, self.neg_ev)

    @property
    def uncertainty(self) -> float:
        """Entropy of "does this assertion hold?" -- 1.0 with no evidence, -> 0 when decided."""
        if os.environ.get("APEX_ABLATION") == "mean_entropy":
            # Ablation: entropy of the posterior mean, which depends on the ratio of verdicts
            # but not on how many there are.
            return _binary_entropy(self.pos_ev / (self.pos_ev + self.neg_ev))
        return _binary_entropy(self.prob_true)

    @property
    def is_resolved(self) -> bool:
        return self.resolved

    def add_verdict(self, score: float, *, round_number: int = 0, exam_id: str = "",
                    evidence: str = "") -> None:
        """Accumulate one applicable judge verdict (truth score in [0, 1]) and record it."""
        score = min(1.0, max(0.0, float(score)))
        self.pos_ev += score
        self.neg_ev += 1.0 - score
        self.n_verdicts += 1
        self.confidence = self.pos_ev / (self.pos_ev + self.neg_ev)
        self.verdict_history.append({
            "round": round_number, "exam_id": exam_id,
            "verdict": "holds" if score >= 0.5 else "fails", "evidence": evidence,
        })

    def record_observation(self, round_number: int, exam_id: str, evidence: str) -> None:
        """Note what a probe saw without changing the belief.

        A claim the judge could not settle in this probe -- typically one about consistency,
        which needs something earlier to compare against -- still produced an observation.
        Recording it is what lets a later probe settle the claim; without it the assertion
        is not-applicable forever, having never been given anything to compare with.
        """
        if evidence:
            self.verdict_history.append({
                "round": round_number, "exam_id": exam_id,
                "verdict": "not_applicable", "evidence": evidence,
            })

    def resolve(self, holds: bool, reason: str = "") -> None:
        """Close this assertion: the examiner judged the evidence conclusive.

        Confidence is pinned to the extreme, so a resolved assertion counts in full at final
        scoring while an unresolved one contributes only as far as its evidence goes.
        """
        self.resolved = True
        self.confidence = 1.0 if holds else 0.0
        self.resolution_reason = reason

    @property
    def health(self) -> float:
        """How GOOD this assertion's belief is for the workflow (polarity-aware).

        `confidence` is belief the assertion is TRUE. For a negatively-phrased
        assertion, being true is bad -- so health flips.
        """
        return self.confidence if self.polarity >= 0 else 1.0 - self.confidence



@dataclass
class RubricTree:
    root: RubricNode

    def all_leaves(self) -> list[RubricNode]:
        result: list[RubricNode] = []

        def walk(node: RubricNode) -> None:
            if node.is_leaf:
                result.append(node)
            for child in node.children:
                walk(child)

        walk(self.root)
        return result

    def unresolved_leaves(self) -> list[RubricNode]:
        return [n for n in self.all_leaves() if not n.is_resolved]

    def get(self, node_id: str) -> Optional[RubricNode]:
        def walk(node: RubricNode) -> Optional[RubricNode]:
            if node.id == node_id:
                return node
            for child in node.children:
                found = walk(child)
                if found:
                    return found
            return None

        return walk(self.root)

    def leaves_by_unit(self) -> dict[str, list[RubricNode]]:
        """Group leaf assertions by the evaluatable unit they belong to (structural)."""
        out: dict[str, list[RubricNode]] = {}
        for leaf in self.all_leaves():
            if leaf.unit:
                out.setdefault(leaf.unit, []).append(leaf)
        return out

    def unit_scores(self, eps: float = 1e-6) -> dict[str, dict]:
        """Final evaluator: score each evaluatable unit from its leaf assertions.

        This is the ONLY place polarity is read. For each assertion we form the signed
        evidence relative to the no-evidence point (0.5):

            evidence_i = polarity_i * (p_i - 0.5)

        so that  +  = good news, -  = bad news, and 0 = never probed (contributes nothing).
        Critically, centering at 0.5 is what lets a *positive* assertion with LOW confidence
        register as a red flag; a raw p*w*polarity product can never go negative.

        Two aggregates are reported:
          * failure  = sum of only the NEGATIVE evidence  (successes cannot cancel failures)
                       -> the localization signal; more negative = weaker unit
          * net      = sum of ALL evidence                 (overall health; can cancel)

        Both are normalized by the weight of the PROBED assertions only, so never-probed
        assertions neither dilute nor penalize a unit.
        """
        out: dict[str, dict] = {}
        for unit, leaves in self.leaves_by_unit().items():
            # "Probed" = received at least one applicable verdict. (Not "confidence moved off
            # 0.5": verdicts that balance out, e.g. one holds + one fails, still count.)
            probed = [l for l in leaves if l.n_verdicts > 0 or abs(l.confidence - 0.5) > eps]
            w_probed = sum(max(0.0, l.weight) for l in probed)

            failure_raw = sum(
                max(0.0, l.weight) * min(0.0, l.polarity * (l.confidence - 0.5)) for l in leaves
            )
            net_raw = sum(
                max(0.0, l.weight) * (l.polarity * (l.confidence - 0.5)) for l in leaves
            )
            denom = w_probed if w_probed > 0 else 1.0

            out[unit] = {
                "failure": failure_raw / denom,   # <= 0 ; the culprit signal
                "net": net_raw / denom,           # overall health, may cancel
                "failure_raw": failure_raw,
                "net_raw": net_raw,
                "kind": leaves[0].unit_kind,
                "n_assertions": len(leaves),
                "n_probed": len(probed),
                "weakest": min(l.health for l in leaves),
                "assertions": [
                    {"id": l.id, "assertion": l.assertion, "confidence": round(l.confidence, 4),
                     "polarity": l.polarity, "weight": l.weight, "health": round(l.health, 4),
                     "n_verdicts": l.n_verdicts,
                     "n_holds": round(l.pos_ev - 1.0, 4), "n_fails": round(l.neg_ev - 1.0, 4),
                     "evidence": round(l.polarity * (l.confidence - 0.5), 4),
                     "observations": [f"{v.get('verdict')}: {str(v.get('evidence', ''))[:280]}"
                                      for v in (getattr(l, "verdict_history", None) or [])
                                      if isinstance(v, dict) and v.get("evidence")
                                      and v.get("verdict") != "not_applicable"][-2:]}
                    for l in sorted(leaves, key=lambda x: x.polarity * (x.confidence - 0.5))
                ],
            }
        # weakest first = most negative failure evidence
        return dict(sorted(out.items(), key=lambda kv: kv[1]["failure"]))

    def sync_internal_confidences(self) -> None:
        """Roll up a display value for internal nodes as the mean of children HEALTH.

        Internal nodes are organizational: they carry no belief of their own. With
        mixed-polarity assertions, averaging raw confidence would be meaningless, so
        we average health and mark the node positive so confidence == health for it.
        """
        def update(node: RubricNode) -> None:
            for child in node.children:
                update(child)
            if not node.is_leaf and node.children:
                node.polarity = 1
                node.confidence = sum(c.health for c in node.children) / len(node.children)

        update(self.root)

    def to_dict(self) -> dict:
        def node_to_dict(n: RubricNode) -> dict:
            return {
                "id": n.id,
                "assertion": n.assertion,
                "confidence": round(n.confidence, 4),
                "uncertainty": round(n.uncertainty, 4),
                "resolved": n.is_resolved,
                "unit": n.unit,
                "unit_kind": n.unit_kind,
                "polarity": n.polarity,
                "weight": n.weight,
                "health": round(n.health, 4),
                "n_verdicts": n.n_verdicts,
                "pos_ev": round(n.pos_ev, 4),
                "neg_ev": round(n.neg_ev, 4),
                "prob_true": round(n.prob_true, 4),
                "components": n.components,
                "evidence": n.evidence,
                "children": [node_to_dict(c) for c in n.children],
            }

        return node_to_dict(self.root)


@dataclass
class ExamQuestion:
    id: str
    task_description: str
    target_assertion_ids: list[str]
    expected_behavior: str


@dataclass
class AssertionMapping:
    assertion_id: str
    assertion_text: str
    associated_components: list[str]
    final_confidence: float


@dataclass
class APEXRound:
    round_number: int
    exam_questions: list[ExamQuestion]
    trajectories: list[Trajectory]
    assertion_updates: dict[str, float]
    # One record per (probe, targeted assertion): the judge's raw truth score and the
    # belief update it caused. Used for tracing/visualisation; not read by the loop.
    judgments: list = field(default_factory=list)


@dataclass
class APEXOutput:
    rubric_tree: RubricTree
    mappings: list[AssertionMapping]
    rounds: list[APEXRound]
    total_exams_run: int
    workflow_summary: str
    # M : unit -> {score, assertions...}, the headline diagnosis (weakest unit first)
    unit_scores: dict = field(default_factory=dict)

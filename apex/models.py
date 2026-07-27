from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Optional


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
class WorkflowDefinition:
    graph: WorkflowGraph
    task: TaskSpec
    context: ExecutionContext
    # Coordination protocol AXE uses to schedule the reasoning units.
    #   "chain" — topological single pass over the edges (e.g. Planner→Coder→Verifier)
    #   "graph" — mesh: every unit acts each round, up to `max_iterations` rounds
    topology: str = "chain"
    max_iterations: int = 1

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


@dataclass
class ExecutionStep:
    agent_id: str
    step_type: str  # message | output
    content: str


@dataclass
class Trajectory:
    exam_id: str
    steps: list[ExecutionStep]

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

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def uncertainty(self) -> float:
        p = max(1e-9, min(1 - 1e-9, self.confidence))
        return -p * math.log2(p) - (1 - p) * math.log2(1 - p)

    @property
    def is_resolved(self) -> bool:
        # Resolved when entropy < 0.97, i.e. confidence has moved at least
        # ~12 points from maximum-uncertainty (0.5) in either direction.
        # Practically: conf >= 0.62 (assertion holds) or conf <= 0.38 (fails).
        return self.uncertainty < 0.97

    def update_confidence(self, score: float, alpha: float = 0.4) -> None:
        self.confidence = (1 - alpha) * self.confidence + alpha * score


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

    def sync_internal_confidences(self) -> None:
        def update(node: RubricNode) -> None:
            for child in node.children:
                update(child)
            if not node.is_leaf and node.children:
                node.confidence = sum(c.confidence for c in node.children) / len(node.children)

        update(self.root)

    def to_dict(self) -> dict:
        def node_to_dict(n: RubricNode) -> dict:
            return {
                "id": n.id,
                "assertion": n.assertion,
                "confidence": round(n.confidence, 4),
                "uncertainty": round(n.uncertainty, 4),
                "resolved": n.is_resolved,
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


@dataclass
class APEXOutput:
    rubric_tree: RubricTree
    mappings: list[AssertionMapping]
    rounds: list[APEXRound]
    total_exams_run: int
    workflow_summary: str

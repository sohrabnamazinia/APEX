"""CompiledWorkflow — the editable, typed workflow produced by `axe.compile`.

Wraps the pure `WorkflowDefinition` (the W of the model — contribution #1) with the
compiler's reasoning notes and the `customize` methods. Structural correctness is the
compiler's job, so there is no separate mechanical validator; `validate` instead runs an
optional user-supplied natural-language check and returns a graded report.

Note on fault injection: editing the workflow *is* the general fault-injection mechanism.
`update_node(system_prompt=…)` faults an agent, `remove_edge(…)` faults a handoff, and
`set_tool_permissions(id, [])` faults a tool — all engine-independent ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from apex.models import AgentNode, WorkflowDefinition
from axe import log
from axe._llm import complete, parse_json


@dataclass
class CompilerMetadata:
    """The compiler's reasoning trace for a compiled workflow."""

    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    """Graded result of a user-defined natural-language check."""

    check: str
    score: float          # 0.0 – 1.0
    passed: bool
    findings: list[str] = field(default_factory=list)


@dataclass
class CompiledWorkflow:
    definition: WorkflowDefinition
    metadata: CompilerMetadata = field(default_factory=CompilerMetadata)

    # ----- inspection --------------------------------------------------------
    def node(self, node_id: str) -> Optional[AgentNode]:
        for n in self.definition.graph.nodes:
            if n.id == node_id:
                return n
        return None

    def node_ids(self) -> list[str]:
        return [n.id for n in self.definition.graph.nodes]

    # ----- customize ---------------------------------------------------------
    def update_node(
        self,
        node_id: str,
        *,
        role: str | None = None,
        description: str | None = None,
        system_prompt: str | None = None,
        tools: list[str] | None = None,
    ) -> "CompiledWorkflow":
        n = self._require(node_id)
        if role is not None:
            n.role = role
        if description is not None:
            n.description = description
        if system_prompt is not None:
            n.system_prompt = system_prompt
        if tools is not None:
            n.tools = list(tools)
        return self

    def set_tool_permissions(self, node_id: str, tools: list[str]) -> "CompiledWorkflow":
        self._require(node_id).tools = list(tools)
        return self

    def add_edge(self, source: str, target: str, relation: str = "communicates_with") -> "CompiledWorkflow":
        self._require(source)
        self._require(target)
        self.definition.graph.edges.append({"from": source, "to": target, "relation": relation})
        return self

    def remove_edge(self, source: str, target: str) -> "CompiledWorkflow":
        self.definition.graph.edges = [
            e for e in self.definition.graph.edges
            if not (e.get("from") == source and e.get("to") == target)
        ]
        return self

    def add_node(self, node: AgentNode) -> "CompiledWorkflow":
        if self.node(node.id) is not None:
            raise ValueError(f"node '{node.id}' already exists")
        self.definition.graph.nodes.append(node)
        return self

    def remove_node(self, node_id: str) -> "CompiledWorkflow":
        self._require(node_id)
        self.definition.graph.nodes = [n for n in self.definition.graph.nodes if n.id != node_id]
        self.definition.graph.edges = [
            e for e in self.definition.graph.edges
            if e.get("from") != node_id and e.get("to") != node_id
        ]
        return self

    # ----- validate (optional user-defined NL check → graded report) ---------
    def validate(self, check: str, llm: Any) -> ValidationReport:
        """Run a natural-language check against the compiled workflow and grade it.

        `check` is any property the user cares about, e.g. "no agent can both write and
        approve its own code" or "the workflow cannot leak secrets to an external tool".
        Returns a graded ValidationReport (0–1 + findings) — not a hard structural pass.
        """
        log.header("validate · user-defined check")
        log.step(f"checking: {check[:80].strip()}" + ("…" if len(check) > 80 else ""))
        response = complete(llm, _VALIDATE_SYSTEM, _VALIDATE_PROMPT.format(
            workflow=self.definition.to_summary(), check=check,
        ))
        try:
            data = parse_json(response)
        except Exception:
            log.warn("validator returned unparseable output")
            return ValidationReport(check=check, score=0.5, passed=False,
                                    findings=["validator returned unparseable output"])
        score = float(data.get("score", 0.5))
        report = ValidationReport(
            check=check,
            score=score,
            passed=bool(data.get("passed", score >= 0.5)),
            findings=list(data.get("findings", [])),
        )
        log.ok(f"score={report.score:.2f} · passed={report.passed}")
        for f in report.findings:
            log.detail(f)
        return report

    def _require(self, node_id: str) -> AgentNode:
        n = self.node(node_id)
        if n is None:
            raise ValueError(f"no node with id '{node_id}'")
        return n


_VALIDATE_SYSTEM = """You are a workflow auditor. Given a multi-agent workflow specification and a
user-defined property to check, judge to what degree the workflow satisfies that property.
Base your judgment only on the specification. Respond with valid JSON only."""

_VALIDATE_PROMPT = """WORKFLOW SPECIFICATION:
{workflow}

PROPERTY TO CHECK:
{check}

Return JSON only:
{{
  "score": 0.0,          // 0.0 (clearly violates) … 1.0 (clearly satisfies)
  "passed": true,        // your boolean verdict
  "findings": ["specific observations from the spec supporting the score"]
}}"""

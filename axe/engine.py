"""AXE -- Agentic eXecution Engine.

AXE is a reference executor for the workflow model W=(G,T,C,τ): given any workflow
definition (a typed agent graph G, a task T, and an execution context C of shared memory
+ tools), AXE runs it and returns the realized temporal trajectory τ. It is deliberately
independent of any particular workflow -- the same engine runs a single-agent chain or a
multi-agent mesh purely from the spec -- which is what lets APEX examine arbitrary
workflows through a single `Exec(W, probe) -> τ` interface.

Design goals: one LLM call per unit-turn (cheap), no hidden per-workflow logic, and a
trajectory whose steps map back onto the evaluatable units of W (agents, memory, tools).
"""
from __future__ import annotations

import copy
import difflib
from collections import deque
from typing import Any

from apex.models import AgentNode, ExecutionStep, Trajectory, WorkflowDefinition
from axe import log
from axe._llm import complete
from axe.faults import apply_output_fault
from axe.memory import SharedMemory
from axe.tools import ToolRegistry


# Cap on the per-turn diff recorded in the trajectory (keeps the examiner prompt bounded).
DIFF_CHAR_LIMIT = 3000


def _as_definition(workflow: Any) -> WorkflowDefinition:
    """Accept either a raw WorkflowDefinition or a CompiledWorkflow (duck-typed)."""
    return getattr(workflow, "definition", workflow)


class AXEEngine:
    """Executes a WorkflowDefinition and records its trajectory."""

    def __init__(
        self,
        workflow: WorkflowDefinition,
        llm: Any,
        tools: ToolRegistry | None = None,
    ) -> None:
        wf = _as_definition(workflow)
        self.wf = wf
        self.llm = llm
        self.tools = tools or ToolRegistry.default()
        self.units: list[AgentNode] = list(wf.graph.nodes)
        self.topology = getattr(wf, "topology", "chain")
        self.max_iterations = max(1, getattr(wf, "max_iterations", 1))

    # ----- public API --------------------------------------------------------
    def run(self, probe: str, exam_id: str = "probe") -> Trajectory:
        unit_ids = [n.id for n in self.units]
        log.header(f"execute · topology={self.topology} · units={unit_ids}")
        log.step(f"task: {probe[:80].strip()}" + ("..." if len(probe) > 80 else ""))
        mem = SharedMemory()
        # Controlled memory fault (experiments only), declared in the workflow's internal
        # context. Recorded in trajectory meta, never shown to the judge.
        mem_fault = (getattr(self.wf, "context", None) and
                     (self.wf.context.internal or {}).get("fault"))
        if mem_fault:
            mem.fault = dict(mem_fault)
        steps: list[ExecutionStep] = []
        self._injections: list[dict] = []
        if self.topology == "graph":
            self._run_graph(probe, mem, steps)
        else:
            self._run_chain(probe, mem, steps)
        if mem.fault and (mem.dropped or mem.truncated):
            self._injections.append({"unit": "memory", "type": mem.fault.get("type"),
                                     "dropped": mem.dropped, "truncated": mem.truncated,
                                     "fired": True})
        log.done(f"execution complete - {len(steps)} trajectory steps")
        return Trajectory(exam_id=exam_id, steps=steps, meta={"injections": self._injections,
                                                               "solution": mem.get_artifact("solution") or ""})

    # ----- topologies --------------------------------------------------------
    def _run_chain(self, probe: str, mem: SharedMemory, steps: list[ExecutionStep]) -> None:
        for node in self._topo_order():
            self._act(node, probe, mem, steps)

    def _run_graph(self, probe: str, mem: SharedMemory, steps: list[ExecutionStep]) -> None:
        for iteration in range(self.max_iterations):
            before = mem.get_artifact("solution")
            for node in self.units:
                self._act(node, probe, mem, steps)
            # Convergence: a full round that leaves the shared artifact unchanged ends the run.
            if iteration > 0 and mem.get_artifact("solution") == before:
                break

    # ----- a single reasoning-unit turn -------------------------------------
    def _act(
        self, node: AgentNode, probe: str, mem: SharedMemory, steps: list[ExecutionStep]
    ) -> None:
        log.step(f"[{node.id}] ({node.role}) thinking...")
        system = self._unit_system(node)
        user = self._unit_user(probe, node, mem)

        # Record WHAT THIS UNIT WAS GIVEN before it speaks. Without this the trajectory cannot
        # distinguish a unit that ignored earlier work from one that never received it -- which is
        # exactly the distinction an edge (channel) fault turns on.
        seen = [e.unit_id for e in mem.transcript
                if e.unit_id not in set(getattr(node, "blocked_from", []) or [])]
        missing = [e.unit_id for e in mem.transcript if e.unit_id not in seen]
        ctx = ("this unit's context contained prior work from: "
               + (", ".join(dict.fromkeys(seen)) if seen else "(nothing yet)"))
        if missing:
            ctx += ("; NOT shown to this unit (work by these units existed but did not reach it): "
                    + ", ".join(dict.fromkeys(missing)))
        steps.append(ExecutionStep(agent_id=node.id, step_type="context_seen", content=ctx))

        output = complete(self.llm, system, user)

        # Controlled fault (experiments only): corrupt the unit's raw output BEFORE anything
        # else sees it, so the fault is guaranteed to exist. Recorded in trajectory meta only.
        if node.fault:
            output, record = apply_output_fault(output, node.fault)
            if record:
                self._injections.append({"unit": node.id, **record})

        steps.append(ExecutionStep(agent_id=node.id, step_type="output", content=output))
        mem.append(node.id, node.role, output)
        log.ok(f"[{node.id}] produced {len(output)} chars")

        # Tool interaction (external context C_ext).
        #
        # A unit can change the shared solution ONLY by using a tool it is permitted to use.
        # If no tool applies this turn -- because the unit has no permitted tools, or because
        # its only tool does not apply (e.g. create_code once a solution already exists) --
        # the unit is a PASS-THROUGH: it still reasons and speaks, but the solution it
        # received is handed on byte-identical. There is deliberately no fallback that lifts
        # code out of a unit's reply: such a fallback would let a unit bypass its own tool
        # permissions (it silently turned "revoke this unit's tool" into a no-op fault, and let
        # a creator overwrite everyone's work in later rounds).
        before = mem.get_artifact("solution")
        tool = self._select_tool(node, mem)
        if tool is not None:
            result = self.tools.apply(tool, mem, output)
            log.detail(f"tool {tool} → {result}")
            steps.append(
                ExecutionStep(agent_id=node.id, step_type="tool_result", content=f"{tool} → {result}")
            )
            # What a tool returns is an observation the rest of the workflow needs. Without
            # this, a unit downstream of a retrieval tool never sees what was retrieved and
            # can only work from what the calling unit happened to restate.
            mem.append(node.id, f"{node.role} · {tool}", result)
        else:
            log.detail("no applicable tool → solution passed through UNCHANGED")

        # Always record what this turn did to the shared artifact, so non-contribution is
        # visible evidence rather than an absence of evidence.
        after = mem.get_artifact("solution")
        if after == before:
            delta_desc = "solution UNCHANGED by this turn"
        else:
            n_before = before.count(chr(10)) + 1 if before else 0
            n_after = after.count(chr(10)) + 1 if after else 0
            diff = "\n".join(difflib.unified_diff(
                (before or "").splitlines(), (after or "").splitlines(),
                fromfile="solution (before this turn)", tofile="solution (after this turn)",
                lineterm="", n=1))
            if len(diff) > DIFF_CHAR_LIMIT:
                diff = diff[:DIFF_CHAR_LIMIT] + f"\n... [diff truncated, {len(diff) - DIFF_CHAR_LIMIT} more chars]"
            delta_desc = f"solution CHANGED by this turn ({n_before} -> {n_after} lines)\n{diff}"
        steps.append(
            ExecutionStep(agent_id=node.id, step_type="artifact_state", content=delta_desc)
        )

    def _select_tool(self, node: AgentNode, mem: SharedMemory) -> str | None:
        """Pick the code tool a unit should invoke this turn, from its declared tools.

        Mirrors a role division (create when there is no solution yet, otherwise revise)
        without paying for a separate function-calling round-trip.
        """
        if not node.tools:
            return None
        has_solution = bool(mem.get_artifact("solution"))
        if not has_solution and "create_code" in node.tools and self.tools.has("create_code"):
            return "create_code"
        # Once a solution exists, never re-create it (that would wipe others' work in a
        # mesh) -- prefer a revise/other tool the unit is permitted to use.
        for name in node.tools:
            if name == "create_code":
                continue
            if self.tools.has(name):
                return name
        return None

    # ----- prompt construction ----------------------------------------------
    def _unit_system(self, node: AgentNode) -> str:
        if node.system_prompt:
            return node.system_prompt
        return f"You are the '{node.role}' agent in a multi-agent workflow. {node.description}"

    def _unit_user(self, probe: str, node: AgentNode, mem: SharedMemory) -> str:
        parts = [f"TASK:\n{probe}"]
        blocked = set(getattr(node, "blocked_from", []) or [])
        context, withheld = mem.render(blocked_units=blocked)
        if withheld:
            # Record the severed edge so the manipulation check can verify it fired.
            self._injections.append({"unit": node.id, "type": "cut_edge",
                                     "blocked": sorted(blocked), "withheld": withheld,
                                     "fired": True})
        if context:
            parts.append(f"WORK SO FAR (shared context from other units):\n{context}")
        return "\n\n".join(parts)

    # ----- graph utilities ---------------------------------------------------
    def _topo_order(self) -> list[AgentNode]:
        """Topological order of units from the edges (Kahn's algorithm).

        Falls back to declaration order if the graph has cycles or no edges.
        """
        ids = [n.id for n in self.units]
        by_id = {n.id: n for n in self.units}
        indeg = {i: 0 for i in ids}
        adj: dict[str, list[str]] = {i: [] for i in ids}
        for e in self.wf.graph.edges:
            src, dst = e.get("from"), e.get("to")
            if src in by_id and dst in by_id:
                adj[src].append(dst)
                indeg[dst] += 1

        queue = deque([i for i in ids if indeg[i] == 0])
        order: list[str] = []
        while queue:
            cur = queue.popleft()
            order.append(cur)
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    queue.append(nxt)

        if len(order) != len(ids):  # cycle -> fall back to declaration order
            return list(self.units)
        return [by_id[i] for i in order]


def run_workflow(
    workflow: Any,
    probe: str,
    llm: Any,
    exam_id: str = "probe",
    tools: ToolRegistry | None = None,
) -> Trajectory:
    """Convenience wrapper: Exec(W, probe) -> τ. Accepts W or a CompiledWorkflow."""
    return AXEEngine(workflow, llm, tools=tools).run(probe, exam_id=exam_id)


def execute(
    workflow: Any,
    task_input: str,
    llm: Any,
    exam_id: str = "probe",
    tools: ToolRegistry | None = None,
) -> Trajectory:
    """axe.execute: run a compiled (or raw) workflow on a task input, returning τ.

    The workflow is reusable -- call this repeatedly with different `task_input`s without
    recompiling.
    """
    return run_workflow(workflow, task_input, llm, exam_id=exam_id, tools=tools)


def variant(workflow: Any, unit_id: str | None = None, *, system_prompt: str | None = None) -> Any:
    """Return a deep-cloned workflow variant with a controlled change applied.

    The baseline `workflow` is left untouched, so experiments can compare baseline vs.
    variant (the applied change is the engine-independent ground truth for weakness
    localization). Passing `unit_id` + `system_prompt` rewrites that one unit's prompt;
    for edge/tool/memory changes, take the clone this returns and use the CompiledWorkflow
    customize methods (remove_edge / set_tool_permissions / ...). Accepts a WorkflowDefinition
    or a CompiledWorkflow.
    """
    clone = copy.deepcopy(workflow)
    if unit_id is not None and system_prompt is not None:
        for node in _as_definition(clone).graph.nodes:
            if node.id == unit_id:
                node.system_prompt = system_prompt
                return clone
        raise ValueError(f"variant: no unit with id '{unit_id}' in workflow")
    return clone

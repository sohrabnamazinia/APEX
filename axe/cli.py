"""Interactive AXE shell -- `python -m axe`.

Starts a persistent session (like a server staying up) that holds one workflow in memory.
You compile or load a workflow once, then run commands against it: inspect, customize,
validate, and execute on task after task. Every command narrates what it does through the
AXE logger.
"""
from __future__ import annotations

import cmd
import json
import os
from datetime import datetime

import axe
from axe import log


class AXEShell(cmd.Cmd):
    intro = (
        "\n╔══════════════════════════════════════════════════════════╗\n"
        "║  AXE - Agentic eXecution Engine (interactive session)     ║\n"
        "╚══════════════════════════════════════════════════════════╝\n"
        "Compile or load a workflow, then execute tasks on it.\n"
        "`help` lists commands · `help <command>` shows its description + an example · `quit` exits.\n"
    )
    prompt = "axe> "

    def __init__(self) -> None:
        super().__init__()
        self.workflow = None
        self.tools = ["create_code", "revise_code"]
        self._examiner = None
        self._worker = None

    # ----- lazy LLMs ---------------------------------------------------------
    def _ex(self):
        if self._examiner is None:
            from apex.llm import get_examiner_llm
            self._examiner = get_examiner_llm()
        return self._examiner

    def _wk(self):
        if self._worker is None:
            from apex.llm import get_workflow_llm
            self._worker = get_workflow_llm()
        return self._worker

    def _need_wf(self) -> bool:
        if self.workflow is None:
            print("No workflow loaded. Use `compile <description>` or `load <path.json>` first.")
            return False
        return True

    # ----- commands ----------------------------------------------------------
    def do_compile(self, arg: str) -> None:
        """Build a workflow from a plain-English description (one compiler LLM call).
        With no argument, prompts for a multi-line description (end with a blank line).
        Example:  compile A planner plans, a coder writes Python, a reviewer checks bugs. Pipeline."""
        desc = arg.strip()
        if not desc:
            print("Enter description; finish with an empty line:")
            lines: list[str] = []
            while True:
                try:
                    line = input("... ")
                except EOFError:
                    break
                if not line.strip():
                    break
                lines.append(line)
            desc = "\n".join(lines).strip()
        if not desc:
            print("Nothing to compile.")
            return
        # Human in the loop: the compiler asks before guessing anything structural.
        def _ask(question: str, default: str) -> str:
            suffix = f" [{default}]" if default else ""
            try:
                return input(f"  ? {question}{suffix}\n    > ")
            except EOFError:
                return ""

        self.workflow = axe.compile(desc, tools=self.tools, llm=self._ex(), ask=_ask)

    def do_load(self, arg: str) -> None:
        """Load a workflow spec from a JSON file (no LLM call).
        Example:  load marble/coding_workflow.json"""
        path = arg.strip()
        if not path:
            print("usage: load <path.json>")
            return
        from marble.interface import _load_workflow as load_workflow
        from axe.workflow import CompiledWorkflow
        self.workflow = CompiledWorkflow(definition=load_workflow(path))
        log.done(f"loaded workflow from {path}")
        self.do_show("")

    def do_show(self, arg: str) -> None:
        """Print the current workflow: units, edges, topology, and compiler metadata.
        Example:  show"""
        if not self._need_wf():
            return
        wf = self.workflow.definition
        print(f"\nWorkflow  topology={wf.topology}  max_iterations={wf.max_iterations}")
        print(f"Goal: {wf.task.goal}")
        print("Units:")
        for n in wf.graph.nodes:
            print(f"  - {n.id} ({n.role})  tools={n.tools}")
        print("Edges:", [(e.get('from'), e.get('to')) for e in wf.graph.edges])
        meta = self.workflow.metadata
        if meta.assumptions:
            print("Assumptions:", meta.assumptions)
        if meta.warnings:
            print("Warnings:", meta.warnings)
        print()

    def do_execute(self, arg: str) -> None:
        """Run the current workflow on a task input; prints the trajectory + final solution.
        Example:  execute Implement is_prime(n)."""
        if not self._need_wf():
            return
        task = arg.strip()
        if not task:
            print("usage: execute <task>")
            return
        wf = self.workflow.definition
        print("Units:", ", ".join(f"{n.id} ({n.role})" for n in wf.graph.nodes))
        traj = axe.execute(self.workflow, task, self._wk())

        # Final output = extracted code if any, else the terminal unit's last output.
        outputs = [s for s in traj.steps if s.step_type == "output"]
        final = axe.extract_code("\n".join(s.content for s in traj.steps)) or (
            outputs[-1].content if outputs else ""
        )

        print("\n── trajectory (previews) ──")
        for s in traj.steps:
            preview = s.content.strip().replace("\n", " ")[:100]
            print(f"  [{s.agent_id} · {s.step_type}] {preview}...")

        path = self._save_run(task, traj, final)
        print("\n── final output ──")
        print(final[:1500] + ("\n...(truncated - full text in the saved file)" if len(final) > 1500 else ""))
        print(f"\nfull run saved → {path}")
        print()

    def _save_run(self, task: str, traj, final: str) -> str:
        """Persist the full run (workflow + task + complete trajectory) to outputs/."""
        out_dir = os.path.join("outputs", "axe_runs")
        os.makedirs(out_dir, exist_ok=True)
        wf = self.workflow.definition
        path = os.path.join(out_dir, f"run_{datetime.now():%Y%m%d_%H%M%S}.json")
        data = {
            "task": task,
            "workflow": {
                "topology": wf.topology,
                "goal": wf.task.goal,
                "units": [
                    {"id": n.id, "role": n.role, "tools": n.tools, "system_prompt": n.system_prompt}
                    for n in wf.graph.nodes
                ],
                "edges": wf.graph.edges,
            },
            "trajectory": [
                {"agent_id": s.agent_id, "step_type": s.step_type, "content": s.content}
                for s in traj.steps
            ],
            "final_output": final,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path

    def do_prompt(self, arg: str) -> None:
        """Customize one unit's system prompt (unit id and text separated by '::').
        Example:  prompt verifier :: Check every edge case and reject on any doubt."""
        if not self._need_wf():
            return
        if "::" not in arg:
            print("usage: prompt <unit_id> :: <new system prompt>")
            return
        unit_id, new_prompt = (p.strip() for p in arg.split("::", 1))
        try:
            self.workflow.update_node(unit_id, system_prompt=new_prompt)
            log.done(f"updated system prompt of '{unit_id}'")
        except ValueError as e:
            print(e)

    def do_validate(self, arg: str) -> None:
        """Grade the workflow against a natural-language property; prints score + findings.
        Example:  validate No agent may both write and approve its own code."""
        if not self._need_wf():
            return
        check = arg.strip()
        if not check:
            print("usage: validate <property to check>")
            return
        self.workflow.validate(check, self._ex())

    def do_tools(self, arg: str) -> None:
        """Show or set the tool names available at compile time (space- or comma-separated).
        Example:  tools create_code revise_code run_code"""
        if arg.strip():
            self.tools = [t.strip() for t in arg.replace(",", " ").split() if t.strip()]
        print("available tools:", self.tools)

    def do_verbose(self, arg: str) -> None:
        """Turn AXE progress logging on or off.
        Example:  verbose off"""
        on = arg.strip().lower() not in ("off", "false", "0", "no")
        axe.set_verbose(on)
        print(f"verbose logging: {'on' if on else 'off'}")

    def do_quit(self, arg: str) -> bool:
        """Exit the session.
        Example:  quit"""
        print("bye.")
        return True

    do_EOF = do_quit

    def emptyline(self) -> None:  # don't repeat last command on empty line
        pass


def main() -> None:
    try:
        AXEShell().cmdloop()
    except KeyboardInterrupt:
        print("\nbye.")


if __name__ == "__main__":
    main()

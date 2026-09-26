"""MARBLE coding benchmark, adapted for APEX/AXE.

Reuses MARBLE's *data* only (100 SRDD-derived coding tasks + the 3-agent developer team);
the team is expressed as a single workflow `W` that AXE executes and APEX diagnoses.

- `coding_workflow.json` -- the 3-agent team (agent1 create · agent2 add-features · agent3 optimize)
- `coding_tasks.jsonl`   -- the 100 task inputs (task_id, name, content)
- `interface.py`         -- MarbleCoding: fetch tasks, get the workflow, run via AXE
"""
from marble.interface import DEFAULT_TASKS, DEFAULT_WORKFLOW, MarbleCoding

__all__ = ["MarbleCoding", "DEFAULT_WORKFLOW", "DEFAULT_TASKS"]

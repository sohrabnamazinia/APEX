"""AXE -- Agentic eXecution Engine.

A natural-language agentic-workflow compiler and reference executor for the W=(G,T,C,τ)
model. Pipeline:

    English spec --axe.compile--> W (typed, editable)  --axe.execute(W, task)--> τ

`compile` turns a plain-English description into a validated, editable workflow in one
LLM call; the resulting CompiledWorkflow can be inspected, customized, and NL-validated;
`execute` runs it (single- or multi-agent, chain or graph) on any task input, producing
the trajectory APEX examines.
"""
from axe.compiler import clarify, compile
from axe.engine import AXEEngine, execute, run_workflow, variant
from axe.log import set_verbose
from axe.memory import SharedMemory
from axe.tools import ToolRegistry, extract_code
from axe.workflow import CompiledWorkflow, CompilerMetadata, ValidationReport

__all__ = [
    "compile",
    "clarify",
    "execute",
    "run_workflow",
    "variant",
    "set_verbose",
    "AXEEngine",
    "CompiledWorkflow",
    "CompilerMetadata",
    "ValidationReport",
    "SharedMemory",
    "ToolRegistry",
    "extract_code",
]

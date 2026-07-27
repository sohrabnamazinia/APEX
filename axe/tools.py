"""Tools — AXE's realization of the external execution context C_ext.

A workflow's units act on the world through tools (code execution, file writes, search,
etc.). AXE exposes tools through a small registry so a workflow spec can declare which
tools each unit may use, and the engine can extend the built-in set without touching the
core loop. The default built-ins operate on the shared `solution` artifact, which covers
the coding workflows we target first.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from axe.memory import SharedMemory

# A tool takes the shared memory and the acting unit's raw LLM output, mutates memory
# as a side effect (e.g. writes an artifact), and returns a short result string that is
# recorded in the trajectory.
ToolFn = Callable[[SharedMemory, str], str]

_CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str | None:
    """Return the last fenced code block in `text`, or None if there is none."""
    blocks = _CODE_BLOCK.findall(text)
    return blocks[-1].strip() if blocks else None


def _create_code(mem: SharedMemory, output: str) -> str:
    code = extract_code(output)
    if code is None:
        return "create_code: no code block found in output"
    mem.set_artifact("solution", code)
    return f"create_code: wrote solution ({code.count(chr(10)) + 1} lines)"


def _revise_code(mem: SharedMemory, output: str) -> str:
    code = extract_code(output)
    if code is None:
        return "revise_code: no revised code block found; solution unchanged"
    mem.set_artifact("solution", code)
    return f"revise_code: updated solution ({code.count(chr(10)) + 1} lines)"


@dataclass
class ToolRegistry:
    """Maps tool names to their handlers. Extend via `register`."""

    _tools: dict[str, ToolFn]

    @classmethod
    def default(cls) -> "ToolRegistry":
        return cls(
            _tools={
                "create_code": _create_code,
                "revise_code": _revise_code,
            }
        )

    def register(self, name: str, fn: ToolFn) -> None:
        self._tools[name] = fn

    def has(self, name: str) -> bool:
        return name in self._tools

    def apply(self, name: str, mem: SharedMemory, output: str) -> str:
        return self._tools[name](mem, output)

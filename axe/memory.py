"""Shared memory — AXE's realization of the internal execution context C_int.

The internal context is the persistent state that survives across workflow steps and
influences later decisions: the running transcript of unit contributions plus a small
key/value artifact store (e.g. the evolving `solution`). AXE keeps this deliberately
minimal so it maps 1:1 onto the W=(G,T,C,τ) model without importing a heavyweight
memory framework.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MemoryEntry:
    unit_id: str
    role: str
    content: str


@dataclass
class SharedMemory:
    """Append-only transcript + artifact store shared across all reasoning units."""

    transcript: list[MemoryEntry] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)

    def append(self, unit_id: str, role: str, content: str) -> None:
        self.transcript.append(MemoryEntry(unit_id, role, content))

    def set_artifact(self, key: str, value: str) -> None:
        self.artifacts[key] = value

    def get_artifact(self, key: str, default: str = "") -> str:
        return self.artifacts.get(key, default)

    def render(self, exclude_unit: str | None = None) -> str:
        """Render the prior contributions as context for the next unit's turn.

        `exclude_unit` lets a unit's own earlier turns be dropped from its context
        if desired; by default the full shared transcript is shown (mesh semantics).
        """
        lines: list[str] = []
        for e in self.transcript:
            if exclude_unit is not None and e.unit_id == exclude_unit:
                continue
            lines.append(f"[{e.unit_id} · {e.role}]\n{e.content}")
        return "\n\n".join(lines)

    def is_empty(self) -> bool:
        return not self.transcript

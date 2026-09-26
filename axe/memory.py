"""Shared memory -- AXE's realization of the internal execution context C_int.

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
    """Append-only transcript + artifact store shared across all reasoning units.

    `fault` (experiments only) makes the store itself unreliable: what a unit wrote is
    not what later units read back. This is distinct from a severed channel, where the
    memory is faithful but one unit is not shown another's entry, and from a weak agent,
    whose own output was poor to begin with.
    """

    transcript: list[MemoryEntry] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    fault: "dict | None" = None
    dropped: int = 0
    truncated: int = 0

    def append(self, unit_id: str, role: str, content: str) -> None:
        """Record a contribution. A faulty store keeps less of it than it was given."""
        if self.fault:
            import hashlib
            kind = self.fault.get("type", "truncate_entries")
            rate = float(self.fault.get("rate", 0.5))
            digest = hashlib.sha256(
                f"{self.fault.get('seed', 0)}::{unit_id}::{len(self.transcript)}".encode()
            ).hexdigest()
            draw = int(digest[:8], 16) / 0xFFFFFFFF
            if draw < rate:
                if kind == "drop_entries":
                    # The contribution never makes it into the shared context at all.
                    self.dropped += 1
                    return
                if kind == "truncate_entries":
                    # Only the opening fraction survives; later units read a stub.
                    keep = max(1, int(len(content) * float(self.fault.get("keep", 0.25))))
                    if keep < len(content):
                        self.truncated += 1
                        content = content[:keep] + "\n... [context truncated]"
        self.transcript.append(MemoryEntry(unit_id, role, content))

    def set_artifact(self, key: str, value: str) -> None:
        self.artifacts[key] = value

    def get_artifact(self, key: str, default: str = "") -> str:
        return self.artifacts.get(key, default)

    def render(self, exclude_unit: str | None = None,
               blocked_units: "set[str] | None" = None) -> tuple[str, int]:
        """Render the prior contributions as context for the next unit's turn.

        `exclude_unit` drops a unit's own earlier turns; `blocked_units` drops the turns of
        units this one can no longer see -- the realization of a severed edge, since an edge
        in this execution model IS the path by which one unit's work reaches another.
        Returns (text, number of entries withheld).
        """
        lines: list[str] = []
        withheld = 0
        for e in self.transcript:
            if exclude_unit is not None and e.unit_id == exclude_unit:
                continue
            if blocked_units and e.unit_id in blocked_units:
                withheld += 1
                continue
            lines.append(f"[{e.unit_id} · {e.role}]\n{e.content}")
        return "\n\n".join(lines), withheld

    def is_empty(self) -> bool:
        return not self.transcript

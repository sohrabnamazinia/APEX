"""Human-readable progress logging for AXE -- used by both the library and the CLI.

Logging is ON by default (the point is that every compile/execute/validate narrates what
it is doing). Silence it with `axe.set_verbose(False)`. Output goes to stdout so it reads
inline with normal program output.
"""
from __future__ import annotations

import sys

_VERBOSE = True


def set_verbose(on: bool = True) -> None:
    """Turn AXE's progress logging on or off (default on)."""
    global _VERBOSE
    _VERBOSE = bool(on)


def is_verbose() -> bool:
    return _VERBOSE


def _emit(s: str) -> None:
    if _VERBOSE:
        print(s, file=sys.stdout, flush=True)


def header(title: str) -> None:
    _emit(f"\n▶ AXE · {title}")


def step(msg: str) -> None:
    _emit(f"   • {msg}")


def ok(msg: str) -> None:
    _emit(f"   + {msg}")


def warn(msg: str) -> None:
    _emit(f"   ! {msg}")


def detail(msg: str) -> None:
    _emit(f"     - {msg}")


def done(msg: str) -> None:
    _emit(f"done: {msg}")

"""Localization: turn per-unit failure evidence into a single named culprit (or none).

Two principles:

1. Only name a culprit when the evidence singles out ONE unit -- no failure evidence, or a tie,
   yields no culprit (never a tie broken by list order).

2. Most-specific explanation for edges and tools. When an agent damages the work of the agents
   it interacts with, the assertions about those interactions (edges) fail too -- for the same
   underlying reason -- and likewise for the tools it feeds. Such a unit is therefore set aside
   when a unit it depends on ALREADY ACCOUNTS FOR its badness, i.e. that dependency looks
   unhealthy AND dropped at least as much as it did.
   The magnitude comparison matters: when the edge or tool is itself the fault, its endpoint
   agents inevitably look somewhat unhealthy too (they cannot do their job without it), but they
   drop LESS than the unit that caused it. Requiring merely that the dependency "looks unhealthy"
   would make an edge or tool impossible to blame in exactly the cases where it is guilty.

Badness is normally the drop in a unit's NET score from the healthy run to the examined run
(every verdict counts, so an agent that starts failing some probes is seen even while it still
holds on most of them).
"""
from __future__ import annotations

HEALTHY_TOLERANCE = 0.05   # badness at or below this counts as "looks healthy"


def edge_endpoints(unit_id: str) -> tuple[str, str] | None:
    """Endpoints of an edge unit id produced by WorkflowDefinition.units() (a<->b or a->b)."""
    for sep in ("<->", "->"):
        if sep in unit_id:
            a, b = unit_id.split(sep, 1)
            return a, b
    return None


def tool_users(workflow) -> dict[str, list[str]]:
    """tool name -> ids of the agents permitted to use it, from the workflow spec."""
    users: dict[str, list[str]] = {}
    for n in workflow.graph.nodes:
        for t in n.tools or []:
            users.setdefault(t, []).append(n.id)
    return users


def localize(badness: dict[str, float], kinds: dict[str, str],
             tol: float = HEALTHY_TOLERANCE, users: dict[str, list[str]] | None = None) -> dict:
    """Pick the culprit from a badness map (higher = worse).

    `badness` is e.g. the net-score drop vs a healthy baseline (delta) or −net (absolute).
    `users` maps each tool to the agents that may use it (see tool_users).
    Returns {"culprit", "ranking", "excluded_edges"} (excluded edges AND tools).
    """
    excluded = {}
    eligible = {}
    for u, b in badness.items():
        kind = kinds.get(u)
        ends = (edge_endpoints(u) if kind == "edge"
                else (users or {}).get(u) if kind == "tool" else None)
        if ends:
            # A dependency explains this unit only if it is unhealthy AND at least as bad.
            explained_by = [e for e in ends
                            if badness.get(e, 0.0) > tol and badness.get(e, 0.0) >= b - 1e-9]
            if explained_by:
                excluded[u] = explained_by
                continue
        eligible[u] = b

    ranking = sorted(eligible.items(), key=lambda kv: -kv[1])
    culprit = None
    if ranking and ranking[0][1] > 1e-9:
        top = ranking[0][1]
        tied = [u for u, b in ranking if abs(b - top) < 1e-6]
        culprit = tied[0] if len(tied) == 1 else None
    return {"culprit": culprit, "ranking": ranking, "excluded_edges": excluded}

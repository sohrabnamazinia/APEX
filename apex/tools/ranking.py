from apex.models import ExamQuestion, RubricNode


def rank_by_uncertainty(nodes: list[RubricNode]) -> list[RubricNode]:
    """Rank nodes by raw entropy -- highest uncertainty first."""
    return sorted(nodes, key=lambda n: n.uncertainty, reverse=True)


def normalized_uncertainties(nodes: list[RubricNode]) -> dict[str, float]:
    """node_id -> min-max normalized uncertainty across the given set.
    All equal -> all map to 1.0 (maximally uncertain relative to each other).
    """
    if not nodes:
        return {}
    u_values = [n.uncertainty for n in nodes]
    u_min, u_max = min(u_values), max(u_values)
    spread = u_max - u_min
    if spread == 0:
        return {n.id: 1.0 for n in nodes}
    return {n.id: (n.uncertainty - u_min) / spread for n in nodes}


def avg_uncertainty(nodes: list[RubricNode]) -> float:
    """Mean raw entropy. Falls toward 0 as beliefs converge."""
    if not nodes:
        return 0.0
    return sum(n.uncertainty for n in nodes) / len(nodes)


# -- RDUG + MMR ----------------------------------------------------------------

def rdug(target_ids: list[str], u_map: dict[str, float], gamma: float = 0.5) -> float:
    """Relevance-Discounted Uncertainty Gain.

    Each question q has assertions ranked by the LLM in descending relevance.
    The score applies a geometric discount via an explicit decay factor γ:

        RDUG(q) = Σ u(aᵢ) · γ^(i-1)   for i = 1, 2, ..., |Tq|

    γ ∈ (0, 1] controls how steeply relevance falls off:
      - γ = 1   -> uniform weighting (all assertions count equally)
      - γ -> 0   -> only the primary assertion (i=1) contributes
      - γ = 0.5 -> each rank halves the contribution (default)

    This is a standard geometric series discounting, analogous to
    Rank-Biased Precision (RBP) in information retrieval.
    """
    score = 0.0
    for i, aid in enumerate(target_ids):   # i = 0, 1, 2, ...
        u = u_map.get(aid, 0.0)
        score += u * (gamma ** i)
    return score


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity between two assertion-id sets."""
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def mmr_select(
    candidates: list[ExamQuestion],
    k: int,
    u_map: dict[str, float],
    lambda_: float = 0.8,
    gamma: float = 0.5,
) -> list[ExamQuestion]:
    """Maximum Marginal Relevance selection over a candidate question pool.

    At each greedy step picks the candidate maximising:
        MMR(q) = λ · RDUG(q)  −  (1−λ) · max Jaccard(q, already_selected)

    λ=0.8 (default) keeps focus on relevance (uncertainty reduction) while
    lightly penalising redundant assertion coverage.
    """
    selected: list[ExamQuestion] = []
    remaining = list(candidates)

    while remaining and len(selected) < k:
        best_score = float("-inf")
        best_q = remaining[0]

        for q in remaining:
            rel = rdug(q.target_assertion_ids, u_map, gamma=gamma)
            if not selected:
                red = 0.0
            else:
                red = max(
                    _jaccard(set(q.target_assertion_ids), set(s.target_assertion_ids))
                    for s in selected
                )
            score = lambda_ * rel - (1 - lambda_) * red
            if score > best_score:
                best_score = score
                best_q = q

        selected.append(best_q)
        remaining.remove(best_q)

    return selected

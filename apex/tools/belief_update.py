from apex.models import RubricNode

EMA_ALPHA = 0.9


def apply_ema_update(node: RubricNode, score: float, alpha: float = EMA_ALPHA) -> None:
    node.update_confidence(score, alpha=alpha)

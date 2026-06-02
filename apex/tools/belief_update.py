from apex.models import RubricNode

EMA_ALPHA = 0.7


def apply_ema_update(node: RubricNode, score: float) -> None:
    node.update_confidence(score, alpha=EMA_ALPHA)

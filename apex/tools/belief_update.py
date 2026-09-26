from apex.models import RubricNode


def apply_verdict(node: RubricNode, score: float, *, round_number: int = 0, exam_id: str = "",
                  evidence: str = "") -> None:
    """APEX belief update: accumulate one judge verdict into the node's Beta evidence counts.

    The verdict and the judge's evidence are also appended to the node's history, which is what
    the examiner reads when deciding whether to resolve or expand the assertion.
    """
    node.add_verdict(score, round_number=round_number, exam_id=exam_id,
                     evidence=evidence)

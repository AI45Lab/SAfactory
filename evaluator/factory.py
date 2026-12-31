from __future__ import annotations

from evaluator.rule_evaluator import RuleEvaluatorBackend
from evaluator.service import EvaluationService


def build_evaluation_service(*, max_concurrency: int = 64) -> EvaluationService:
    return EvaluationService(
        backend=RuleEvaluatorBackend(),
        max_concurrency=max_concurrency,
    )

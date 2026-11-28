"""Diagnostic failure classifier and scorecard aggregator."""

from typing import List, Dict, Any
from ..core.models import EvalResult, Scorecard


class FailureClassifier:
    """Classifies evaluation failures and computes quantitative scorecards."""

    @staticmethod
    def compute_scorecard(
        iteration: int,
        results: List[EvalResult],
        latency: float = 0.0,
        tokens: int = 0,
    ) -> Scorecard:
        total = len(results)
        if total == 0:
            return Scorecard(
                iteration=iteration,
                total_cases=0,
                passed_cases=0,
                pass_rate=0.0,
                groundedness_avg=0.0,
                factuality_avg=0.0,
                refusal_accuracy=0.0,
            )

        passed = sum(1 for r in results if r.passed)
        pass_rate = round(passed / total, 3)

        groundedness_avg = round(sum(r.groundedness_score for r in results) / total, 3)
        factuality_avg = round(sum(r.factuality_score for r in results) / total, 3)
        refusal_correct_count = sum(1 for r in results if r.refusal_correct)
        refusal_acc = round(refusal_correct_count / total, 3)

        # Category breakdowns
        breakdown: Dict[str, float] = {}
        for cat in set(r.category for r in results):
            cat_results = [r for r in results if r.category == cat]
            breakdown[cat] = round(
                sum(1 for r in cat_results if r.passed) / max(1, len(cat_results)), 3
            )

        # Failure counts
        failure_counts: Dict[str, int] = {
            "RETRIEVAL_MISS": 0,
            "PROMPT_DEFECT": 0,
            "HALLUCINATION": 0,
            "WRONG_REFUSAL": 0,
        }
        for r in results:
            if not r.passed and r.failure_category in failure_counts:
                failure_counts[r.failure_category] += 1

        return Scorecard(
            iteration=iteration,
            total_cases=total,
            passed_cases=passed,
            pass_rate=pass_rate,
            groundedness_avg=groundedness_avg,
            factuality_avg=factuality_avg,
            refusal_accuracy=refusal_acc,
            breakdown_by_category=breakdown,
            failure_counts=failure_counts,
            latency_seconds=round(latency, 2),
            tokens_used=tokens,
        )

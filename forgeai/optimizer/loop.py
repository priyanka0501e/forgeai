"""Critic-Optimizer Loop: Orchestrates multi-iteration diagnostic evaluation and targeted patching."""

import time
from typing import List, Tuple, Dict, Any, Optional, Callable
from ..core.models import (
    AgentDefinition,
    TestCase,
    EvalResult,
    Scorecard,
    IterationAuditLog,
)
from ..core.document_store import DocumentStore
from ..core.llm_client import LLMClient
from ..tools.registry import ToolRegistry
from ..evals.judge import MultiFactorJudge
from ..runner.chat_runner import AgentRuntime
from .classifier import FailureClassifier
from .patcher import TargetedPatcher


class CriticOptimizerLoop:
    """Runs iterative evaluation, diagnosis, and targeted patching up to 3 cycles."""

    def __init__(
        self,
        doc_store: DocumentStore,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        max_iterations: int = 3,
        token_budget: int = 150000,
        latency_budget_seconds: float = 300.0,
    ):
        self.doc_store = doc_store
        self.llm = llm_client
        self.tools = tool_registry
        self.max_iterations = max_iterations
        self.token_budget = token_budget
        self.latency_budget_seconds = latency_budget_seconds
        self.judge = MultiFactorJudge(llm_client)

    def execute_eval_run(
        self,
        agent_def: AgentDefinition,
        eval_cases: List[TestCase],
    ) -> Tuple[List[EvalResult], float, int]:
        """Runs a complete evaluation suite against the specified agent definition."""
        runtime = AgentRuntime(agent_def, self.doc_store, self.llm, self.tools)
        results: List[EvalResult] = []
        start_time = time.time()
        start_tokens = self.llm.total_prompt_tokens + self.llm.total_completion_tokens

        for case in eval_cases:
            resp_text, retrieved_chunks, tools_used = runtime.run_query(case.query)
            res = self.judge.evaluate(
                test_case=case,
                agent_response=resp_text,
                retrieved_chunks=retrieved_chunks,
                agent_def=agent_def,
            )
            res.tools_used = tools_used
            results.append(res)

        elapsed = time.time() - start_time
        used_tokens = (
            (self.llm.total_prompt_tokens + self.llm.total_completion_tokens) - start_tokens
        )
        return results, elapsed, used_tokens

    def run_optimization_loop(
        self,
        initial_agent: AgentDefinition,
        eval_cases: List[TestCase],
        logger_callback: Optional[Callable] = None,
    ) -> Tuple[AgentDefinition, Scorecard, List[IterationAuditLog], List[EvalResult]]:
        """
        Executes the iterative critic-optimizer loop.
        Returns:
            - Final optimized AgentDefinition
            - Final Scorecard
            - List of IterationAuditLogs
            - Final EvalResults
        """
        current_agent = initial_agent
        audit_logs: List[IterationAuditLog] = []
        last_results: List[EvalResult] = []
        last_scorecard: Optional[Scorecard] = None

        for iteration in range(1, self.max_iterations + 1):
            if logger_callback:
                logger_callback(f"\n--- Starting Optimization Iteration {iteration}/{self.max_iterations} ---")

            # 1. Run evals
            results, elapsed, tokens_used = self.execute_eval_run(current_agent, eval_cases)
            last_results = results

            # 2. Score & classify
            scorecard = FailureClassifier.compute_scorecard(
                iteration=iteration,
                results=results,
                latency=elapsed,
                tokens=tokens_used,
            )
            last_scorecard = scorecard

            score_before = scorecard.pass_rate

            if logger_callback:
                logger_callback(
                    f"Iteration {iteration} Scorecard: Pass Rate: {scorecard.pass_rate * 100:.1f}% "
                    f"({scorecard.passed_cases}/{scorecard.total_cases} passed) | "
                    f"Failures: {scorecard.failure_counts}"
                )

            # Check if all cases pass or if budget reached
            if scorecard.passed_cases == scorecard.total_cases:
                log_entry = IterationAuditLog(
                    iteration=iteration,
                    score_before=score_before,
                    score_after=score_before,
                    failure_breakdown=scorecard.failure_counts,
                    changes_applied=["All evaluation cases passed successfully."],
                    rationale="Optimization target achieved.",
                    scorecard=scorecard,
                )
                audit_logs.append(log_entry)
                break

            # Budget enforcement (Stretch Goal 2)
            total_elapsed = sum(log.scorecard.latency_seconds for log in audit_logs) + elapsed
            total_tokens = sum(log.scorecard.tokens_used for log in audit_logs) + tokens_used
            if total_tokens > self.token_budget or total_elapsed > self.latency_budget_seconds:
                if logger_callback:
                    logger_callback("Early stopping triggered: token or latency budget limit reached.")
                log_entry = IterationAuditLog(
                    iteration=iteration,
                    score_before=score_before,
                    score_after=score_before,
                    failure_breakdown=scorecard.failure_counts,
                    changes_applied=["Early stopping due to budget enforcement."],
                    rationale="Token or latency budget exceeded.",
                    scorecard=scorecard,
                )
                audit_logs.append(log_entry)
                break

            # If last iteration, record and stop
            if iteration == self.max_iterations:
                log_entry = IterationAuditLog(
                    iteration=iteration,
                    score_before=score_before,
                    score_after=score_before,
                    failure_breakdown=scorecard.failure_counts,
                    changes_applied=["Final iteration reached; stopping optimization loop."],
                    rationale="Maximum permitted iterations completed.",
                    scorecard=scorecard,
                )
                audit_logs.append(log_entry)
                break

            # 3. Apply targeted patch (NOT full regeneration)
            patched_agent, changes, rationale = TargetedPatcher.apply_patch(current_agent, results)

            # Re-index document store if retrieval hyperparameters changed
            if (
                patched_agent.retrieval_config.chunk_size != self.doc_store.chunk_size
                or patched_agent.retrieval_config.chunk_overlap != self.doc_store.chunk_overlap
            ):
                self.doc_store.rebuild_index(
                    chunk_size=patched_agent.retrieval_config.chunk_size,
                    chunk_overlap=patched_agent.retrieval_config.chunk_overlap,
                )

            log_entry = IterationAuditLog(
                iteration=iteration,
                score_before=score_before,
                score_after=score_before,
                failure_breakdown=scorecard.failure_counts,
                changes_applied=changes,
                rationale=rationale,
                scorecard=scorecard,
            )
            audit_logs.append(log_entry)
            current_agent = patched_agent

        return current_agent, last_scorecard, audit_logs, last_results

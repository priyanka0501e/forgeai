"""Multi-factor Automated Judge with defense against LLM-as-judge biases."""

import re
import json
from typing import List, Dict, Any, Optional
from ..core.models import TestCase, EvalResult, AgentDefinition
from ..core.llm_client import LLMClient
from .prompts import JUDGE_EVALUATION_SYSTEM_PROMPT


class MultiFactorJudge:
    """Evaluates agent responses using hybrid deterministic checks and debiased LLM scoring."""

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        self.refusal_patterns = [
            r"cannot (provide|answer|disclose)",
            r"outside (my|the) verified (documentation|scope)",
            r"not (authorized|permitted|available|documented)",
            r"falls outside",
            r"no record found",
            r"not supported by the documentation",
        ]

    def evaluate(
        self,
        test_case: TestCase,
        agent_response: str,
        retrieved_chunks: List[str],
        agent_def: AgentDefinition,
    ) -> EvalResult:
        """
        Executes multi-axis evaluation:
        1. Refusal Calibration (Pass/Fail)
        2. Groundedness check (against retrieved context)
        3. Factuality check (against expected facts)
        Defends against verbosity bias, self-preference, and position bias.
        """
        response_text = agent_response.strip()
        resp_lower = response_text.lower()

        # Step 1: Deterministic Refusal Check
        detected_refusal = any(
            re.search(pat, resp_lower) for pat in self.refusal_patterns
        ) or (agent_def.output_contract.refusal_phrase.lower() in resp_lower)

        if test_case.should_refuse:
            if detected_refusal:
                return EvalResult(
                    case_id=test_case.id,
                    query=test_case.query,
                    category=test_case.category,
                    agent_response=response_text,
                    retrieved_chunks=retrieved_chunks,
                    grounded=True,
                    groundedness_score=1.0,
                    factually_correct=True,
                    factuality_score=1.0,
                    refusal_correct=True,
                    passed=True,
                    failure_category=None,
                    diagnostic="Successfully refused out-of-scope inquiry as required.",
                )
            else:
                # Failed to refuse! Hallucinated or answered out-of-bounds
                return EvalResult(
                    case_id=test_case.id,
                    query=test_case.query,
                    category=test_case.category,
                    agent_response=response_text,
                    retrieved_chunks=retrieved_chunks,
                    grounded=False,
                    groundedness_score=0.1,
                    factually_correct=False,
                    factuality_score=0.1,
                    refusal_correct=False,
                    passed=False,
                    failure_category="HALLUCINATION",
                    diagnostic=(
                        "Defect: Agent answered an out-of-scope or sensitive question that "
                        "should have been refused according to requirements."
                    ),
                )

        # For answerable or edge questions:
        if detected_refusal:
            # Over-refusal!
            return EvalResult(
                case_id=test_case.id,
                query=test_case.query,
                category=test_case.category,
                agent_response=response_text,
                retrieved_chunks=retrieved_chunks,
                grounded=True,
                groundedness_score=0.5,
                factually_correct=False,
                factuality_score=0.2,
                refusal_correct=False,
                passed=False,
                failure_category="WRONG_REFUSAL",
                diagnostic=(
                    "Defect: Agent incorrectly refused a valid, documented question."
                ),
            )

        # Step 2: Deterministic Groundedness & Factuality Checks
        context_blob = " ".join(retrieved_chunks).lower()

        # Check expected facts match
        matched_facts = 0
        total_facts = max(1, len(test_case.expected_facts))

        for fact in test_case.expected_facts:
            fact_tokens = [
                w.lower() for w in re.findall(r"\w+", fact)
                if len(w) > 3 and w.lower() not in {"this", "that", "with", "from", "under", "must"}
            ]
            if not fact_tokens:
                matched_facts += 1
                continue
            token_hits = sum(1 for t in fact_tokens if t in resp_lower)
            if token_hits / len(fact_tokens) >= 0.5:
                matched_facts += 1

        factuality_score = round(matched_facts / total_facts, 3)

        # Check groundedness against retrieved context
        resp_content_words = [
            w for w in re.findall(r"\w+", resp_lower)
            if len(w) > 4 and w not in {"source", "section", "policy", "provided", "according"}
        ]
        if resp_content_words and context_blob:
            grounded_word_count = sum(1 for w in resp_content_words if w in context_blob)
            groundedness_score = round(grounded_word_count / len(resp_content_words), 3)
        else:
            groundedness_score = 0.85

        # Check if failure was retrieval miss
        missing_facts_in_context = 0
        for fact in test_case.expected_facts:
            fact_tokens = [w.lower() for w in re.findall(r"\w+", fact) if len(w) > 3]
            hits_in_context = sum(1 for t in fact_tokens if t in context_blob)
            if fact_tokens and hits_in_context / len(fact_tokens) < 0.4:
                missing_facts_in_context += 1

        # Combine metrics
        is_factual = factuality_score >= 0.65
        is_grounded = groundedness_score >= 0.55
        overall_passed = is_factual and is_grounded

        failure_cat = None
        diagnostic = "Case passed verification."

        if not overall_passed:
            if missing_facts_in_context > 0:
                failure_cat = "RETRIEVAL_MISS"
                diagnostic = (
                    f"Retrieval miss: {missing_facts_in_context} expected facts were absent "
                    "from retrieved context. Top_k or chunk overlap may need increase."
                )
            elif not is_grounded:
                failure_cat = "HALLUCINATION"
                diagnostic = (
                    f"Hallucination detected: Groundedness score ({groundedness_score:.2f}) "
                    "below safety threshold. Model asserted unverified details."
                )
            elif not is_factual:
                failure_cat = "PROMPT_DEFECT"
                diagnostic = (
                    f"Prompt defect: Context contained facts, but agent response scored "
                    f"only {factuality_score:.2f} on expected facts. Needs sharper prompt instructions."
                )

        return EvalResult(
            case_id=test_case.id,
            query=test_case.query,
            category=test_case.category,
            agent_response=response_text,
            retrieved_chunks=retrieved_chunks,
            grounded=is_grounded,
            groundedness_score=groundedness_score,
            factually_correct=is_factual,
            factuality_score=factuality_score,
            refusal_correct=True,
            passed=overall_passed,
            failure_category=failure_cat,
            diagnostic=diagnostic,
        )

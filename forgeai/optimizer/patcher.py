"""Targeted Patcher: Applies surgical parameter and prompt modifications without full regeneration."""

from typing import List, Dict, Tuple
from ..core.models import AgentDefinition, EvalResult


class TargetedPatcher:
    """Applies surgical, category-specific updates to an AgentDefinition."""

    @staticmethod
    def apply_patch(
        agent_def: AgentDefinition,
        eval_results: List[EvalResult],
    ) -> Tuple[AgentDefinition, List[str], str]:
        """
        Diagnoses failures and applies targeted modifications.
        Returns:
            - Updated AgentDefinition
            - List of changes applied
            - Engineering rationale
        """
        failures = [r for r in eval_results if not r.passed]
        if not failures:
            return agent_def, ["No modifications required (all cases passed)."], "Optimization plateau."

        counts: Dict[str, int] = {}
        for f in failures:
            cat = f.failure_category or "PROMPT_DEFECT"
            counts[cat] = counts.get(cat, 0) + 1

        primary_failure = max(counts, key=counts.get)
        changes: List[str] = []
        rationale: str = ""

        # Clone current definition
        new_def = agent_def.model_copy(deep=True)
        new_def.version += 1

        if primary_failure == "RETRIEVAL_MISS":
            old_top_k = new_def.retrieval_config.top_k
            new_top_k = min(8, old_top_k + 2)
            old_overlap = new_def.retrieval_config.chunk_overlap
            new_overlap = old_overlap + 30
            old_thresh = new_def.retrieval_config.similarity_threshold
            new_thresh = max(0.08, round(old_thresh - 0.04, 3))

            new_def.retrieval_config.top_k = new_top_k
            new_def.retrieval_config.chunk_overlap = new_overlap
            new_def.retrieval_config.similarity_threshold = new_thresh

            changes.append(f"Expanded retrieval top_k from {old_top_k} to {new_top_k}.")
            changes.append(f"Increased chunk overlap from {old_overlap} to {new_overlap} tokens.")
            changes.append(f"Lowered similarity threshold from {old_thresh} to {new_thresh}.")
            rationale = (
                f"Addressed {counts['RETRIEVAL_MISS']} retrieval misses by broadening "
                f"search recall window and overlap across multi-document boundaries."
            )

        elif primary_failure == "HALLUCINATION":
            guardrail = (
                "\n[MANDATORY FACTUAL GROUNDING GUARDRAIL]: "
                "You must cite exact numerical parameters, dates, and specifications directly "
                "from context. If an exact attribute is not explicitly recorded, declare it "
                "unrecorded; never estimate, extrapolate, or invent figures."
            )
            new_def.system_prompt += guardrail
            changes.append("Injected strict anti-hallucination constraint into system prompt.")
            rationale = (
                f"Addressed {counts['HALLUCINATION']} hallucination occurrences by imposing "
                "rigid constraint against extrapolating missing attributes."
            )

        elif primary_failure == "WRONG_REFUSAL":
            relax_directive = (
                "\n[REFUSAL CALIBRATION DIRECTIVE]: "
                "Ensure that standard inquiries concerning documented catalogue items, "
                "standard leave rules, and documented allowances are fully answered. "
                "Only trigger refusal for topics that genuinely have zero grounding in documentation."
            )
            new_def.system_prompt += relax_directive
            changes.append("Appended refusal calibration directive to mitigate over-refusal.")
            rationale = (
                f"Addressed {counts['WRONG_REFUSAL']} improper refusal incidents by clarifying "
                "the boundary between verified topics and out-of-scope queries."
            )

        else:  # PROMPT_DEFECT
            precision_directive = (
                "\n[SYNTHESIS PRECISION DIRECTIVE]: "
                "Organize answers using concise bulleted facts, explicitly matching all "
                "key technical specifications, quantities, and conditional rules from context."
            )
            new_def.system_prompt += precision_directive
            changes.append("Appended synthesis precision directive to system prompt.")
            rationale = (
                f"Addressed {counts.get('PROMPT_DEFECT', 1)} prompt defects by guiding "
                "the model to extract structured key facts directly into bullet points."
            )

        return new_def, changes, rationale

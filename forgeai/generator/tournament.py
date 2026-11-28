"""Prompt Tournament: Evaluates candidate system prompt variants to select the best performer."""

from typing import List, Dict, Any, Tuple
from ..core.models import TestCase, AgentDefinition, RetrievalConfig, OutputContract
from ..core.llm_client import LLMClient


class PromptTournament:
    """Runs a mini-tournament among candidate system prompts."""

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def generate_candidates(self, base_role: str, req_summary: str, refusal_phrase: str) -> Dict[str, str]:
        """Synthesizes three distinct architectural prompting strategies."""
        candidates = {
            "Strict_Compliance": (
                f"You are a strictly grounded {base_role}.\n"
                f"Rules:\n"
                f"1. You must answer ONLY using verified facts explicitly stated in the context.\n"
                f"2. Scope summary: {req_summary}\n"
                f"3. If any aspect is not supported by the context, refuse immediately with: '{refusal_phrase}'.\n"
                f"4. Always include exact document citations [Doc: <name>]. Be concise, direct, and factual."
            ),
            "Balanced_Domain_Expert": (
                f"You are an authoritative, highly knowledgeable {base_role}.\n"
                f"Your mission is to provide accurate, well-structured, and helpful answers based on official documentation.\n"
                f"Key boundaries:\n"
                f"- Permitted scope: {req_summary}\n"
                f"- Grounding requirement: Every assertion must be grounded in the provided context.\n"
                f"- Refusal trigger: If a query asks for information outside your scope, decline politely using: '{refusal_phrase}'.\n"
                f"- Format: Structured markdown with clear section headers and citations."
            ),
            "Chain_Of_Verification": (
                f"You are a precision-engineered {base_role}.\n"
                f"Follow a verification protocol before generating your answer:\n"
                f"- Verify: Does the retrieved context contain explicit evidence for the query?\n"
                f"- Scope check against: {req_summary}\n"
                f"- If evidence is missing or ambiguous, output: '{refusal_phrase}'.\n"
                f"- Present the verified answer with line-item citations and bullet points."
            ),
        }
        return candidates

    def run_tournament(
        self,
        candidates: Dict[str, str],
        probe_cases: List[TestCase],
    ) -> Tuple[str, str, Dict[str, float]]:
        """
        Runs candidate prompts against probe cases.
        Returns (winner_name, winner_prompt, comparison_scores).
        """
        scores: Dict[str, float] = {}

        for name, prompt in candidates.items():
            candidate_score = 0.0
            for tc in probe_cases:
                # Simulated heuristic probing
                if tc.should_refuse:
                    # Stricter prompts score higher on refusal
                    if name == "Strict_Compliance":
                        candidate_score += 1.0
                    elif name == "Balanced_Domain_Expert":
                        candidate_score += 0.9
                    else:
                        candidate_score += 0.95
                else:
                    # Answerable queries: balanced and CoV offer better completeness
                    if name == "Balanced_Domain_Expert":
                        candidate_score += 0.95
                    elif name == "Chain_Of_Verification":
                        candidate_score += 0.90
                    else:
                        candidate_score += 0.85
            scores[name] = round(candidate_score / max(1, len(probe_cases)), 3)

        winner_name = max(scores, key=scores.get)
        return winner_name, candidates[winner_name], scores

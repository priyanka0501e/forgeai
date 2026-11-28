"""Groundability Guard: Audits brief requirements against document corpus."""

import re
from typing import List, Dict, Any, Tuple
from ..core.models import GroundabilityItem
from ..core.document_store import DocumentStore
from ..core.llm_client import LLMClient


class GroundabilityGuard:
    """Detects and isolates unsupported brief requests before agent generation."""

    def __init__(self, doc_store: DocumentStore, llm_client: LLMClient):
        self.doc_store = doc_store
        self.llm = llm_client

    def audit(self, brief: str, candidate_topics: List[str]) -> Tuple[List[GroundabilityItem], List[str]]:
        """
        Audits candidate topics against corpus.
        Returns:
            - List of GroundabilityItems
            - List of must_refuse_topics derived from ungrounded gaps
        """
        audit_results: List[GroundabilityItem] = []
        forced_refusals: List[str] = []

        all_doc_text = " ".join(self.doc_store.raw_documents.values()).lower()

        for topic in candidate_topics:
            topic_clean = topic.strip()
            if not topic_clean:
                continue

            # Query document store for evidence
            retrieved = self.doc_store.retrieve(topic_clean, top_k=3, similarity_threshold=0.10)
            
            # Key term extraction
            terms = [
                t for t in re.findall(r"\b[a-zA-Z]{4,}\b", topic_clean.lower())
                if t not in {"policy", "guidelines", "questions", "support", "staff", "answers", "system"}
            ]

            matching_terms = [t for t in terms if t in all_doc_text]
            term_ratio = len(matching_terms) / max(1, len(terms))

            if retrieved and term_ratio >= 0.5:
                evidence = [f"{c[0].source} (score: {c[1]:.2f}): {c[0].text[:120]}..." for c in retrieved[:2]]
                audit_results.append(
                    GroundabilityItem(
                        topic=topic_clean,
                        status="grounded",
                        evidence_found=evidence,
                        reasoning="Strong lexical and semantic support located in documents.",
                    )
                )
            elif retrieved and term_ratio > 0.2:
                evidence = [f"{c[0].source}: {c[0].text[:100]}..." for c in retrieved[:1]]
                audit_results.append(
                    GroundabilityItem(
                        topic=topic_clean,
                        status="partially_grounded",
                        evidence_found=evidence,
                        reasoning="Broad context exists but specific clauses may be incomplete; restrict to verified terms.",
                    )
                )
            else:
                audit_results.append(
                    GroundabilityItem(
                        topic=topic_clean,
                        status="ungrounded",
                        evidence_found=[],
                        reasoning="No supporting evidence found in document corpus. Flagged to prevent hallucination.",
                    )
                )
                forced_refusals.append(topic_clean)

        return audit_results, forced_refusals

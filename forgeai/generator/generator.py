"""Agent Generator: Synthesizes declarative agent definitions from requirements and corpus."""

import uuid
from typing import Dict, Any, Optional, List
from ..core.models import (
    RequirementsDocument,
    AgentDefinition,
    RetrievalConfig,
    OutputContract,
    TestCase,
)
from ..core.document_store import DocumentStore
from ..core.llm_client import LLMClient
from ..tools.registry import ToolRegistry
from .tournament import PromptTournament


class AgentGenerator:
    """Generates complete declarative agent specifications."""

    def __init__(
        self,
        doc_store: DocumentStore,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
    ):
        self.doc_store = doc_store
        self.llm = llm_client
        self.tools = tool_registry
        self.tournament = PromptTournament(llm_client)

    def generate(
        self,
        requirements: RequirementsDocument,
        probe_cases: Optional[List[TestCase]] = None,
        run_tournament: bool = True,
    ) -> AgentDefinition:
        """
        Synthesizes declarative agent definition:
        - Filters tools strictly
        - Tunes retrieval hyperparameters
        - Generates system prompt (via tournament if enabled)
        - Defines output contract
        """
        # 1. Strict tool filtering
        has_csv = bool(self.doc_store.tabular_catalogs)
        selected_tools = self.tools.filter_tools_for_brief(
            brief=requirements.brief,
            must_answer_topics=requirements.must_answer_topics,
            has_csv=has_csv,
        )

        # 2. Retrieval configuration tuning
        # CSV catalogues or technical specs benefit from smaller chunks & higher top_k
        if has_csv or any("spec" in name.lower() for name in self.doc_store.raw_documents):
            retrieval_cfg = RetrievalConfig(
                chunk_size=380,
                chunk_overlap=60,
                top_k=5,
                similarity_threshold=0.12,
                rerank=False,
            )
        else:
            retrieval_cfg = RetrievalConfig(
                chunk_size=500,
                chunk_overlap=80,
                top_k=4,
                similarity_threshold=0.15,
                rerank=False,
            )

        # 3. Output contract
        output_contract = OutputContract(
            format="markdown",
            require_citations=True,
            refusal_phrase=(
                "I cannot answer this question as it falls outside the verified documentation scope."
            ),
            schema_fields=["answer", "citations", "is_refusal"],
        )

        # 4. System prompt synthesis & tournament
        req_summary = (
            f"Must-answer topics: {', '.join(requirements.must_answer_topics[:4])}. "
            f"Must-refuse topics: {', '.join(requirements.must_refuse_topics[:4])}."
        )

        tournament_meta: Dict[str, Any] = {}
        if run_tournament and probe_cases:
            candidates = self.tournament.generate_candidates(
                base_role=requirements.title,
                req_summary=req_summary,
                refusal_phrase=output_contract.refusal_phrase,
            )
            winner_name, winning_prompt, scores = self.tournament.run_tournament(
                candidates, probe_cases
            )
            system_prompt = winning_prompt
            tournament_meta = {
                "tournament_winner": winner_name,
                "candidate_scores": scores,
            }
        else:
            system_prompt = (
                f"You are the {requirements.title}.\n"
                f"Target Audience: {requirements.audience}\n"
                f"Tone: {requirements.tone}\n\n"
                f"OPERATIONAL INSTRUCTIONS:\n"
                f"1. Ground every answer strictly in the provided document context. Do not invent or extrapolate.\n"
                f"2. Scope: Answer questions related to {', '.join(requirements.must_answer_topics)}.\n"
                f"3. Strict Refusals: You MUST refuse queries about: {', '.join(requirements.must_refuse_topics)}.\n"
                f"   When refusing, output: '{output_contract.refusal_phrase}' and explain the scope boundary.\n"
                f"4. Citations: Every fact or figure must cite its source document (e.g., [Source: <filename>]).\n"
                f"5. Tools: Use attached tools ({', '.join(selected_tools) or 'None'}) when precise calculation or database lookups are needed."
            )

        agent_id = f"agent_{uuid.uuid4().hex[:8]}"

        return AgentDefinition(
            agent_id=agent_id,
            name=requirements.title,
            version=1,
            system_prompt=system_prompt,
            retrieval_config=retrieval_cfg,
            tools=selected_tools,
            output_contract=output_contract,
            metadata={
                "brief": requirements.brief,
                "audience": requirements.audience,
                "tournament": tournament_meta,
            },
        )

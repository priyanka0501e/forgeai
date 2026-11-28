"""Data structures and schemas for ForgeAI."""

from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field


class GroundabilityItem(BaseModel):
    """Assessment of whether a requested topic/claim can be grounded in documentation."""
    topic: str
    status: Literal["grounded", "partially_grounded", "ungrounded"]
    evidence_found: List[str] = Field(default_factory=list)
    reasoning: str


class RequirementsDocument(BaseModel):
    """Structured requirements document synthesized from brief and documents."""
    title: str
    brief: str
    scope: List[str]
    audience: str
    tone: str
    must_answer_topics: List[str]
    must_refuse_topics: List[str]
    groundability_audit: List[GroundabilityItem] = Field(default_factory=list)
    clarifications: List[Dict[str, str]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalConfig(BaseModel):
    """Retrieval configuration hyperparameters."""
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 4
    similarity_threshold: float = 0.15
    rerank: bool = False


class OutputContract(BaseModel):
    """Output contract specification for agent responses."""
    format: Literal["markdown", "json"] = "markdown"
    require_citations: bool = True
    refusal_phrase: str = (
        "I cannot provide information on this topic because it is outside "
        "my verified documentation scope."
    )
    schema_fields: List[str] = Field(
        default_factory=lambda: ["answer", "citations", "is_refusal"]
    )


class AgentDefinition(BaseModel):
    """Complete declarative agent definition produced by ForgeAI."""
    agent_id: str
    name: str
    version: int = 1
    system_prompt: str
    retrieval_config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: List[str] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TestCase(BaseModel):
    """Automated evaluation test case."""
    id: str
    query: str
    category: Literal["answerable", "refusal", "multi_doc_edge"]
    expected_grounding: List[str] = Field(default_factory=list)
    expected_facts: List[str] = Field(default_factory=list)
    should_refuse: bool = False
    notes: str = ""


class EvalResult(BaseModel):
    """Detailed score and diagnostic evaluation for a single test case."""
    case_id: str
    query: str
    category: str
    agent_response: str
    retrieved_chunks: List[str] = Field(default_factory=list)
    tools_used: List[str] = Field(default_factory=list)
    grounded: bool
    groundedness_score: float
    factually_correct: bool
    factuality_score: float
    refusal_correct: bool
    passed: bool
    failure_category: Optional[
        Literal["RETRIEVAL_MISS", "PROMPT_DEFECT", "HALLUCINATION", "WRONG_REFUSAL"]
    ] = None
    diagnostic: str = ""


class Scorecard(BaseModel):
    """Overall evaluation run summary."""
    iteration: int
    total_cases: int
    passed_cases: int
    pass_rate: float
    groundedness_avg: float
    factuality_avg: float
    refusal_accuracy: float
    breakdown_by_category: Dict[str, float] = Field(default_factory=dict)
    failure_counts: Dict[str, int] = Field(default_factory=dict)
    latency_seconds: float = 0.0
    tokens_used: int = 0


class IterationAuditLog(BaseModel):
    """Trace log of changes applied during a single optimization step."""
    iteration: int
    score_before: float
    score_after: float
    failure_breakdown: Dict[str, int]
    changes_applied: List[str]
    rationale: str
    scorecard: Scorecard


class HonestReportData(BaseModel):
    """Structured data container for honest engineering post-mortem."""
    project_name: str
    brief: str
    final_pass_rate: float
    total_iterations: int
    iteration_history: List[IterationAuditLog]
    remaining_failures: List[Dict[str, Any]]
    architectural_root_causes: List[str]
    honest_assessment: str
    recommendations_for_production: List[str]

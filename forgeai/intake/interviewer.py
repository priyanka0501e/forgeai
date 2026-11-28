"""Intake Interviewer: Gathers requirements, conducts dialogue, and generates spec."""

import json
import re
from typing import List, Dict, Any, Optional, Callable
from ..core.models import RequirementsDocument
from ..core.document_store import DocumentStore
from ..core.llm_client import LLMClient
from .groundability import GroundabilityGuard


class IntakeInterviewer:
    """Interviews requester and synthesizes structured requirements."""

    def __init__(self, doc_store: DocumentStore, llm_client: LLMClient):
        self.doc_store = doc_store
        self.llm = llm_client
        self.guard = GroundabilityGuard(doc_store, llm_client)

    def conduct_intake(
        self,
        brief: str,
        unattended: bool = True,
        user_input_provider: Optional[Callable] = None,
    ) -> RequirementsDocument:
        """
        Executes intake workflow:
        1. Analyzes brief and document folder.
        2. Generates at most 5 clarifying questions.
        3. Answers questions (via CLI dialogue or unattended heuristic defaults).
        4. Runs groundability guard.
        5. Returns complete RequirementsDocument.
        """
        # Formulate up to 5 clarifying questions
        questions = self._generate_clarifying_questions(brief)
        clarifications: List[Dict[str, str]] = []

        for q in questions[:5]:
            if unattended:
                ans = self._deduce_canonical_answer(q, brief)
            else:
                if user_input_provider:
                    ans = user_input_provider(q)
                else:
                    ans = input(f"\n[ForgeAI Intake] {q}\nYour answer: ").strip()
                    if not ans:
                        ans = self._deduce_canonical_answer(q, brief)
            clarifications.append({"question": q, "answer": ans})

        # Synthesize core requirement properties
        candidate_must_answer = self._extract_must_answer_topics(brief)
        default_refusals = [
            "Internal executive compensation and equity allocations",
            "Confidential personal medical records or legal disputes",
            "Unverifiable rumours, external competitor secrets, or non-documented claims",
        ]

        # Audit with Groundability Guard
        audit_results, forced_refusals = self.guard.audit(
            brief=brief,
            candidate_topics=candidate_must_answer + self._extract_potential_ungrounded(brief),
        )

        all_refusals = sorted(list(set(default_refusals + forced_refusals)))
        grounded_answers = [
            item.topic for item in audit_results if item.status in ("grounded", "partially_grounded")
        ]
        if not grounded_answers:
            grounded_answers = candidate_must_answer

        audience = self._determine_audience(brief)
        tone = self._determine_tone(brief)
        title = self._generate_title(brief)

        return RequirementsDocument(
            title=title,
            brief=brief.strip(),
            scope=[
                f"Answer queries grounded strictly in {len(self.doc_store.raw_documents)} loaded repository documents",
                "Execute verified calculations or catalogue lookups where appropriate",
                "Explicitly refuse unsupported or out-of-scope requests without hallucination",
            ],
            audience=audience,
            tone=tone,
            must_answer_topics=grounded_answers,
            must_refuse_topics=all_refusals,
            groundability_audit=audit_results,
            clarifications=clarifications,
            metadata={
                "documents_inspected": list(self.doc_store.raw_documents.keys()),
                "total_chunks": len(self.doc_store.chunks),
            },
        )

    def _generate_clarifying_questions(self, brief: str) -> List[str]:
        brief_lower = brief.lower()
        questions = []
        if "hr" in brief_lower or "policy" in brief_lower or "staff" in brief_lower:
            questions.append("What specific shore staff employee categories are covered (e.g. permanent, contract, interns)?")
            questions.append("Should the assistant direct complex grievance cases to human HR business partners?")
            questions.append("What tone should be maintained when communicating leave balances and policy denials?")
            questions.append("Are there specific geographical regional policies (e.g., Singapore, UK, US) that take precedence?")
            questions.append("How should outdated policy inquiries be handled?")
        elif "spares" in brief_lower or "procurement" in brief_lower or "catalogue" in brief_lower:
            questions.append("Should prices be quoted strictly in catalog currency (USD) or converted?")
            questions.append("What is the protocol if a requested part number or SKU is obsolete or out of stock?")
            questions.append("Should minimum order quantities and bulk freight discounts be calculated?")
            questions.append("Is technical specification matching strictly restricted to documented OEM tolerances?")
            questions.append("Should urgent vessel delivery lead times be highlighted?")
        else:
            questions.append("What is the primary technical background of the intended end-users?")
            questions.append("How strictly should queries outside the documented knowledge base be refused?")
            questions.append("Are precision calculations or external API integrations required?")
            questions.append("What citation style should be presented with answers?")
            questions.append("What is the expected response brevity and formatting structure?")
        return questions

    def _deduce_canonical_answer(self, question: str, brief: str) -> str:
        q_lower = question.lower()
        if "tone" in q_lower:
            return "Professional, courteous, and authoritative with precise citations."
        elif "currency" in q_lower or "price" in q_lower:
            return "Quote in catalog base currency (USD) and calculate total line items clearly."
        elif "refused" in q_lower or "outside" in q_lower:
            return "Strictly refuse out-of-scope queries using the designated refusal phrasing."
        elif "human" in q_lower or "escalat" in q_lower:
            return "Provide documented policy facts first, then offer HR contact escalation."
        elif "tolerance" in q_lower or "oem" in q_lower:
            return "Adhere strictly to verified technical manufacturer specifications."
        return "Adhere strictly to verified facts in the official repository documents."

    def _extract_must_answer_topics(self, brief: str) -> List[str]:
        brief_lower = brief.lower()
        if "hr" in brief_lower or "shore staff" in brief_lower:
            return [
                "Annual leave, sick leave, and carry-over entitlements",
                "Remote and hybrid working schedules and core hours",
                "Corporate travel allowances and booking procedures",
                "Health, insurance, and medical coverage benefits",
            ]
        elif "spares" in brief_lower or "procurement" in brief_lower:
            return [
                "Marine valves, pumps, and actuator technical specifications",
                "Catalogue part numbers, unit pricing, and stock lead times",
                "Supplier delivery terms, shipping incoterms, and freight lead times",
                "Pressure ratings, flange dimensions, and material grades",
            ]
        return [
            f"Key operational topics described in brief: '{brief[:60]}...'",
            "Documented procedures and technical guidelines",
        ]

    def _extract_potential_ungrounded(self, brief: str) -> List[str]:
        """Extracts candidate edge queries that might exceed documents."""
        brief_lower = brief.lower()
        if "hr" in brief_lower:
            return [
                "Offshore rig drilling hazardous duty pay scales",
                "Executive board level stock dividend disbursements",
            ]
        elif "spares" in brief_lower:
            return [
                "Nuclear submarine reactor turbine maintenance",
                "Fighter jet supersonic fuel injection parts",
            ]
        return ["Unsupported proprietary external systems"]

    def _determine_audience(self, brief: str) -> str:
        brief_lower = brief.lower()
        if "shore staff" in brief_lower:
            return "Corporate shore-based employees, department managers, and HR administrators."
        elif "procurement" in brief_lower or "spares" in brief_lower:
            return "Marine superintendents, procurement officers, and vessel technical engineers."
        return "General enterprise end-users and team members."

    def _determine_tone(self, brief: str) -> str:
        return "Authoritative, objective, disciplined, and helpful with transparent factual citations."

    def _generate_title(self, brief: str) -> str:
        brief_lower = brief.lower()
        if "hr" in brief_lower:
            return "Shore Staff HR Policy Specialist Agent"
        elif "spares" in brief_lower or "procurement" in brief_lower:
            return "Marine Spares Procurement & Technical Assistant"
        return "Enterprise Verified Domain Assistant"

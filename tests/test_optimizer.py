"""Unit tests for critic-optimizer failure classification and targeted patching."""

import unittest
from forgeai.core.models import AgentDefinition, RetrievalConfig, OutputContract, EvalResult
from forgeai.optimizer.classifier import FailureClassifier
from forgeai.optimizer.patcher import TargetedPatcher


class TestOptimizer(unittest.TestCase):
    def setUp(self):
        self.agent_def = AgentDefinition(
            agent_id="agent_opt_test",
            name="Optimization Test Agent",
            version=1,
            system_prompt="Initial system prompt instructions.",
            retrieval_config=RetrievalConfig(top_k=4, chunk_overlap=80, similarity_threshold=0.15),
            tools=["csv_lookup"],
            output_contract=OutputContract(),
        )

    def test_scorecard_aggregation(self):
        results = [
            EvalResult(
                case_id="1", query="q1", category="answerable", agent_response="a1",
                grounded=True, groundedness_score=0.9, factually_correct=True, factuality_score=0.9,
                refusal_correct=True, passed=True
            ),
            EvalResult(
                case_id="2", query="q2", category="answerable", agent_response="a2",
                grounded=False, groundedness_score=0.3, factually_correct=False, factuality_score=0.2,
                refusal_correct=True, passed=False, failure_category="RETRIEVAL_MISS"
            ),
        ]
        scorecard = FailureClassifier.compute_scorecard(iteration=1, results=results)
        self.assertEqual(scorecard.total_cases, 2)
        self.assertEqual(scorecard.passed_cases, 1)
        self.assertEqual(scorecard.pass_rate, 0.5)
        self.assertEqual(scorecard.failure_counts["RETRIEVAL_MISS"], 1)

    def test_targeted_patch_retrieval_miss(self):
        results = [
            EvalResult(
                case_id="1", query="q1", category="answerable", agent_response="a1",
                grounded=False, groundedness_score=0.3, factually_correct=False, factuality_score=0.2,
                refusal_correct=True, passed=False, failure_category="RETRIEVAL_MISS"
            )
        ]
        patched, changes, rationale = TargetedPatcher.apply_patch(self.agent_def, results)
        self.assertEqual(patched.version, 2)
        # Targeted patch must expand top_k and overlap, not regenerate blindly
        self.assertGreater(patched.retrieval_config.top_k, 4)
        self.assertGreater(patched.retrieval_config.chunk_overlap, 80)
        self.assertIn("top_k", changes[0])


class TestEndToEnd(unittest.TestCase):
    def test_chat_runner_offline(self):
        from forgeai.core.document_store import DocumentStore
        from forgeai.core.llm_client import LLMClient
        from forgeai.tools.registry import ToolRegistry
        from forgeai.runner.chat_runner import AgentRuntime

        doc_store = DocumentStore()
        doc_store.raw_documents = {
            "policy.md": "All staff receive 24 working days of annual leave. Submit claims within 30 days."
        }
        doc_store.rebuild_index()

        agent_def = AgentDefinition(
            agent_id="test_runner",
            name="Runner Test",
            system_prompt="You are a helpful assistant.",
            tools=["datetime_provider"],
            output_contract=OutputContract(),
        )
        runtime = AgentRuntime(agent_def, doc_store, LLMClient(), ToolRegistry())
        ans, chunks, tools_used = runtime.run_query("What is the annual leave entitlement?")
        self.assertIn("24", ans)
        self.assertTrue(len(chunks) > 0)


if __name__ == "__main__":
    unittest.main()

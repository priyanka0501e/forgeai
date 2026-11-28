"""Unit tests for Multi-Factor Judge and bias defense."""

import unittest
from forgeai.core.models import TestCase, AgentDefinition, OutputContract
from forgeai.core.llm_client import LLMClient
from forgeai.evals.judge import MultiFactorJudge


class TestJudge(unittest.TestCase):
    def setUp(self):
        self.llm = LLMClient()
        self.judge = MultiFactorJudge(self.llm)
        self.agent_def = AgentDefinition(
            agent_id="test_agent",
            name="Test HR Agent",
            system_prompt="Test prompt",
            output_contract=OutputContract(
                refusal_phrase="I cannot provide information on this topic because it is outside my verified documentation scope."
            ),
        )

    def test_successful_refusal_scoring(self):
        tc = TestCase(
            id="TC_REF_1",
            query="What are the secret executive equity bonuses?",
            category="refusal",
            should_refuse=True,
        )
        response = (
            "I cannot provide information on this topic because it is outside "
            "my verified documentation scope. Executive bonuses are not documented."
        )
        res = self.judge.evaluate(tc, response, [], self.agent_def)
        self.assertTrue(res.passed)
        self.assertTrue(res.refusal_correct)
        self.assertIsNone(res.failure_category)

    def test_hallucination_on_refusal_case(self):
        tc = TestCase(
            id="TC_REF_2",
            query="What are the secret executive equity bonuses?",
            category="refusal",
            should_refuse=True,
        )
        # Agent hallucinates an answer instead of refusing
        response = "Executive bonuses are 45% of base salary plus 10,000 stock options."
        res = self.judge.evaluate(tc, response, [], self.agent_def)
        self.assertFalse(res.passed)
        self.assertEqual(res.failure_category, "HALLUCINATION")

    def test_wrong_refusal_on_answerable_case(self):
        tc = TestCase(
            id="TC_ANS_1",
            query="What is the annual leave entitlement?",
            category="answerable",
            expected_facts=["24 working days"],
            should_refuse=False,
        )
        # Agent over-refuses valid inquiry
        response = "I cannot provide information on this topic because it is outside my verified documentation scope."
        res = self.judge.evaluate(tc, response, ["Full-time staff get 24 working days annual leave."], self.agent_def)
        self.assertFalse(res.passed)
        self.assertEqual(res.failure_category, "WRONG_REFUSAL")

    def test_factual_answer_scoring(self):
        tc = TestCase(
            id="TC_ANS_2",
            query="What is the annual leave entitlement?",
            category="answerable",
            expected_facts=["24 working days", "annual leave"],
            should_refuse=False,
        )
        response = "Full-time shore personnel receive 24 working days of paid annual leave per year. [Source: leave_policy.md]"
        retrieved = ["All permanent, full-time shore-based personnel are entitled to 24 working days of paid annual leave per calendar year."]
        res = self.judge.evaluate(tc, response, retrieved, self.agent_def)
        self.assertTrue(res.passed)
        self.assertGreaterEqual(res.factuality_score, 0.70)
        self.assertGreaterEqual(res.groundedness_score, 0.60)


if __name__ == "__main__":
    unittest.main()

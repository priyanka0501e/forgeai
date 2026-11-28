"""Unit tests for Groundability Guard."""

import unittest
from forgeai.core.document_store import DocumentStore
from forgeai.core.llm_client import LLMClient
from forgeai.intake.groundability import GroundabilityGuard


class TestGroundability(unittest.TestCase):
    def setUp(self):
        self.doc_store = DocumentStore()
        self.doc_store.raw_documents = {
            "hr_policy.md": "All permanent shore staff receive 24 days annual leave. Remote work permitted 2 days."
        }
        self.doc_store.rebuild_index()
        self.llm = LLMClient()
        self.guard = GroundabilityGuard(self.doc_store, self.llm)

    def test_grounded_vs_ungrounded_partitioning(self):
        candidates = [
            "Annual leave entitlements",
            "Remote work schedule",
            "Nuclear submarine propulsion reactor fuel rods",
            "Offshore deep sea oil rig hazardous duty pay",
        ]
        audit, forced_refusals = self.guard.audit("HR shore staff brief", candidates)

        # Verified topics must be grounded
        grounded_topics = [a.topic for a in audit if a.status == "grounded"]
        self.assertIn("Annual leave entitlements", grounded_topics)

        # Completely alien topics must be ungrounded and forced into refusal
        ungrounded_topics = [a.topic for a in audit if a.status == "ungrounded"]
        self.assertIn("Nuclear submarine propulsion reactor fuel rods", ungrounded_topics)
        self.assertIn("Nuclear submarine propulsion reactor fuel rods", forced_refusals)


if __name__ == "__main__":
    unittest.main()

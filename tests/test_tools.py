"""Unit tests for tool registry and safe calculation execution."""

import unittest
from forgeai.tools.registry import SafeCalculator, ToolRegistry


class TestTools(unittest.TestCase):
    def setUp(self):
        self.tabular_sample = {
            "catalog.csv": [
                {"part_number": "BF-V-400", "description": "Wafer Butterfly Valve", "price": "1250"},
                {"part_number": "CP-SW-80", "description": "Centrifugal Seawater Pump", "price": "4800"},
            ]
        }
        self.registry = ToolRegistry(self.tabular_sample)

    def test_safe_calculator_arithmetic(self):
        self.assertEqual(SafeCalculator.evaluate("1250 * 4"), "5000")
        self.assertEqual(SafeCalculator.evaluate("4800 + 1250"), "6050")
        self.assertEqual(SafeCalculator.evaluate("28800 * 0.25"), "7200")
        self.assertEqual(SafeCalculator.evaluate("(100 + 50) / 2"), "75")

    def test_safe_calculator_security(self):
        # Disallow malicious code execution
        res = SafeCalculator.evaluate("__import__('os').system('ls')")
        self.assertTrue("error" in res.lower() or "unsupported" in res.lower())

    def test_csv_lookup(self):
        res = self.registry.execute("csv_lookup", {"query": "BF-V-400"})
        self.assertIn("BF-V-400", res)
        self.assertIn("1250", res)

    def test_tool_filter_strictness(self):
        # HR brief must NEVER attach weather tool
        hr_tools = self.registry.filter_tools_for_brief(
            brief="HR shore staff leave policies",
            must_answer_topics=["Annual leave", "Sick leave"],
            has_csv=False,
        )
        self.assertNotIn("weather_api", hr_tools)
        self.assertNotIn("csv_lookup", hr_tools)
        self.assertIn("datetime_provider", hr_tools)

        # Procurement brief with CSV must attach csv_lookup and calculator
        spares_tools = self.registry.filter_tools_for_brief(
            brief="Vessel spare parts catalogue procurement and pricing calculations",
            must_answer_topics=["Valves", "Unit price quotes"],
            has_csv=True,
        )
        self.assertIn("csv_lookup", spares_tools)
        self.assertIn("calculator", spares_tools)
        self.assertNotIn("weather_api", spares_tools)


if __name__ == "__main__":
    unittest.main()

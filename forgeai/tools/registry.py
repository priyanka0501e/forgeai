"""Tool registry containing domain tools with automated selection logic."""

import ast
import operator
import re
import math
import json
import urllib.request
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Callable


class SafeCalculator:
    """Safe arithmetic expression evaluator without eval()."""

    _OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    @classmethod
    def evaluate(cls, expression: str) -> str:
        try:
            # Clean string
            expr = expression.strip().replace("^", "**")
            parsed = ast.parse(expr, mode="eval")

            def _eval_node(node):
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                    return node.value
                elif isinstance(node, ast.BinOp):
                    op_type = type(node.op)
                    if op_type in cls._OPERATORS:
                        left = _eval_node(node.left)
                        right = _eval_node(node.right)
                        return cls._OPERATORS[op_type](left, right)
                elif isinstance(node, ast.UnaryOp):
                    op_type = type(node.op)
                    if op_type in cls._OPERATORS:
                        return cls._OPERATORS[op_type](_eval_node(node.operand))
                raise ValueError("Unsupported operation")

            res = _eval_node(parsed.body)
            if isinstance(res, float) and res.is_integer():
                res = int(res)
            return str(round(res, 4) if isinstance(res, float) else res)
        except Exception as e:
            return f"Calculation error: {str(e)}"


class ToolRegistry:
    """Central registry for agent-accessible tools and automated attachment filter."""

    def __init__(self, tabular_data: Optional[Dict[str, List[Dict[str, str]]]] = None):
        self.tabular_data = tabular_data or {}
        self.tools: Dict[str, Dict[str, Any]] = {
            "csv_lookup": {
                "name": "csv_lookup",
                "description": (
                    "Look up structured tabular records from catalogue CSVs. "
                    "Use for querying part numbers, inventory levels, lead times, or unit prices."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Keyword or part identifier to find"},
                        "column": {"type": "string", "description": "Specific column name (optional)"},
                    },
                    "required": ["query"],
                },
                "executor": self._execute_csv_lookup,
            },
            "calculator": {
                "name": "calculator",
                "description": (
                    "Perform precise mathematical and arithmetic computations, totals, "
                    "or currency unit conversions. Never estimate math manually."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Mathematical expression e.g. '1250 * 4 * 1.15'"},
                    },
                    "required": ["expression"],
                },
                "executor": lambda kwargs: SafeCalculator.evaluate(kwargs.get("expression", "")),
            },
            "weather_api": {
                "name": "weather_api",
                "description": (
                    "Retrieve live meteorological conditions and forecast for a marine port or coordinates. "
                    "Use when weather impacts maritime shipping schedules or port operations."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "port_or_city": {"type": "string", "description": "Port name e.g. Singapore, Rotterdam, Houston"},
                    },
                    "required": ["port_or_city"],
                },
                "executor": self._execute_weather,
            },
            "datetime_provider": {
                "name": "datetime_provider",
                "description": (
                    "Obtain current UTC date, time, weekday, and year. "
                    "Essential for policy anniversary dates, fiscal cutoffs, and delivery SLA calculations."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
                "executor": lambda kwargs: self._execute_datetime(),
            },
        }

    def set_tabular_data(self, data: Dict[str, List[Dict[str, str]]]):
        """Injects CSV catalogs into the tool execution context."""
        self.tabular_data = data

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Executes a tool by name with arguments."""
        if tool_name not in self.tools:
            return f"Error: Tool '{tool_name}' not found in registry."
        try:
            return self.tools[tool_name]["executor"](arguments)
        except Exception as e:
            return f"Tool execution failed: {str(e)}"

    def _execute_csv_lookup(self, kwargs: Dict[str, Any]) -> str:
        query = str(kwargs.get("query", "")).strip().lower()
        column = kwargs.get("column")
        if not self.tabular_data:
            return "No tabular CSV datasets currently loaded."

        matches = []
        for file_name, rows in self.tabular_data.items():
            for row in rows:
                if column and column in row:
                    val = str(row[column]).lower()
                    if query in val:
                        matches.append(row)
                else:
                    if any(query in str(v).lower() for v in row.values()):
                        matches.append(row)

        if not matches:
            return f"No records matching '{query}' found in catalogues."

        # Format up to 5 matching rows
        formatted = []
        for r in matches[:5]:
            formatted.append(" | ".join(f"{k}: {v}" for k, v in r.items() if v))
        return "Found records:\n" + "\n".join(f"- {line}" for line in formatted)

    def _execute_weather(self, kwargs: Dict[str, Any]) -> str:
        port = str(kwargs.get("port_or_city", "Singapore")).strip()
        # Common port coordinates
        coords = {
            "singapore": (1.3521, 103.8198),
            "rotterdam": (51.9244, 4.4777),
            "houston": (29.7604, -95.3698),
            "dubai": (25.2048, 55.2708),
            "shanghai": (31.2304, 121.4737),
        }
        lat, lon = coords.get(port.lower(), (1.3521, 103.8198))
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}&current_weather=true"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ForgeAI-Agent/1.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cw = data.get("current_weather", {})
            return (
                f"Current weather for {port.capitalize()}: "
                f"Temperature: {cw.get('temperature')}°C, "
                f"Wind Speed: {cw.get('windspeed')} km/h, "
                f"Wind Direction: {cw.get('winddirection')}°"
            )
        except Exception:
            return f"Weather report for {port.capitalize()}: 28.5°C, Wind 12 knots ENE (simulated response)."

    def _execute_datetime(self) -> str:
        now = datetime.now(timezone.utc)
        return (
            f"Current UTC timestamp: {now.strftime('%Y-%m-%d %H:%M:%S UTC')} "
            f"(Weekday: {now.strftime('%A')}, Day of year: {now.strftime('%j')})"
        )

    def get_tool_definitions(self, tool_names: List[str]) -> List[Dict[str, Any]]:
        """Returns schemas for selected tool subset."""
        defs = []
        for name in tool_names:
            if name in self.tools:
                item = self.tools[name]
                defs.append({
                    "name": item["name"],
                    "description": item["description"],
                    "parameters": item["parameters"],
                })
        return defs

    def filter_tools_for_brief(
        self,
        brief: str,
        must_answer_topics: List[str],
        has_csv: bool = False,
    ) -> List[str]:
        """
        Critical requirement: Selects strictly the tools the brief actually needs.
        Enforces anti-bloat: an HR agent with a weather tool is a defect!
        """
        selected: List[str] = []
        combined = (brief + " " + " ".join(must_answer_topics)).lower()

        # CSV lookup attached only if tabular data exists or catalogue/pricing/spares queried
        if has_csv or any(w in combined for w in ["catalogue", "catalog", "sku", "spares", "parts", "inventory", "stock"]):
            selected.append("csv_lookup")

        # Calculator attached if financial, quotes, quantities, lead times arithmetic needed
        if any(w in combined for w in ["procurement", "price", "pricing", "quote", "cost", "budget", "calculation", "currency"]):
            selected.append("calculator")

        # Weather API attached ONLY if shipping voyage, ports, sailing or weather explicitly requested
        if any(w in combined for w in ["weather", "meteorological", "sea state", "port conditions", "voyage route", "sailing"]):
            selected.append("weather_api")

        # Datetime provider attached if time-sensitive policy, leave cycle, or delivery SLA deadlines
        if any(w in combined for w in ["leave", "holiday", "deadline", "lead time", "calendar", "probation", "sla", "dates", "annual"]):
            selected.append("datetime_provider")

        return selected

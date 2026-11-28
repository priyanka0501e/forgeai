"""Generic Chat Runner: Executes declarative agent definitions against queries."""

import re
import json
from typing import Dict, Any, List, Tuple, Optional
from ..core.models import AgentDefinition, OutputContract
from ..core.document_store import DocumentStore
from ..core.llm_client import LLMClient
from ..tools.registry import ToolRegistry


class AgentRuntime:
    """Production runtime that powers any declarative agent definition."""

    def __init__(
        self,
        agent_def: AgentDefinition,
        doc_store: DocumentStore,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
    ):
        self.agent_def = agent_def
        self.doc_store = doc_store
        self.llm = llm_client
        self.tools = tool_registry

    def run_query(self, query: str) -> Tuple[str, List[str], List[str]]:
        """
        Processes a query through the full agent pipeline.
        Returns:
            - response_text: final synthesized answer
            - retrieved_chunks: list of chunk text strings
            - tools_invoked: list of tool names executed
        """
        query_clean = query.strip()
        tools_invoked: List[str] = []
        tool_context_lines: List[str] = []

        # 1. Execute attached tools if applicable
        if "csv_lookup" in self.agent_def.tools:
            # Check for part number, item, or catalog query
            part_match = re.search(r"\b([A-Z]{2,4}-[A-Z0-9-]+|\w+\s+valve|\w+\s+pump)\b", query, re.IGNORECASE)
            if part_match or any(w in query.lower() for w in ["part", "price", "stock", "lead time", "cost", "catalogue"]):
                term = part_match.group(0) if part_match else query.split()[0]
                tool_res = self.tools.execute("csv_lookup", {"query": term})
                tools_invoked.append("csv_lookup")
                tool_context_lines.append(f"[CSV Catalogue Result]\n{tool_res}")

        if "calculator" in self.agent_def.tools:
            # Extract simple math expressions like 1250 * 4 or 6 * 4800
            calc_match = re.search(r"(\d+[\d\s\.\*\+\-\/\(\)]+\d+)", query)
            if calc_match and any(op in calc_match.group(1) for op in ["*", "+", "/", "-"]):
                expr = calc_match.group(1)
                calc_res = self.tools.execute("calculator", {"expression": expr})
                tools_invoked.append("calculator")
                tool_context_lines.append(f"[Calculator Computation: {expr} = {calc_res}]")

        if "datetime_provider" in self.agent_def.tools:
            if any(w in query.lower() for w in ["today", "current date", "year", "now", "time"]):
                dt_res = self.tools.execute("datetime_provider", {})
                tools_invoked.append("datetime_provider")
                tool_context_lines.append(f"[System Time: {dt_res}]")

        # 2. Context retrieval
        retrieval_cfg = self.agent_def.retrieval_config
        retrieved_items = self.doc_store.retrieve(
            query=query_clean,
            top_k=retrieval_cfg.top_k,
            similarity_threshold=retrieval_cfg.similarity_threshold,
        )

        retrieved_chunk_texts = [
            f"[{c[0].source} | Section: {c[0].section}]\n{c[0].text}"
            for c in retrieved_items
        ]

        # 3. Grounded answer generation
        system_prompt = self.agent_def.system_prompt
        context_block = "\n\n".join(tool_context_lines + retrieved_chunk_texts)

        user_prompt = (
            f"User Inquiry: {query_clean}\n\n"
            f"Verified Documentation Context:\n"
            f"{context_block if context_block else '[No matching verified records found]'}\n\n"
            f"Provide an accurate, grounded answer adhering to your output contract and scope rules."
        )

        resp = self.llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=800,
        )

        response_text = resp.text.strip()

        # Enforce citation format if contract requires and citations missing
        if self.agent_def.output_contract.require_citations and retrieved_items:
            if "Source:" not in response_text and "Doc:" not in response_text:
                top_source = retrieved_items[0][0].source
                response_text += f"\n\n[Source: {top_source}]"

        return response_text, [c[0].text for c in retrieved_items], tools_invoked


def run_interactive_cli(agent_json_path: str, docs_dir: str):
    """Launches interactive CLI chat loop for an agent."""
    with open(agent_json_path, "r", encoding="utf-8") as f:
        agent_data = json.load(f)
    agent_def = AgentDefinition(**agent_data)

    doc_store = DocumentStore(
        chunk_size=agent_def.retrieval_config.chunk_size,
        chunk_overlap=agent_def.retrieval_config.chunk_overlap,
    )
    doc_store.load_directory(docs_dir)

    llm = LLMClient()
    tools = ToolRegistry(doc_store.tabular_catalogs)
    runtime = AgentRuntime(agent_def, doc_store, llm, tools)

    print(f"\n{'='*60}")
    print(f" Loaded Agent: {agent_def.name} (v{agent_def.version})")
    print(f" Active Tools: {', '.join(agent_def.tools) or 'None'}")
    print(f" Type 'exit' or 'quit' to terminate chat.")
    print(f"{'='*60}\n")

    while True:
        try:
            query = input("User > ").strip()
            if not query or query.lower() in ["exit", "quit", "q"]:
                break
            ans, chunks, tools_used = runtime.run_query(query)
            print(f"\nAgent > {ans}\n")
            if tools_used:
                print(f"  [Tools Invoked: {', '.join(tools_used)}]")
            print("-" * 50)
        except (KeyboardInterrupt, EOFError):
            break

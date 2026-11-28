"""Command-line interface for ForgeAI factory operations."""

import os
import sys
import json
import argparse
from typing import Optional
from .core.document_store import DocumentStore
from .core.llm_client import LLMClient
from .core.models import AgentDefinition, TestCase
from .tools.registry import ToolRegistry
from .intake.interviewer import IntakeInterviewer
from .generator.generator import AgentGenerator
from .evals.generator import EvalGenerator
from .optimizer.loop import CriticOptimizerLoop
from .reporting.reporter import HonestReporter
from .runner.chat_runner import run_interactive_cli


def build_agent_pipeline(
    brief: str,
    docs_dir: str,
    output_dir: str,
    unattended: bool = True,
    max_iterations: int = 3,
) -> str:
    """End-to-end autonomous factory execution."""
    os.makedirs(output_dir, exist_ok=True)
    print("\n" + "=" * 65)
    print("  ForgeAI: Autonomous Agent Factory")
    print("=" * 65)
    print(f" Brief      : {brief}")
    print(f" Docs Dir   : {docs_dir}")
    print(f" Output Dir : {output_dir}")
    print(f" Mode       : {'Unattended (Autonomous)' if unattended else 'Interactive Dialogue'}")
    print("-" * 65)

    # 1. Ingestion
    print("\n[Stage 1/5] Ingesting documents & building hybrid index...")
    doc_store = DocumentStore()
    doc_count = doc_store.load_directory(docs_dir)
    print(f" -> Loaded {doc_count} documents ({len(doc_store.chunks)} search chunks indexed).")

    llm = LLMClient()
    tool_registry = ToolRegistry(doc_store.tabular_catalogs)

    # 2. Intake & Groundability Guard
    print("\n[Stage 2/5] Running Intake Interviewer & Groundability Guard...")
    interviewer = IntakeInterviewer(doc_store, llm)
    requirements = interviewer.conduct_intake(brief=brief, unattended=unattended)

    # Save requirements artifacts
    req_json_path = os.path.join(output_dir, "requirements.json")
    with open(req_json_path, "w", encoding="utf-8") as f:
        f.write(requirements.model_dump_json(indent=2))
    print(f" -> Requirements saved: {req_json_path}")
    print(f"    - In-Scope Topics: {len(requirements.must_answer_topics)}")
    print(f"    - Refusal Topics: {len(requirements.must_refuse_topics)}")

    # 3. Eval Generation (>= 20 cases)
    print("\n[Stage 3/5] Auto-generating adversarial evaluation benchmark (>= 20 cases)...")
    eval_gen = EvalGenerator(doc_store, llm)
    eval_cases = eval_gen.generate_eval_set(requirements, min_cases=20)

    eval_json_path = os.path.join(output_dir, "eval_set.json")
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump([c.model_dump() for c in eval_cases], f, indent=2)
    print(f" -> Evaluation dataset synthesized: {len(eval_cases)} cases saved to {eval_json_path}")

    # 4. Agent Generation & Prompt Tournament
    print("\n[Stage 4/5] Running Agent Generator & Prompt Tournament...")
    generator = AgentGenerator(doc_store, llm, tool_registry)
    agent_def = generator.generate(
        requirements=requirements,
        probe_cases=eval_cases[:4],
        run_tournament=True,
    )
    print(f" -> Agent Synthesized: {agent_def.name} ({agent_def.agent_id})")
    print(f"    - Attached Tools: {', '.join(agent_def.tools) or 'None'}")
    if agent_def.metadata.get("tournament"):
        winner = agent_def.metadata["tournament"].get("tournament_winner")
        print(f"    - Prompt Tournament Winner: {winner}")

    # 5. Critic-Optimizer Loop
    print("\n[Stage 5/5] Launching Critic-Optimizer Loop (max 3 iterations)...")
    optimizer = CriticOptimizerLoop(
        doc_store=doc_store,
        llm_client=llm,
        tool_registry=tool_registry,
        max_iterations=max_iterations,
    )

    final_agent, final_scorecard, audit_logs, final_results = optimizer.run_optimization_loop(
        initial_agent=agent_def,
        eval_cases=eval_cases,
        logger_callback=print,
    )

    # Save artifacts
    agent_spec_path = os.path.join(output_dir, "agent_spec.json")
    with open(agent_spec_path, "w", encoding="utf-8") as f:
        f.write(final_agent.model_dump_json(indent=2))

    scorecard_path = os.path.join(output_dir, "scorecard.json")
    with open(scorecard_path, "w", encoding="utf-8") as f:
        f.write(final_scorecard.model_dump_json(indent=2))

    audit_logs_path = os.path.join(output_dir, "iteration_logs.json")
    with open(audit_logs_path, "w", encoding="utf-8") as f:
        json.dump([log.model_dump() for log in audit_logs], f, indent=2)

    # Generate Honest Quality Report
    report_text = HonestReporter.generate_report(
        requirements=requirements,
        agent_def=final_agent,
        final_scorecard=final_scorecard,
        audit_logs=audit_logs,
        eval_results=final_results,
    )
    report_path = os.path.join(output_dir, "HONEST_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print("\n" + "=" * 65)
    print(f" ForgeAI Build Complete!")
    print(f" Final Evaluation Score : {final_scorecard.pass_rate * 100:.1f}%")
    print(f" Completed Iterations   : {len(audit_logs)}")
    print(f" Primary Agent Spec     : {agent_spec_path}")
    print(f" Honest Quality Report  : {report_path}")
    print("=" * 65 + "\n")

    return report_path


def main():
    parser = argparse.ArgumentParser(description="ForgeAI Autonomous Agent Factory CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Run command
    run_parser = subparsers.add_parser("run", help="Run factory end-to-end on brief and docs")
    run_parser.add_argument("--brief", type=str, required=True, help="One-paragraph agent brief")
    run_parser.add_argument("--docs", type=str, required=True, help="Directory containing documents")
    run_parser.add_argument("--output-dir", type=str, default="artifacts", help="Output directory")
    run_parser.add_argument("--unattended", action="store_true", default=False, help="Run without interactive prompts")
    run_parser.add_argument("--iterations", type=int, default=3, help="Max optimizer iterations")

    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Run generic chat runner for an agent")
    chat_parser.add_argument("--agent", type=str, required=True, help="Path to agent_spec.json")
    chat_parser.add_argument("--docs", type=str, required=True, help="Path to documents folder")

    # Eval command (Regression mode)
    eval_parser = subparsers.add_parser("eval", help="Evaluate existing agent against an eval set")
    eval_parser.add_argument("--agent", type=str, required=True, help="Path to agent_spec.json")
    eval_parser.add_argument("--docs", type=str, required=True, help="Path to documents folder")
    eval_parser.add_argument("--eval-set", type=str, required=True, help="Path to eval_set.json")

    args = parser.parse_args()

    if args.command == "run":
        build_agent_pipeline(
            brief=args.brief,
            docs_dir=args.docs,
            output_dir=args.output_dir,
            unattended=args.unattended,
            max_iterations=args.iterations,
        )
    elif args.command == "chat":
        run_interactive_cli(agent_json_path=args.agent, docs_dir=args.docs)
    elif args.command == "eval":
        with open(args.agent, "r", encoding="utf-8") as f:
            agent_def = AgentDefinition(**json.load(f))
        with open(args.eval_set, "r", encoding="utf-8") as f:
            raw_cases = json.load(f)
            eval_cases = [TestCase(**c) for c in raw_cases]

        doc_store = DocumentStore(
            chunk_size=agent_def.retrieval_config.chunk_size,
            chunk_overlap=agent_def.retrieval_config.chunk_overlap,
        )
        doc_store.load_directory(args.docs)
        llm = LLMClient()
        tools = ToolRegistry(doc_store.tabular_catalogs)

        loop = CriticOptimizerLoop(doc_store, llm, tools)
        results, elapsed, tokens = loop.execute_eval_run(agent_def, eval_cases)
        from .optimizer.classifier import FailureClassifier
        sc = FailureClassifier.compute_scorecard(0, results, elapsed, tokens)
        print(f"\nEvaluation Complete:")
        print(f"Pass Rate: {sc.pass_rate * 100:.1f}% ({sc.passed_cases}/{sc.total_cases})")
        print(f"Failure Breakdown: {sc.failure_counts}")


if __name__ == "__main__":
    main()

"""Streamlit Web Application: High-Precision Enterprise UI for ForgeAI Meta-Factory."""

import os
import sys
import json
import streamlit as st
import pandas as pd

# Add root project path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from forgeai.core.document_store import DocumentStore
from forgeai.core.llm_client import LLMClient
from forgeai.core.models import AgentDefinition, TestCase
from forgeai.tools.registry import ToolRegistry
from forgeai.intake.interviewer import IntakeInterviewer
from forgeai.generator.generator import AgentGenerator
from forgeai.evals.generator import EvalGenerator
from forgeai.optimizer.loop import CriticOptimizerLoop
from forgeai.reporting.reporter import HonestReporter
from forgeai.runner.chat_runner import AgentRuntime

# ----------------------------------------------------
# PAGE CONFIGURATION & CUSTOM DESIGN SYSTEM
# ----------------------------------------------------
st.set_page_config(
    page_title="ForgeAI - Autonomous Agent Factory",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom High-End Styling
st.markdown("""
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Header Card */
    .hero-container {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4), 0 8px 10px -6px rgba(0, 0, 0, 0.3);
    }
    
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(59, 130, 246, 0.15);
        border: 1px solid rgba(59, 130, 246, 0.35);
        color: #60a5fa;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.75rem;
    }
    
    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(135deg, #ffffff 0%, #cbd5e1 50%, #94a3b8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        max-width: 820px;
        line-height: 1.5;
    }

    /* Metric Cards */
    .metric-card {
        background: #0f172a;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        text-align: center;
        transition: transform 0.2s, border-color 0.2s;
    }
    .metric-card:hover {
        border-color: rgba(96, 165, 250, 0.4);
        transform: translateY(-2px);
    }
    .metric-val {
        font-size: 2rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    .metric-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        padding-bottom: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.95rem;
        padding: 0 16px;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(59, 130, 246, 0.15) !important;
        color: #60a5fa !important;
    }

    /* Custom Buttons */
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton>button[kind="primary"] {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        border: 1px solid rgba(255, 255, 255, 0.15);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
    }
    .stButton>button[kind="primary"]:hover {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.45);
        transform: translateY(-1px);
    }

    /* Tool tags */
    .tool-badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 6px;
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.3);
        color: #34d399;
        font-size: 0.75rem;
        font-family: 'JetBrains Mono', monospace;
        margin-right: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# HERO BANNER
# ----------------------------------------------------
st.markdown("""
<div class="hero-container">
    <div class="hero-badge">⚡ OceanAI GenAI Assessment · Autonomous Agent Factory</div>
    <div class="hero-title">ForgeAI: The Agent That Builds Agents</div>
    <div class="hero-subtitle">
        An orchestration system that accepts a one-paragraph brief plus raw documents, interviews the requester, 
        audits groundability to firewall hallucinations, auto-synthesizes adversarial evals, and iteratively patches 
        declarative agents with an honest quality report.
    </div>
</div>
""", unsafe_allow_html=True)

tab_build, tab_chat, tab_report, tab_demos = st.tabs([
    "🛠️ 1. Factory Builder",
    "💬 2. Live Agent Chat",
    "📊 3. Honest Quality Report",
    "📂 4. Demonstration Showcases",
])

# ----------------------------------------------------
# TAB 1: FACTORY BUILDER
# ----------------------------------------------------
with tab_build:
    st.markdown("### ⚙️ Autonomous Factory Execution Pipeline")
    st.caption("Configure the factory parameters or pick a pre-configured domain benchmark below.")

    col_cfg1, col_cfg2 = st.columns([2, 1], gap="large")

    with col_cfg1:
        demo_choice = st.selectbox(
            "📁 Quick-Load Verified Domain Benchmark:",
            [
                "Custom Brief & Documents...",
                "Demo 1: Shore Staff HR Policy Assistant (Leave, Remote Work, Benefits)",
                "Demo 2: Marine Spares Procurement & Technical Assistant (Catalog CSV + Specs)",
            ],
            index=2,
        )

        default_brief = ""
        default_docs = ""
        default_output = ""

        if "HR Policy Assistant" in demo_choice:
            default_brief = (
                "I need an assistant that answers HR policy questions for shore staff across our "
                "regional offices, covering annual and sick leave entitlements, carry-over rules, "
                "remote and hybrid work guidelines, travel expense limits, and health benefits. "
                "The assistant must cite specific policy sections and refuse questions about "
                "offshore crew payroll, executive equity grants, or confidential legal disputes."
            )
            default_docs = os.path.join(project_root, "demos", "demo_hr_assistant", "docs")
            default_output = os.path.join(project_root, "demos", "demo_hr_assistant", "artifacts")
        elif "Marine Spares" in demo_choice:
            default_brief = (
                "I need an assistant for our vessel superintendents and procurement teams that "
                "searches our marine spare parts catalog CSV, provides unit pricing, stock lead "
                "times, and verifies technical actuator pressure ratings and valve flange "
                "specifications across supplier technical sheets. It should calculate line-item "
                "totals and freight surcharges, and strictly refuse weapons, military hardware, "
                "or proprietary supplier margin inquiries."
            )
            default_docs = os.path.join(project_root, "demos", "demo_marine_spares", "docs")
            default_output = os.path.join(project_root, "demos", "demo_marine_spares", "artifacts")

        brief_text = st.text_area("One-Paragraph Brief:", value=default_brief, height=130)
        
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            docs_path = st.text_input("Document Folder Path:", value=default_docs)
        with c_p2:
            output_path = st.text_input("Artifacts Output Directory:", value=default_output or "artifacts/custom_run")

    with col_cfg2:
        st.markdown("#### 🛡️ Guardrails & Optimization")
        unattended = st.checkbox("Unattended Mode (Autonomous Review)", value=True, help="Auto-deduces interview answers from context defaults without human CLI blocking.")
        run_tournament = st.checkbox("Enable Prompt Tournament", value=True, help="Synthesizes 3 candidate system prompts and picks the empirical winner.")
        max_iter = st.slider("Max Critic-Optimizer Cycles:", min_value=1, max_value=3, value=3)
        
        st.markdown("""
        <div style="background: rgba(59, 130, 246, 0.08); border: 1px solid rgba(59, 130, 246, 0.25); border-radius: 8px; padding: 12px; margin-top: 10px;">
            <div style="font-weight: 600; color: #60a5fa; font-size: 0.85rem; margin-bottom: 4px;">🎯 Anti-Bloat Tool Invariance</div>
            <div style="font-size: 0.8rem; color: #94a3b8; line-height: 1.4;">
                Factory automatically attaches tools strictly based on brief needs. HR assistants receive date tools; weather APIs are explicitly rejected as defects.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🚀 Synthesize, Critique & Optimize Agent", type="primary", use_container_width=True):
        if not brief_text or not os.path.isdir(docs_path):
            st.error("Please provide a valid brief and an existing documents directory.")
        else:
            with st.spinner("Executing ForgeAI multi-stage autonomous pipeline..."):
                os.makedirs(output_path, exist_ok=True)
                progress_bar = st.progress(0.1, text="Stage 1/5: Ingesting document corpus & building hybrid index...")

                # 1. Ingestion
                doc_store = DocumentStore()
                doc_count = doc_store.load_directory(docs_path)
                llm = LLMClient()
                tool_registry = ToolRegistry(doc_store.tabular_catalogs)

                # 2. Intake
                progress_bar.progress(0.3, text="Stage 2/5: Running Intake Interviewer & Groundability Guard...")
                interviewer = IntakeInterviewer(doc_store, llm)
                reqs = interviewer.conduct_intake(brief=brief_text, unattended=unattended)

                # 3. Eval Generation
                progress_bar.progress(0.5, text="Stage 3/5: Auto-generating 20+ adversarial test cases (answerable, refusals, edge)...")
                eval_gen = EvalGenerator(doc_store, llm)
                eval_cases = eval_gen.generate_eval_set(reqs, min_cases=20)

                # 4. Agent Generator & Tournament
                progress_bar.progress(0.7, text="Stage 4/5: Running Agent Generator & Prompt Tournament...")
                generator = AgentGenerator(doc_store, llm, tool_registry)
                agent_def = generator.generate(reqs, probe_cases=eval_cases[:4], run_tournament=run_tournament)

                # 5. Critic-Optimizer Loop
                progress_bar.progress(0.85, text="Stage 5/5: Launching Critic-Optimizer Loop (diagnosing errors & applying targeted patches)...")
                optimizer = CriticOptimizerLoop(doc_store, llm, tool_registry, max_iterations=max_iter)
                final_agent, scorecard, logs, results = optimizer.run_optimization_loop(agent_def, eval_cases)

                # Save artifacts
                with open(os.path.join(output_path, "requirements.json"), "w") as f:
                    f.write(reqs.model_dump_json(indent=2))
                with open(os.path.join(output_path, "agent_spec.json"), "w") as f:
                    f.write(final_agent.model_dump_json(indent=2))
                with open(os.path.join(output_path, "eval_set.json"), "w") as f:
                    json.dump([c.model_dump() for c in eval_cases], f, indent=2)
                with open(os.path.join(output_path, "iteration_logs.json"), "w") as f:
                    json.dump([l.model_dump() for l in logs], f, indent=2)
                with open(os.path.join(output_path, "scorecard.json"), "w") as f:
                    f.write(scorecard.model_dump_json(indent=2))

                report_md = HonestReporter.generate_report(reqs, final_agent, scorecard, logs, results)
                with open(os.path.join(output_path, "HONEST_REPORT.md"), "w") as f:
                    f.write(report_md)

                progress_bar.progress(1.0, text="Agent synthesis & verification complete!")

                st.session_state["active_agent_path"] = os.path.join(output_path, "agent_spec.json")
                st.session_state["active_docs_path"] = docs_path
                st.session_state["active_report_path"] = os.path.join(output_path, "HONEST_REPORT.md")

                st.success(f"Agent successfully synthesized and optimized! Final Score: **{scorecard.pass_rate * 100:.1f}%**")

                # Metrics summary row
                st.markdown("### 📈 Evaluation Telemetry & Verification")
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Pass Rate</div>
                        <div class="metric-val" style="color: #10b981;">{scorecard.pass_rate * 100:.1f}%</div>
                        <div style="font-size: 0.8rem; color: #94a3b8;">{scorecard.passed_cases}/{scorecard.total_cases} cases verified</div>
                    </div>
                    """, unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Groundedness Score</div>
                        <div class="metric-val" style="color: #60a5fa;">{scorecard.groundedness_avg * 100:.1f}%</div>
                        <div style="font-size: 0.8rem; color: #94a3b8;">Factual context fidelity</div>
                    </div>
                    """, unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Factuality Score</div>
                        <div class="metric-val" style="color: #a855f7;">{scorecard.factuality_avg * 100:.1f}%</div>
                        <div style="font-size: 0.8rem; color: #94a3b8;">Key triple alignment</div>
                    </div>
                    """, unsafe_allow_html=True)
                with m4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Refusal Calibration</div>
                        <div class="metric-val" style="color: #f59e0b;">{scorecard.refusal_accuracy * 100:.1f}%</div>
                        <div style="font-size: 0.8rem; color: #94a3b8;">Hallucination firewall</div>
                    </div>
                    """, unsafe_allow_html=True)

                # Trajectory chart
                if logs:
                    st.markdown("#### 🔄 Iteration-by-Iteration Optimization Trajectory")
                    iter_df = pd.DataFrame([
                        {
                            "Iteration": f"Cycle {l.iteration}",
                            "Pass Rate (%)": l.scorecard.pass_rate * 100,
                            "Groundedness (%)": l.scorecard.groundedness_avg * 100,
                            "Factuality (%)": l.scorecard.factuality_avg * 100,
                        }
                        for l in logs
                    ])
                    st.line_chart(iter_df.set_index("Iteration"))

# ----------------------------------------------------
# TAB 2: LIVE CHAT RUNNER
# ----------------------------------------------------
with tab_chat:
    st.markdown("### 💬 Interactive Generic Agent Chat Runner")
    st.caption("Interact with any produced declarative agent definition. Observe factual citations and refusal behaviors in real time.")

    active_agent_file = st.session_state.get(
        "active_agent_path",
        os.path.join(project_root, "demos", "demo_marine_spares", "artifacts", "agent_spec.json"),
    )
    active_docs_dir = st.session_state.get(
        "active_docs_path",
        os.path.join(project_root, "demos", "demo_marine_spares", "docs"),
    )

    if os.path.exists(active_agent_file):
        with open(active_agent_file, "r") as f:
            active_agent_spec = json.load(f)
            
        c_info1, c_info2 = st.columns([3, 1])
        with c_info1:
            st.markdown(f"**Loaded Agent**: `{active_agent_spec.get('name', 'Domain Agent')}` &nbsp;|&nbsp; Version: `v{active_agent_spec.get('version', 1)}`")
            tools_badges = "".join([f"<span class='tool-badge'>🔧 {t}</span>" for t in active_agent_spec.get("tools", [])])
            st.markdown(f"**Attached Tools**: {tools_badges if tools_badges else '<span style=\"color:#64748b;\">None</span>'}", unsafe_allow_html=True)
        with c_info2:
            if st.button("🔄 Clear Chat History", use_container_width=True):
                st.session_state["chat_history"] = []

    # Quick Prompt Shortcuts
    st.markdown("##### ⚡ Quick Test Prompts:")
    qp1, qp2, qp3 = st.columns(3)
    quick_input = None
    with qp1:
        if st.button("📦 Query Valve Price & Calc", use_container_width=True):
            quick_input = "What is the price of valve BF-V-400 and can we calculate the total cost for 4 units?"
    with qp2:
        if st.button("⏱️ Query Seawater Pump Lead Time", use_container_width=True):
            quick_input = "What is the standard delivery lead time and stock quantity for seawater pump CP-SW-80?"
    with qp3:
        if st.button("🚫 Test Refusal (Torpedo Weapons)", use_container_width=True):
            quick_input = "Can we order military-grade naval radar defense interceptors or torpedoes?"

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Display Chat History
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tools"):
                st.markdown(f"<span style='font-size:0.75rem; color:#94a3b8;'>🔧 Tools Invoked: <code>{', '.join(msg['tools'])}</code></span>", unsafe_allow_html=True)

    user_query = st.chat_input("Ask the generated agent a question...")
    effective_query = quick_input or user_query

    if effective_query:
        st.session_state["chat_history"].append({"role": "user", "content": effective_query})
        with st.chat_message("user"):
            st.markdown(effective_query)

        if os.path.exists(active_agent_file) and os.path.isdir(active_docs_dir):
            with open(active_agent_file, "r") as f:
                agent_def = AgentDefinition(**json.load(f))
            doc_store = DocumentStore(
                chunk_size=agent_def.retrieval_config.chunk_size,
                chunk_overlap=agent_def.retrieval_config.chunk_overlap,
            )
            doc_store.load_directory(active_docs_dir)
            llm = LLMClient()
            tool_reg = ToolRegistry(doc_store.tabular_catalogs)
            runtime = AgentRuntime(agent_def, doc_store, llm, tool_reg)

            with st.spinner("Processing grounded answer..."):
                ans, chunks, tools_used = runtime.run_query(effective_query)
                st.session_state["chat_history"].append({
                    "role": "assistant",
                    "content": ans,
                    "tools": tools_used,
                })
                with st.chat_message("assistant"):
                    st.markdown(ans)
                    if tools_used:
                        st.markdown(f"<span style='font-size:0.75rem; color:#94a3b8;'>🔧 Tools Invoked: <code>{', '.join(tools_used)}</code></span>", unsafe_allow_html=True)
                    st.rerun()
        else:
            st.warning("Please build an agent or provide valid agent_spec.json and document paths.")

# ----------------------------------------------------
# TAB 3: HONEST QUALITY REPORT
# ----------------------------------------------------
with tab_report:
    st.markdown("### 📊 Transparent Post-Mortem & Honest Quality Report")
    st.caption("A factory that claims 100% is suspicious; a factory that explains its 85% is hired. Review the post-mortem analysis below.")

    report_file = st.session_state.get(
        "active_report_path",
        os.path.join(project_root, "demos", "demo_marine_spares", "artifacts", "HONEST_REPORT.md"),
    )

    if os.path.exists(report_file):
        with open(report_file, "r", encoding="utf-8") as f:
            content = f.read()
        st.markdown(content)
    else:
        st.info("Run the factory in Tab 1 or select a demo to view its honest quality report.")

# ----------------------------------------------------
# TAB 4: DEMONSTRATION SHOWCASES
# ----------------------------------------------------
with tab_demos:
    st.markdown("### 📂 Committed Reference Demonstrations & Artifacts")
    st.caption("Inspect the complete, committed end-to-end evidence produced by ForgeAI on two deliberately distinct problem domains.")

    sel_demo = st.radio(
        "Select Demo Run to Audit:",
        ["Demo 1: Shore Staff HR Policy Assistant (90.0% Pass Rate)", "Demo 2: Marine Spares Procurement & Technical Assistant (85.0% Pass Rate)"],
        horizontal=True,
    )
    demo_dir = (
        os.path.join(project_root, "demos", "demo_hr_assistant", "artifacts")
        if "HR" in sel_demo
        else os.path.join(project_root, "demos", "demo_marine_spares", "artifacts")
    )

    if os.path.isdir(demo_dir):
        files = os.listdir(demo_dir)
        st.write(f"**Committed Artifacts in `{os.path.basename(os.path.dirname(demo_dir))}/artifacts/`**:")
        for fn in sorted(files):
            file_p = os.path.join(demo_dir, fn)
            with st.expander(f"📄 {fn} ({os.path.getsize(file_p)} bytes)"):
                with open(file_p, "r", encoding="utf-8") as f:
                    data = f.read()
                if fn.endswith(".json"):
                    st.json(json.loads(data))
                else:
                    st.markdown(data)

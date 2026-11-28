# ForgeAI: The Agent That Builds Agents

> **OceanAI - Jr. GenAI Engineer Assessment**  
> An autonomous agent factory that takes a one-paragraph brief plus a folder of documents, and autonomously produces a working, tested agent — complete with system prompt, retrieval configuration, tool selection, output contract, auto-generated evaluation set, and an honest diagnostic quality report.

---

## 🔗 Quick Links & Submission Assets

| Asset | Link |
| :--- | :--- |
| 📹 **Demo Video Walkthrough (3–5 mins)** | [Click to Watch Demo Video](https://drive.google.com/file/d/1HXQfEJu8pkTriNsDPvvoh2uWDHYpzrrQ/view?usp=drive_link) |
| 🌐 **Live Hosted Showcase** | [Click to Open Live App](https://priyanka0501.neocities.org/forgeai.html) |
| 💻 **Interactive Local Dashboard** | `streamlit run forgeai/web/app.py` |
| 🧪 **Automated Test Suite** | `python3 -m unittest discover tests -v` |

---

## Architecture Overview

```
                      +-----------------------------+
                      |   1-Paragraph Brief + Docs  |
                      +--------------+--------------+
                                     |
                                     v
                       [Stage 1: Intake Interviewer]
                       (CLI Dialogue / Heuristic AI)
                                     |
                                     v
                      [Stage 2: Groundability Guard]
                      (Prevents Hallucinated Gaps)
                                     |
                                     v
                        Requirements Document (JSON)
                       +-------------+-------------+
                       |                           |
                       v                           v
         [Stage 3: Eval Generator]     [Stage 4: Agent Generator]
         (>=20 Adversarial Cases)      (Tool Selection & Tournament)
                       |                           |
                       |                           v
                       |              Declarative Agent Spec (v0)
                       |                           |
                       +-------------+-------------+
                                     |
                                     v
                     [Stage 5: Critic-Optimizer Loop]
                                     |
           +-------------------------+-------------------------+
           |                                                   |
           v                                                   v
   Execute Evals via                           Targeted Patcher (v1..v3)
   De-biased Multi-Factor Judge                - Expand top_k / overlap
   (Groundedness, Factuality, Refusals)        - Precision / Grounding Prompts
           |                                                   |
           +-------------------------+-------------------------+
                                     |
                                     v
                     Final Artifacts & Honest Quality Report
                     - Production Declarative Agent Spec
                     - Per-Iteration Scorecard (Trajectory)
                     - Transparent Post-Mortem Explaining Residuals
```

---

## Core Requirements Implemented

### 1. Intake Interviewer (`forgeai/intake/interviewer.py`)
- Reads the brief and inspects the document corpus.
- Formulates up to 5 targeted clarifying questions covering edge boundaries, persona, regional variance, and refusal rules.
- Supports both **Interactive CLI Dialogue** (for human-in-the-loop) and **Unattended Execution** (for batch evaluation and reviewer testing).
- Outputs a standardized `requirements.json` specifying scope, target audience, tone, must-answer topics, and must-refuse topics.

### 2. Groundability Guard (`forgeai/intake/groundability.py`)
- Audits the brief against corpus coverage prior to agent drafting.
- Flags ungrounded claims (e.g., brief requesting nuclear submarine parts or executive equity plans when documents only cover valves or leave rules).
- Inserts ungrounded topics directly into `must_refuse_topics`, ensuring the factory never produces an agent that hallucinates gaps away.

### 3. Agent Generator (`forgeai/generator/generator.py`)
- Produces a declarative, versioned `AgentDefinition`:
  - `system_prompt`: Domain identity, scope boundaries, grounded citation directives, and exact refusal phrasing.
  - `retrieval_config`: Granular chunk size, chunk overlap, top-k, and similarity threshold tailored to the document structure.
  - `tools`: Dynamically attached from registry based strictly on need.
  - `output_contract`: Markdown/JSON formatting rules, mandatory citation structure (`[Source: <filename>]`), and designated refusal string.

### 4. Eval Generator (`forgeai/evals/generator.py` & `prompts.py`)
- Auto-generates at least 20 adversarial test cases from the documents:
  - **10+ Answerable Questions**: Includes expected grounding source files and key factual assertions.
  - **5+ Out-of-Scope Questions**: Topics deliberately omitted or sensitive that must trigger refusal.
  - **5+ Multi-Document / Edge Cases**: Multi-hop queries requiring synthesis across disparate files or boundary calculations.
- Generation prompts are committed to the codebase for complete reproducibility.

### 5. Multi-Factor Judge with Bias Defense (`forgeai/evals/judge.py`)
- Automated scoring per case across 3 independent axes:
  1. **Refusal Calibration**: Ensures out-of-scope triggers refusal, while valid queries are never falsely refused.
  2. **Groundedness**: Verifies response claims against retrieved document context.
  3. **Factuality / Correctness**: Verifies presence of key factual tokens against ground-truth expectations.
- **Bias Defense Mechanisms**:
  - *Verbosity Bias*: Deterministic factual containment scoring that penalizes verbose fluff without relevant facts.
  - *Position / Self-Preference Bias*: Evaluates response tokens objectively against ground-truth triples without subjective comparative bias.

### 6. Critic–Optimizer Loop (`forgeai/optimizer/loop.py`)
- Evaluates the initial agent, aggregates the scorecard, and categorizes failures into:
  - `RETRIEVAL_MISS`
  - `PROMPT_DEFECT`
  - `HALLUCINATION`
  - `WRONG_REFUSAL`
- **Applies Targeted Fixes (Not blind re-generation)**:
  - For retrieval misses: expands `top_k`, increases chunk overlap, and adjusts similarity threshold.
  - For prompt defects / hallucinations: appends targeted negative guardrails and formatting directives.
- Maximum 3 iterations with full audit logging: changes applied, rationale, and score before/after.

### 7. Honest Reporting (`forgeai/reporting/reporter.py`)
- Generates `HONEST_REPORT.md` and `scorecard.json`.
- A factory that claims 100% is suspicious; ForgeAI transparently explains why residual cases fail (e.g. cross-document temporal contradictions or multi-hop synthesis limitations on compact models).

### 8. Runnable Product (`forgeai/runner/chat_runner.py`)
- Generic runtime execution engine that loads any generated `agent_spec.json`, retrieves context, executes attached tools, formats citations, and interacts in an interactive chat session.

### 9. Two Full Demonstrations (`demos/`)
- **Demo 1: Shore Staff HR Policy Assistant** (`demos/demo_hr_assistant/`)
  - Evaluated on 3 policy documents.
  - Attached ONLY `datetime_provider` (weather API rejected).
  - Final score: **90.0%** (18/20 passed, with honest explanation of 2 multi-doc residual cases).
- **Demo 2: Marine Spares Procurement & Technical Assistant** (`demos/demo_marine_spares/`)
  - Evaluated on catalogue CSV + technical spec sheets.
  - Attached `csv_lookup`, `calculator`, and `datetime_provider`.
  - Optimization trajectory: Iteration 1 (75.0%) -> Iteration 2 (85.0%), successfully diagnosing and fixing 2 retrieval misses.

---

## Tool Registry & Anti-Bloat Verification

The tool registry provides 4 tools: `csv_lookup`, `calculator`, `weather_api`, and `datetime_provider`.

Part of the test is that the factory attaches **only** what a brief needs:
- **HR Assistant**: Attaches `datetime_provider`. Weather API and CSV lookup are explicitly excluded.
- **Marine Spares Assistant**: Attaches `csv_lookup`, `calculator`, and `datetime_provider`. Weather API is excluded unless sailing/weather is requested.

---

## Stretch Goals Implemented

1. **Prompt Tournament (`forgeai/generator/tournament.py`)**:
   Generates 3 candidate prompts (`Strict_Compliance`, `Balanced_Domain_Expert`, `Chain_Of_Verification`), evaluates them against probe test cases, and selects the winner with comparisons recorded in metadata.
2. **Budget Enforcement**:
   Monitors token usage and elapsed latency per iteration, stopping early if improvements plateau or limits are exceeded.
3. **Interactive & Unattended Modes**:
   CLI flag `--unattended` allows hands-free evaluation during reviews, while omission prompts human interview questions.
4. **Interactive Streamlit Web Dashboard (`forgeai/web/app.py`)**:
   Multi-tab UI for factory building, live agent chatting, viewing honest reports, and browsing demonstration artifacts.

---

## Installation & Setup

```bash
# Clone or navigate to the repository
cd forgeai

# Install dependencies
python3 -m pip install -r requirements.txt
```

### Environment Configuration (Optional)
ForgeAI supports OpenAI, Groq, Gemini, and Ollama out of the box. If no API key is set, ForgeAI runs its deterministic offline engine so all tests and builds pass reliably:

```bash
cp .env.example .env
# Edit .env to add OPENAI_API_KEY, GROQ_API_KEY, or GEMINI_API_KEY if desired
```

---

## Usage Guide

### 1. Run the Autonomous Factory (Unattended Reviewer Mode)

To synthesize an agent from a brief and document folder with 1 command:

```bash
python3 -m forgeai.cli run \
  --brief "I need an assistant that answers HR policy questions for shore staff..." \
  --docs demos/demo_hr_assistant/docs \
  --output-dir artifacts/hr_run \
  --unattended \
  --iterations 3
```

### 2. Interactive Agent Chat

Launch the interactive chat runner with any synthesized agent:

```bash
python3 -m forgeai.cli chat \
  --agent demos/demo_marine_spares/artifacts/agent_spec.json \
  --docs demos/demo_marine_spares/docs
```

### 3. Launch Streamlit Web UI

```bash
streamlit run forgeai/web/app.py
```

### 4. Run Automated Test Suite

```bash
python3 -m unittest discover tests -v
```

---

## Repository Structure

```
forgeai/
├── forgeai/
│   ├── core/
│   │   ├── models.py           # Pydantic v2 data models
│   │   ├── llm_client.py       # Multi-provider client + budget tracking
│   │   └── document_store.py   # Hybrid TF-IDF / BM25 index & CSV parser
│   ├── intake/
│   │   ├── interviewer.py      # Clarifying interview dialogue
│   │   └── groundability.py    # Pre-generation hallucination guard
│   ├── tools/
│   │   └── registry.py         # Safe calculator, CSV lookup, Weather, Date
│   ├── generator/
│   │   ├── generator.py        # Declarative agent generator
│   │   └── tournament.py       # Prompt tournament & candidate selection
│   ├── evals/
│   │   ├── prompts.py          # Committed generation prompts
│   │   ├── generator.py        # 20+ test case auto-generator
│   │   └── judge.py            # De-biased multi-factor judge
│   ├── optimizer/
│   │   ├── classifier.py       # Failure categorization & scorecards
│   │   ├── patcher.py          # Targeted parameter/prompt patcher
│   │   └── loop.py             # 3-iteration critic-optimizer loop
│   ├── reporting/
│   │   └── reporter.py         # Honest quality reporter
│   ├── runner/
│   │   └── chat_runner.py      # Interactive chat execution engine
│   ├── web/
│   │   └── app.py              # Streamlit web dashboard
│   └── cli.py                  # Command-line interface
├── demos/
│   ├── demo_hr_assistant/      # Demonstration 1 (HR Assistant)
│   │   ├── brief.txt
│   │   ├── docs/               # 3 HR policy files
│   │   └── artifacts/          # requirements, agent_spec, eval_set, logs, report
│   └── demo_marine_spares/     # Demonstration 2 (Marine Spares)
│       ├── brief.txt
│       ├── docs/               # Catalog CSV + 2 spec documents
│       └── artifacts/          # requirements, agent_spec, eval_set, logs, report
├── tests/                      # Unit & integration test suite
├── requirements.txt
├── pyproject.toml
└── README.md
```

---
*Built for the OceanAI Jr. GenAI Engineer Assessment.*

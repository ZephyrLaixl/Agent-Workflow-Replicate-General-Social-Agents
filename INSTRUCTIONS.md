# GSA Replication - Agentic Workflow Instructions

This document provides step-by-step instructions for an AI agent (or human-AI team) to replicate the General Social Agents (GSA) paper using the 11-20 Money Request Game.

## Overview

**Paper:** Manning, B. S., & Horton, J. J. (2025). General Social Agents. arXiv:2508.17407.

**Goal:** Build AI agents that predict human behavior in strategic games by optimizing natural language prompts based on social science theory.

**Target Figures:**
- Figure 1: Basic 11-20 game - Baseline vs Optimized AI
- Figure 2: Validation on cycle and costless variants
- Figure 3: Atheoretical agents (historical figures, MBTI)
- Figure 4: Novel game predictions (1-10, 1-7 variants)

---

## Workflow Phases

```
┌─────────────────────────────────────────────────────────────────┐
│  Phase 1: Project Setup                                         │
│  → STOP-AND-CHECK 1: Environment verified                       │
├─────────────────────────────────────────────────────────────────┤
│  Phase 2: Paper Understanding                                   │
│  → STOP-AND-CHECK 2: Paper summary approved                     │
├─────────────────────────────────────────────────────────────────┤
│  Phase 3: Data Preparation                                      │
│  → STOP-AND-CHECK 3: Human data validated                       │
├─────────────────────────────────────────────────────────────────┤
│  Phase 4: Core Implementation                                   │
│  → STOP-AND-CHECK 4: Baseline results match expectations        │
├─────────────────────────────────────────────────────────────────┤
│  Phase 5: Full Experiment Execution                             │
│  → STOP-AND-CHECK 5: Optimization results verified              │
├─────────────────────────────────────────────────────────────────┤
│  Phase 6: Figure Generation & Report                            │
│  → Final deliverables                                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## Phase 1: Project Setup

**Purpose:** Establish the development environment and gather all necessary resources.

### Tasks

#### Task 1.1: Create Project Directory

```bash
# Create the project structure
mkdir -p gsa_replication/{agents,core,tools,data,outputs,logs,docs}
cd gsa_replication

# Initialize git
git init
git config user.name "Your Name"
git config user.email "your@email.com"
```

#### Task 1.2: Create Python Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install openai numpy pandas scipy matplotlib python-dotenv tenacity
pip freeze > requirements.txt
```

#### Task 1.3: Setup API Credentials

Create `.env` file with your API keys:

```bash
# DeepSeek (recommended for cost-effective replication)
DEEPSEEK_API_KEY=your-key-here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# Alternative: SiliconFlow (Qwen3.5-27B)
SILICONFLOW_API_KEY=your-key-here
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
SILICONFLOW_MODEL=Qwen/Qwen3.5-27B
```

#### Task 1.4: Verify Environment

Run the verification script:

```bash
python scripts/verify_setup.py
```

Expected output:
- ✓ Python version >= 3.9
- ✓ All packages imported successfully
- ✓ API credentials loaded
- ✓ Test API call successful

---

### 🛑 STOP-AND-CHECK POINT 1: Environment Verification

**What to review:**
- All dependencies installed correctly
- API credentials are valid (test call succeeds)
- Output directories are writable

**Success criteria:**
- `verify_setup.py` passes all checks
- Can make a successful test API call

**If check fails:**
- Do NOT proceed to Phase 2
- Debug environment issues first
- Contact instructor if API access problems persist

---

## Phase 2: Paper Understanding

**Purpose:** Ensure the agent thoroughly understands the paper before implementation.

### Tasks

#### Task 2.1: Load and Parse Paper

```python
from agents.planner_agent import PlannerAgent

# Initialize agent
agent = PlannerAgent()

# Parse paper PDF
paper_summary = agent.parse_paper(
    pdf_path="docs/GSA_paper.pdf",
    focus_areas=["methodology", "experimental_design", "results"]
)
```

#### Task 2.2: Extract Key Information

Fill out the Paper Understanding Template in `docs/paper_template.md`:

```markdown
## Research Question
[What is the main research question?]

## Identification Strategy
[What methodology do they use?]

## Data Sources
[What data is used? Source? Sample size?]

## Key Variables
[Independent variables, dependent variables, controls]

## Main Specifications
[Equations, models, estimators]

## Core Findings
[Main results with effect sizes]

## Citations to Verify
- Arad & Rubinstein (2012) - 11-20 game
- [Add all cited papers with DOI/arXiv links]
```

#### Task 2.3: Verify Citations

For each citation:
1. Search Google Scholar / arXiv
2. Verify the paper exists
3. Confirm the citation accurately represents the source
4. Flag any potential hallucinations

```bash
# Use the citation verification tool
python scripts/verify_citations.py --input docs/paper_template.md
```

---

### 🛑 STOP-AND-CHECK POINT 2: Paper Understanding Summary

**What to review:**
- Paper summary completeness and accuracy
- All citations verified with real sources
- Understanding of methodology is correct

**Success criteria:**
- `docs/paper_template.md` is fully filled out
- Zero hallucinated citations
- Methodology section correctly describes level-k reasoning and optimization

**If check fails:**
- Revise paper understanding
- Re-read original paper sections
- Consult additional literature

---

## Phase 3: Data Preparation

**Purpose:** Load, validate, and understand the human experimental data.

### Tasks

#### Task 3.1: Obtain Human Data

The human data from Arad & Rubinstein (2012) is embedded in `data/human_data.csv`.

Verify the data matches the paper's Table 1-3:

```python
import pandas as pd

df = pd.read_csv("data/human_data.csv")
print(df)

# Expected totals:
# Basic: N=108
# Cycle: N=103
# Costless: N=100
```

#### Task 3.2: Validate Data Distribution

```python
def validate_data():
    basic_total = df["basic_count"].sum()
    cycle_total = df["cycle_count"].sum()
    costless_total = df["costless_count"].sum()

    assert basic_total == 108, f"Basic total should be 108, got {basic_total}"
    assert cycle_total == 103, f"Cycle total should be 103, got {cycle_total}"
    assert costless_total == 100, f"Costless total should be 100, got {costless_total}"

    print("✓ All data validations passed!")
```

#### Task 3.3: Visualize Human Data

Create a preliminary visualization:

```bash
python scripts/plot_human_data.py --output outputs/human_data_preview.png
```

Compare with paper's figures to ensure data looks correct.

---

### 🛑 STOP-AND-CHECK POINT 3: Human Data Validation

**What to review:**
- Data totals match expected sample sizes
- PMF distributions visually match paper's figures
- No data loading errors or missing values

**Success criteria:**
- All assertions pass
- `outputs/human_data_preview.png` looks similar to paper's Figure 1

**If check fails:**
- Do NOT proceed to implementation
- Check data file encoding and format
- Verify data source against original paper tables

---

## Phase 4: Core Implementation

**Purpose:** Implement the core GSA methodology.

### Tasks

#### Task 4.1: Implement Game Specifications

```python
# core/games.py
@dataclass(frozen=True)
class GameSpec:
    game_id: str
    min_action: int
    max_action: int
    description: str
    variant: str

def game_11_20_basic() -> GameSpec:
    return GameSpec(
        game_id="11_20_basic",
        min_action=11,
        max_action=20,
        description="...",
        variant="basic"
    )
```

#### Task 4.2: Implement Prompt Templates

```python
# core/prompts.py
def level_k_prompt(k: int) -> PromptSpec:
    return PromptSpec(
        prompt_id=f"level_k_{k}",
        system=f"You are a level-{k} thinker...",
        user_template="..."
    )
```

#### Task 4.3: Implement LLM Sampling

```python
# agents/runner_agent.py
def sample_from_prompt(llm, game, prompt, sample_budget=60):
    """Sample actions from a single prompt."""
    actions = []
    for _ in range(sample_budget):
        response = llm.chat(...)
        action = parse_action(response.text)
        if action:
            actions.append(action)
    return compute_pmf(actions)
```

#### Task 4.4: Run Baseline Experiment

```bash
python experiments/run_baseline.py --provider deepseek --sample-budget 60
```

Expected output:
- Baseline KL divergence ≈ 2-4 (unoptimized prompt)

---

### 🛑 STOP-AND-CHECK POINT 4: Baseline Results

**What to review:**
- Baseline KL divergence is in expected range
- LLM responses are being parsed correctly
- Sample distributions look reasonable

**Success criteria:**
- Baseline KL between 1.5 and 5.0
- At least 80% of responses successfully parsed

**If check fails:**
- Review prompt templates for clarity
- Check action parsing logic
- Verify LLM API is responding correctly

---

## Phase 5: Full Experiment Execution

**Purpose:** Run the full optimization and validation experiments.

### Tasks

#### Task 5.1: Run Strategic Prompts Optimization

```bash
python experiments/run_strategic.py \
    --provider deepseek \
    --sample-budget 60 \
    --distance kl
```

This will:
1. Sample from all strategic prompts (baseline, level-k, ranges)
2. Optimize mixture weights using SLSQP
3. Save results to `outputs/<run_id>/`

#### Task 5.2: Run Cross-Validation

```bash
python experiments/run_validation.py \
    --weights-from outputs/<run_id>/weights.json \
    --games cycle costless
```

#### Task 5.3: Run Atheoretical Agents

```bash
python experiments/run_atheoretical.py \
    --provider deepseek \
    --sample-budget 60 \
    --categories historical myers_briggs always_n
```

#### Task 5.4: Analyze Results

```bash
python experiments/analyze_results.py \
    --run-id <run_id> \
    --output analysis_outputs/
```

---

### 🛑 STOP-AND-CHECK POINT 5: Optimization Results

**What to review:**
- Optimized KL < Baseline KL (improvement achieved)
- Validation results show generalization
- Mixture weights are interpretable

**Success criteria:**
- Selection method achieves KL reduction > 50%
- Validation KL is within 2x of training KL

**If check fails:**
- Check optimization constraints
- Review sample budget (may need more samples)
- Verify prompt quality

---

## Phase 6: Figure Generation & Report

**Purpose:** Generate publication-quality figures and write the replication report.

### Tasks

#### Task 6.1: Generate Figures

```bash
python scripts/generate_figures.py \
    --run-id <run_id> \
    --figures 1,2,3,4 \
    --output outputs/final_figures/
```

Expected outputs:
- `figure1_basic_game.png`
- `figure2_validation_games.png`
- `figure3_atheoretical_agents.png`
- `figure4_novel_games.png`

#### Task 6.2: Write Replication Report

Use the template in `docs/replication_report_template.md`:

```markdown
# GSA Replication Report

## Abstract
[Brief summary of replication]

## Methodology
[How you replicated]

## Results
[Tables and figures comparing original vs replication]

## Discrepancies
[Any differences and potential causes]

## Reproducibility Notes
[Key factors for successful replication]
```

#### Task 6.3: Create Reproduction Package

```bash
# Create final archive
python scripts/create_archive.py \
    --run-id <run_id> \
    --output gsa_replication_package.zip
```

Should include:
- All code
- All data
- All figures
- Replication report
- This INSTRUCTIONS.md

---

## Appendix A: Troubleshooting

### Common Issues

**Issue: API rate limiting**
- Solution: Add retry logic with exponential backoff
- Reduce sample budget temporarily

**Issue: High invalid response rate**
- Solution: Simplify prompt templates
- Add explicit instruction to "respond with only a number"

**Issue: KL divergence is NaN**
- Solution: Check for zero probabilities
- Add smoothing (eps=1e-10)

---

## Appendix B: File Structure Reference

```
gsa_replication/
├── agents/                 # Agent implementations
│   ├── base_agent.py
│   ├── planner_agent.py
│   ├── coder_agent.py
│   ├── runner_agent.py
│   └── analyst_agent.py
├── core/                   # Core utilities
│   ├── config.py
│   ├── llm_client.py
│   ├── games.py
│   └── prompts.py
├── tools/                  # Agent tools
│   ├── code_executor.py
│   ├── file_manager.py
│   └── data_loader.py
├── data/                   # Data files
│   └── human_data.csv
├── outputs/                # Experiment outputs
├── logs/                   # Logs
├── docs/                   # Documentation
│   ├── paper_template.md
│   └── replication_report_template.md
├── scripts/                # Utility scripts
├── experiments/            # Experiment runners
├── INSTRUCTIONS.md         # This file
├── main.py                 # Entry point
└── requirements.txt        # Dependencies
```

---

## Appendix C: Agent Role Descriptions

| Agent | Responsibility |
|-------|----------------|
| Planner | Paper parsing, experiment planning |
| Coder | Code generation, refactoring |
| Runner | Experiment execution, sampling |
| Analyst | Results analysis, figure generation |

---

**Last updated:** 2026-04-05
**Version:** 1.0

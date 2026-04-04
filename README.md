# GSA Agent Workflow

> **DOTE 6635 Problem Set 7 Submission**

An agentic workflow system for autonomously replicating the General Social Agents (GSA) paper using the 11-20 Money Request Game.

## Project Structure

```text
gsa_agent_workflow/
├── agents/                 # Agent definitions and workflows
│   ├── __init__.py
│   ├── base_agent.py       # Base agent class
│   ├── planner_agent.py    # Experiment planning
│   ├── coder_agent.py      # Code generation
│   ├── runner_agent.py     # Experiment execution
│   └── analyst_agent.py    # Results analysis
│
├── core/                   # Core utilities
│   ├── __init__.py
│   ├── config.py           # Configuration management
│   ├── llm_client.py       # LLM API client
│   ├── games.py            # Game definitions
│   └── prompts.py          # Prompt templates
│
├── tools/                  # Agent tools
│   ├── __init__.py
│   ├── code_executor.py    # Code execution tool
│   ├── file_manager.py     # File operations
│   └── data_loader.py      # Data loading utilities
│
├── data/                   # Data files
│   └── human_data.csv      # Arad & Rubinstein (2012) data
│
├── outputs/                # Experiment outputs (gitignored)
├── logs/                   # Agent logs (gitignored)
│
├── main.py                 # Main entry point
├── workflow.py             # Agent orchestration
├── INSTRUCTIONS.md         # Detailed workflow instructions
├── PS7_SOLUTIONS.md        # Problem set answers
├── requirements.txt        # Python dependencies
├── .env                    # API keys (fill in your own)
└── README.md               # This file
```

## Quick Start

### Step 1: Setup Environment

```bash
cd gsa_agent_workflow
pip install -r requirements.txt
```

### Step 2: Configure API Keys

Edit the `.env` file with your API credentials:

```bash
# DeepSeek (recommended)
DEEPSEEK_API_KEY=sk-your-actual-key-here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# Or SiliconFlow (Qwen3.5-27B)
SILICONFLOW_API_KEY=your-key-here
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
SILICONFLOW_MODEL=Qwen/Qwen3.5-27B
```

### Step 3: Run the Workflow

```bash
python main.py --provider deepseek --verbose
```

## Agent Workflow

The system uses a multi-agent architecture:

| Agent | Responsibility |
|-------|----------------|
| **Planner Agent** | Analyzes paper methodology, creates experiment plan |
| **Coder Agent** | Generates Python code for experiments |
| **Runner Agent** | Executes experiments, samples from LLMs |
| **Analyst Agent** | Analyzes results, generates figures |

## Workflow Phases

```
┌─────────────────────────────────────────────────────────────┐
│  Phase 1: Project Setup → STOP-AND-CHECK 1                  │
├─────────────────────────────────────────────────────────────┤
│  Phase 2: Paper Understanding → STOP-AND-CHECK 2            │
├─────────────────────────────────────────────────────────────┤
│  Phase 3: Data Preparation → STOP-AND-CHECK 3               │
├─────────────────────────────────────────────────────────────┤
│  Phase 4: Core Implementation → STOP-AND-CHECK 4            │
├─────────────────────────────────────────────────────────────┤
│  Phase 5: Full Experiment Execution → STOP-AND-CHECK 5      │
├─────────────────────────────────────────────────────────────┤
│  Phase 6: Figure Generation & Report                        │
└─────────────────────────────────────────────────────────────┘
```

## Replication Targets

| Figure | Description | Expected Result |
|--------|-------------|-----------------|
| **Figure 1** | Basic 11-20 game comparison | KL: 2.7 → 0.3 |
| **Figure 2** | Validation (cycle, costless) | Generalization |
| **Figure 3** | Atheoretical agents | Poor fit |
| **Figure 4** | Novel game predictions | Out-of-sample test |

## Documentation

- **[INSTRUCTIONS.md](INSTRUCTIONS.md)**: Detailed step-by-step workflow instructions
- **[PS7_SOLUTIONS.md](PS7_SOLUTIONS.md)**: Problem set 7 answers
- **[CLAUDE.md](CLAUDE.md)**: Developer guide for Claude Code

## References

1. Manning, B. S., & Horton, J. J. (2025). General Social Agents. *arXiv:2508.17407*.
2. Arad, A., & Rubinstein, A. (2012). The 11-20 money request game. *American Economic Review*, 102(7), 3561-3573.

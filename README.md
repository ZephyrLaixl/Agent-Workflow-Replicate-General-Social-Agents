# GSA Agent Workflow - Tiny Claude Code

An agentic workflow system for autonomously replicating the General Social Agents (GSA) paper using the 11-20 Money Request Game.

## Project Structure

```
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
├── requirements.txt        # Python dependencies
├── .env                    # API keys (create from .env.example)
└── README.md
```

## Quick Start

1. **Setup environment**
```bash
cd gsa_agent_workflow
pip install -r requirements.txt
cp .env.example .env  # Fill in your API keys
```

2. **Run the agent workflow**
```bash
python main.py
```

## Agent Workflow

The system uses a multi-agent architecture:

1. **Planner Agent**: Analyzes the paper and creates experiment plan
2. **Coder Agent**: Generates Python code for experiments
3. **Runner Agent**: Executes experiments and collects results
4. **Analyst Agent**: Analyzes results and generates figures

## Replication Targets

- **Figure 1**: Basic 11-20 game - Baseline vs Optimized AI
- **Figure 2**: Validation on cycle and costless variants
- **Figure 3**: Atheoretical agents (historical figures, MBTI)
- **Figure 4**: Novel game predictions (1-10, 1-7 variants)

## References

1. Manning, B. S., & Horton, J. J. (2025). General Social Agents. arXiv:2508.17407.
2. Arad, A., & Rubinstein, A. (2012). The 11-20 money request game. American Economic Review, 102(7), 3561-3573.

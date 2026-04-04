# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an **agentic workflow system** ("Tiny Claude Code") designed to autonomously replicate the General Social Agents (GSA) paper using the 11-20 Money Request Game. The system uses a multi-agent architecture where specialized agents handle different aspects of the replication.

## Quick Commands

```bash
# Run full workflow
python main.py --provider deepseek

# Run with specific provider
python main.py --provider siliconflow

# Skip stages for faster iteration
python main.py --skip-planning --skip-coding

# Verbose output
python main.py --verbose
```

## Architecture

### Multi-Agent System

```
┌─────────────────────────────────────────────────────────────┐
│                    GSAWorkflow (Orchestrator)                │
├─────────────────────────────────────────────────────────────┤
│  Planner → Coder → Runner → Analyst                         │
└─────────────────────────────────────────────────────────────┘
```

**Agents** (`agents/`):
- **PlannerAgent**: Analyzes paper methodology, creates structured experiment plan with phases
- **CoderAgent**: Generates Python code for experiments (runner, sampler, optimizer, visualizer)
- **RunnerAgent**: Executes experiments, samples from LLMs, computes distributions
- **AnalystAgent**: Analyzes results, generates figures, writes reports

**Core Modules** (`core/`):
- `config.py`: Configuration management, environment loading
- `llm_client.py`: OpenAI-compatible API client with retry logic
- `games.py`: Game specifications (11-20 basic, cycle, costless)
- `prompts.py`: Prompt templates (baseline, level-k, strategic)

**Tools** (`tools/`):
- `code_executor.py`: Safe Python code execution
- `file_manager.py`: File I/O operations
- `data_loader.py`: Human data loading (embedded Arad & Rubinstein 2012 data)

### Workflow Stages

1. **Planning**: Creates JSON experiment plan with 5 phases
   - Phase 1: Strategic prompts optimization
   - Phase 2: Cross-validation on held-out games
   - Phase 3: Atheoretical agents testing
   - Phase 4: Novel game predictions
   - Phase 5: Visualization

2. **Coding**: Generates modular Python code
   - Experiment runner
   - Distribution sampler
   - Optimization functions (SLSQP for selection method)
   - Visualization utilities

3. **Execution**: Runs experiments
   - Samples from LLM prompts
   - Parses responses into actions (11-20)
   - Computes empirical PMFs

4. **Analysis**: Generates results
   - KL divergence computations
   - Figure 1-4 generation
   - Markdown summary reports

## Output Structure

```
outputs/
├── <run_id>/
│   ├── dist/<provider>/<model>/<game_id>/<prompt_id>.json  # PMFs
│   ├── figures/                                             # PNG files
│   ├── logs/                                                # Agent logs
│   └── results.json                                         # Full results
├── workflow_results_<timestamp>.json                        # Workflow state
└── experiment_runner.py                                     # Generated code
```

## API Configuration

Set API keys in `.env` (created from `.env.example`):

```bash
# DeepSeek
DEEPSEEK_API_KEY=your-key-here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# SiliconFlow
SILICONFLOW_API_KEY=your-key-here
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
SILICONFLOW_MODEL=Qwen/Qwen3.5-27B
```

## Key Design Patterns

- **Frozen dataclasses**: Immutable configurations (`@dataclass(frozen=True)`)
- **Retry logic**: `tenacity` for API call retries with exponential backoff
- **Agent memory**: `AgentMemory` class for short-term and long-term storage
- **Tool abstraction**: Agents use tools (`CodeExecutor`, `FileManager`, `DataLoader`)

## Game Variants

| Game ID | Action Range | Description |
|---------|--------------|-------------|
| `11_20_basic` | 11-20 | Training game |
| `11_20_cycle` | 11-20 | Wrap-around bonus (20 beats 11) |
| `11_20_costless` | 11-20 | Fixed base payoff for 11-19 |

## Prompt Types

**Strategic** (theory-grounded):
- `baseline`: Simple instruction
- `level_k_{k}`: Level-k reasoning (k=0 to 5)
- `level_k_range_{min}_{max}`: Mixture of reasoning levels

**Atheoretical** (non-theory-grounded):
- Historical figures (20 prompts)
- MBTI personality types (16 prompts)
- "Always Pick N" (10 prompts)

## References

1. Manning, B. S., & Horton, J. J. (2025). General Social Agents. arXiv:2508.17407.
2. Arad, A., & Rubinstein, A. (2012). The 11-20 money request game. American Economic Review, 102(7), 3561-3573.

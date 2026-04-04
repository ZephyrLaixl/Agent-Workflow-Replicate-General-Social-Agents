"""Coder Agent - Generates Python code for experiments."""

from typing import Any, Dict, List
import json
from pathlib import Path

from .base_agent import BaseAgent


class CoderAgent(BaseAgent):
    """Agent that generates Python code for GSA experiments.

    Responsibilities:
    - Generate experiment runner code from plan
    - Create data loading utilities
    - Implement optimization functions
    - Write visualization code
    """

    name = "coder"
    description = "Generates experiment code"

    SYSTEM_PROMPT = """You are a Python coding agent for the GSA replication project.

You write clean, modular Python code following these patterns:
- Use dataclasses for configuration
- Type hints for all functions
- Docstrings with Args/Returns
- Error handling for API calls
- Progress logging

The codebase structure:
- core/: config, llm_client, games, prompts
- agents/: BaseAgent, PlannerAgent, RunnerAgent, AnalystAgent
- tools/: CodeExecutor, FileManager, DataLoader"""

    def _run_step(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate code based on request type.

        Args:
            input_data: Contains 'task' and optional 'context'

        Returns:
            Generated code and metadata
        """
        task = input_data.get("task", "generate_runner")
        context = input_data.get("context", {})

        if task == "generate_runner":
            code = self._generate_experiment_runner(context.get("plan", {}))
        elif task == "generate_sampler":
            code = self._generate_sampler(context)
        elif task == "generate_optimizer":
            code = self._generate_optimizer(context)
        elif task == "generate_visualizer":
            code = self._generate_visualizer(context)
        elif task == "generate_analyzer":
            code = self._generate_analyzer(context)
        else:
            code = self._generate_custom_code(task, context)

        return {
            "code": code,
            "task": task,
            "done": True,
        }

    def _generate_experiment_runner(self, plan: Dict[str, Any]) -> str:
        """Generate main experiment runner code."""
        code = '''#!/usr/bin/env python3
"""Experiment runner for GSA replication."""

from pathlib import Path
from datetime import datetime
import json
import numpy as np

from core.config import get_config, SamplingConfig
from core.llm_client import LLMClient
from core.games import get_game_by_id, get_11_20_games
from core.prompts import get_strategic_prompts, baseline_prompt
from agents.runner_agent import RunnerAgent


def run_experiment(plan: dict, provider: str = "deepseek"):
    """Run GSA replication experiment.

    Args:
        plan: Experiment plan from PlannerAgent
        provider: LLM provider name

    Returns:
        Dictionary with results
    """
    config = get_config()
    exp_config = config.get_experiment_config(provider, sample_budget=60)

    # Initialize LLM client
    llm = LLMClient(
        provider=exp_config.primary_provider.provider,
        api_key=exp_config.primary_provider.api_key,
        model=exp_config.primary_provider.model,
        base_url=exp_config.primary_provider.base_url,
    )

    # Create run directory
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = exp_config.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "run_id": run_id,
        "provider": provider,
        "phases": {},
    }

    # Execute each phase
    for phase in plan.get("phases", []):
        print(f"\\n=== {phase['name']} ===")

        phase_result = execute_phase(phase, llm, run_dir, exp_config)
        results["phases"][phase["name"]] = phase_result

        # Save intermediate results
        results_path = run_dir / "results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

    return results


def execute_phase(phase: dict, llm: LLMClient, run_dir: Path, config) -> dict:
    """Execute a single experiment phase.

    Args:
        phase: Phase configuration
        llm: LLM client
        run_dir: Output directory
        config: Experiment config

    Returns:
        Phase results
    """
    phase_type = phase.get("name", "")

    if "Strategic" in phase_type:
        return run_strategic_phase(phase, llm, run_dir, config)
    elif "Cross-Validation" in phase_type:
        return run_validation_phase(phase, llm, run_dir, config)
    elif "Atheoretical" in phase_type:
        return run_atheoretical_phase(phase, llm, run_dir, config)
    else:
        return {"status": "skipped", "reason": "Unknown phase type"}


def run_strategic_phase(phase: dict, llm: LLMClient, run_dir: Path, config) -> dict:
    """Run strategic prompts optimization phase."""
    from agents.runner_agent import RunnerAgent

    runner = RunnerAgent(llm, output_dir=run_dir)

    game_id = phase.get("game", "11_20_basic")
    game = get_game_by_id(game_id)
    prompts = get_strategic_prompts()

    result = runner.run_distribution_estimation(
        game=game,
        prompts=prompts,
        sample_budget=config.sampling.sample_budget,
    )

    return {
        "status": "completed",
        "game": game_id,
        "num_prompts": len(prompts),
        "distributions": result,
    }


def run_validation_phase(phase: dict, llm: LLMClient, run_dir: Path, config) -> dict:
    """Run cross-validation phase."""
    # Implementation continues...
    return {"status": "placeholder"}


def run_atheoretical_phase(phase: dict, llm: LLMClient, run_dir: Path, config) -> dict:
    """Run atheoretical agents phase."""
    # Implementation continues...
    return {"status": "placeholder"}


if __name__ == "__main__":
    # Load plan
    plan_path = Path("experiment_plan.json")
    if plan_path.exists():
        with open(plan_path) as f:
            plan = json.load(f)
    else:
        # Create default plan
        from agents.planner_agent import PlannerAgent
        from core.config import get_config

        config = get_config()
        llm = LLMClient(
            provider=config.deepseek.provider,
            api_key=config.deepseek.api_key,
            model=config.deepseek.model,
            base_url=config.deepseek.base_url,
        )

        planner = PlannerAgent(llm, output_dir=Path.cwd())
        result = planner.run({"task": "create_full_plan"})
        plan = result["plan"]

        # Save plan
        with open(plan_path, "w") as f:
            json.dump(plan, f, indent=2)

    # Run experiment
    results = run_experiment(plan)
    print("\\nExperiment completed!")
    print(f"Results saved to: {config.output_dir}")
'''
        return code

    def _generate_sampler(self, context: Dict[str, Any]) -> str:
        """Generate LLM sampling code."""
        code = '''"""LLM sampling utilities for distribution estimation."""

from typing import Dict, List, Any
from pathlib import Path
import json
from collections import Counter

from core.llm_client import LLMClient, ChatMessage
from core.games import GameSpec
from core.prompts import PromptSpec


def parse_action(text: str, min_action: int, max_action: int) -> int | None:
    """Parse action from LLM response text.

    Args:
        text: Response text
        min_action: Minimum valid action
        max_action: Maximum valid action

    Returns:
        Parsed action or None if invalid
    """
    import re

    # Find all numbers in text
    numbers = re.findall(r"\\b(\\d+)\\b", text)

    for num_str in numbers:
        num = int(num_str)
        if min_action <= num <= max_action:
            return num

    return None


def sample_from_prompt(
    llm: LLMClient,
    game: GameSpec,
    prompt: PromptSpec,
    sample_budget: int = 60,
    temperature: float = 1.0,
    max_tokens: int = 256,
    retries: int = 2,
) -> Dict[str, Any]:
    """Sample actions from a single prompt.

    Args:
        llm: LLM client
        game: Game specification
        prompt: Prompt specification
        sample_budget: Number of samples to collect
        temperature: Sampling temperature
        max_tokens: Max tokens per response
        retries: Retry count for invalid responses

    Returns:
        Dictionary with counts, pmf, and metadata
    """
    messages = prompt.render_messages(game)
    actions = []
    valid_count = 0
    invalid_count = 0

    for i in range(sample_budget):
        response = llm.generate_with_retry(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=retries,
        )

        if response is None:
            invalid_count += 1
            continue

        action = parse_action(response.content, game.min_action, game.max_action)

        if action is not None:
            actions.append(action)
            valid_count += 1
        else:
            invalid_count += 1

    # Compute PMF
    action_counts = Counter(actions)
    pmf = {
        str(action): count / valid_count if valid_count > 0 else 0
        for action, count in action_counts.items()
    }

    return {
        "prompt_id": prompt.prompt_id,
        "game_id": game.game_id,
        "counts": dict(action_counts),
        "pmf": pmf,
        "valid_samples": valid_count,
        "invalid_samples": invalid_count,
        "sample_budget": sample_budget,
    }


def estimate_distribution(
    llm: LLMClient,
    game: GameSpec,
    prompts: List[PromptSpec],
    sample_budget: int = 60,
    output_dir: Path | None = None,
    run_id: str = "",
) -> Dict[str, Dict[str, Any]]:
    """Estimate distribution for multiple prompts.

    Args:
        llm: LLM client
        game: Game specification
        prompts: List of prompts
        sample_budget: Samples per prompt
        output_dir: Output directory
        run_id: Run identifier

    Returns:
        Dictionary mapping prompt_id to results
    """
    results = {}

    for prompt in prompts:
        print(f"  Sampling from prompt: {prompt.prompt_id}")
        result = sample_from_prompt(
            llm=llm,
            game=game,
            prompt=prompt,
            sample_budget=sample_budget,
        )
        results[prompt.prompt_id] = result

        # Save if output directory specified
        if output_dir:
            dist_dir = output_dir / run_id / "dist" / game.game_id
            dist_dir.mkdir(parents=True, exist_ok=True)

            result_path = dist_dir / f"{prompt.prompt_id}.json"
            with open(result_path, "w") as f:
                json.dump(result, f, indent=2)

    return results
'''
        return code

    def _generate_optimizer(self, context: Dict[str, Any]) -> str:
        """Generate optimization code."""
        code = '''"""Optimization utilities for prompt selection and construction."""

import numpy as np
from scipy.optimize import minimize
from typing import Dict, List, Callable, Tuple


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    """Compute KL divergence KL(P||Q).

    Args:
        p: Reference distribution (human data)
        q: Predicted distribution (AI)
        eps: Smoothing constant

    Returns:
        KL divergence value
    """
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    return float(np.sum(p * np.log(p / q)))


def pmf_to_array(pmf: Dict[str, float], actions: List[int]) -> np.ndarray:
    """Convert PMF dictionary to numpy array.

    Args:
        pmf: Probability mass function {action: probability}
        actions: List of actions in order

    Returns:
        Numpy array of probabilities
    """
    return np.array([pmf.get(str(a), 0.0) for a in actions])


def optimize_mixture_weights(
    human_pmf: np.ndarray,
    prompt_pmfs: List[np.ndarray],
    distance_fn: Callable[[np.ndarray, np.ndarray], float] = kl_divergence,
) -> Tuple[np.ndarray, float]:
    """Optimize mixture weights to minimize distance to human data.

    Args:
        human_pmf: Human data PMF array
        prompt_pmfs: List of prompt PMF arrays
        distance_fn: Distance function to minimize

    Returns:
        Tuple of (optimal weights, objective value)
    """
    n_prompts = len(prompt_pmfs)

    def objective(weights: np.ndarray) -> float:
        """Compute distance for given weights."""
        mixture = np.zeros_like(human_pmf)
        for i, pmf in enumerate(prompt_pmfs):
            mixture += weights[i] * pmf
        return distance_fn(human_pmf, mixture)

    # Constraints: weights sum to 1
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    # Bounds: weights in [0, 1]
    bounds = [(0, 1) for _ in range(n_prompts)]

    # Initial guess: uniform weights
    x0 = np.ones(n_prompts) / n_prompts

    # Optimize
    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-9},
    )

    return result.x, result.fun


def selection_optimize(
    human_pmf: np.ndarray,
    prompt_ids: List[str],
    prompt_pmfs: List[np.ndarray],
    distance_fn: Callable[[np.ndarray, np.ndarray], float] = kl_divergence,
) -> Dict[str, Any]:
    """Run selection method optimization.

    Args:
        human_pmf: Human data PMF
        prompt_ids: List of prompt IDs
        prompt_pmfs: List of prompt PMF arrays
        distance_fn: Distance function

    Returns:
        Optimization results
    """
    weights, objective = optimize_mixture_weights(human_pmf, prompt_pmfs, distance_fn)

    # Create weight dictionary
    weight_dict = {
        pid: float(w) for pid, w in zip(prompt_ids, weights) if w > 1e-6
    }

    return {
        "method": "selection",
        "weights": weight_dict,
        "objective": float(objective),
        "full_weights": dict(zip(prompt_ids, weights.tolist())),
    }


def construction_grid_search(
    human_pmf: np.ndarray,
    prompt_ids: List[str],
    prompt_pmfs: List[np.ndarray],
    distance_fn: Callable[[np.ndarray, np.ndarray], float] = kl_divergence,
) -> Dict[str, Any]:
    """Run construction method (best single prompt).

    Args:
        human_pmf: Human data PMF
        prompt_ids: List of prompt IDs
        prompt_pmfs: List of prompt PMF arrays
        distance_fn: Distance function

    Returns:
        Optimization results
    """
    distances = [distance_fn(human_pmf, pmf) for pmf in prompt_pmfs]
    best_idx = int(np.argmin(distances))

    return {
        "method": "construction",
        "best_prompt_id": prompt_ids[best_idx],
        "objective": float(distances[best_idx]),
        "all_distances": dict(zip(prompt_ids, distances)),
    }
'''
        return code

    def _generate_visualizer(self, context: Dict[str, Any]) -> str:
        """Generate visualization code."""
        code = '''"""Visualization utilities for GSA results."""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
from pathlib import Path


# Publication style settings
plt.rcParams["font.size"] = 10
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["axes.titlesize"] = 12

COLOR_HUMAN = "black"
COLOR_BASELINE = "#E74C3C"
COLOR_OPTIMIZED = "#3498DB"


def plot_response_distribution(
    actions: List[int],
    human_pmf: np.ndarray,
    ai_pmf: np.ndarray,
    ai_label: str,
    save_path: Optional[str] = None,
):
    """Plot AI vs human response distributions.

    Args:
        actions: List of actions
        human_pmf: Human PMF array
        ai_pmf: AI PMF array
        ai_label: Label for AI method
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Human data as vertical lines
    for action, prob in zip(actions, human_pmf):
        if prob > 0.001:
            ax.axvline(x=action, ymin=0, ymax=prob, color=COLOR_HUMAN,
                      linewidth=2, alpha=0.8, label="Human" if action == actions[0] else "")

    # AI data as bars
    ax.bar(actions, ai_pmf, alpha=0.7, color=COLOR_OPTIMIZED,
           edgecolor="black", label=ai_label)

    ax.set_xlabel("Choice")
    ax.set_ylabel("Probability")
    ax.set_xticks(actions)
    ax.set_ylim(0, 0.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()


def plot_comparison_facet(
    actions: List[int],
    human_pmf: np.ndarray,
    baseline_pmf: np.ndarray,
    optimized_pmf: np.ndarray,
    game_title: str,
    save_path: Optional[str] = None,
):
    """Plot baseline vs optimized comparison.

    Args:
        actions: List of actions
        human_pmf: Human PMF
        baseline_pmf: Baseline AI PMF
        optimized_pmf: Optimized AI PMF
        game_title: Game title
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Compute KL divergences
    kl_baseline = kl_divergence(human_pmf, baseline_pmf)
    kl_optimized = kl_divergence(human_pmf, optimized_pmf)

    # Left: Baseline
    ax = axes[0]
    for action, prob in zip(actions, human_pmf):
        if prob > 0.001:
            ax.axvline(x=action, ymin=0, ymax=prob, color=COLOR_HUMAN, linewidth=2)
    ax.bar(actions, baseline_pmf, alpha=0.7, color=COLOR_BASELINE, edgecolor="black")
    ax.set_title(f"Baseline AI\\nKL = {kl_baseline:.2f}")
    ax.set_xlabel("Choice")
    ax.set_ylabel("Probability")
    ax.set_xticks(actions)
    ax.set_ylim(0, 0.5)
    ax.grid(axis="y", alpha=0.3)

    # Right: Optimized
    ax = axes[1]
    for action, prob in zip(actions, human_pmf):
        if prob > 0.001:
            ax.axvline(x=action, ymin=0, ymax=prob, color=COLOR_HUMAN, linewidth=2)
    ax.bar(actions, optimized_pmf, alpha=0.7, color=COLOR_OPTIMIZED, edgecolor="black")
    ax.set_title(f"Optimized AI\\nKL = {kl_optimized:.2f}")
    ax.set_xlabel("Choice")
    ax.set_ylabel("Probability")
    ax.set_xticks(actions)
    ax.set_ylim(0, 0.5)
    ax.grid(axis="y", alpha=0.3)

    plt.suptitle(game_title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()


def plot_selection_weights(
    weights: Dict[str, float],
    save_path: Optional[str] = None,
):
    """Plot optimized selection weights.

    Args:
        weights: Dictionary of {prompt_id: weight}
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    prompt_ids = list(weights.keys())
    values = list(weights.values())

    ax.barh(prompt_ids, values, color="#3498DB", edgecolor="black")
    ax.set_xlabel("Weight")
    ax.set_title("Optimized Prompt Weights (Selection Method)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()
'''
        return code

    def _generate_analyzer(self, context: Dict[str, Any]) -> str:
        """Generate results analysis code."""
        code = '''"""Results analysis utilities."""

import json
from pathlib import Path
from typing import Dict, Any


def load_results(run_dir: Path) -> Dict[str, Any]:
    """Load experiment results.

    Args:
        run_dir: Run directory

    Returns:
        Results dictionary
    """
    results_path = run_dir / "results.json"
    with open(results_path) as f:
        return json.load(f)


def generate_summary_report(results: Dict[str, Any], output_path: Path):
    """Generate markdown summary report.

    Args:
        results: Experiment results
        output_path: Output file path
    """
    report = ["# GSA Replication Results Summary\\n\\n"]

    report.append(f"**Run ID**: {results.get('run_id', 'N/A')}\\n")
    report.append(f"**Provider**: {results.get('provider', 'N/A')}\\n\\n")

    report.append("## Phase Results\\n\\n")

    for phase_name, phase_data in results.get("phases", {}).items():
        report.append(f"### {phase_name}\\n\\n")
        report.append(f"- Status: {phase_data.get('status', 'unknown')}\\n")

        if "game" in phase_data:
            report.append(f"- Game: {phase_data['game']}\\n")

        if "num_prompts" in phase_data:
            report.append(f"- Prompts tested: {phase_data['num_prompts']}\\n")

        report.append("\\n")

    with open(output_path, "w") as f:
        f.writelines(report)

    print(f"Summary report saved to: {output_path}")
'''
        return code

    def _generate_custom_code(self, task: str, context: Dict[str, Any]) -> str:
        """Generate custom code for unspecified tasks."""
        prompt = f"""Generate Python code for this task in the GSA replication project:

Task: {task}

Context: {json.dumps(context, indent=2)}

Write clean, working code with type hints and docstrings."""

        response = self.think(prompt)
        # Extract code block if present
        if "```python" in response.content:
            start = response.content.find("```python") + len("```python")
            end = response.content.find("```", start)
            return response.content[start:end].strip()
        return response.content

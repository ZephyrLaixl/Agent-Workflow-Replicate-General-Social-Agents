"""Planner Agent - Creates experiment plans from paper analysis."""

from typing import Any, Dict, List
import json
from pathlib import Path

from .base_agent import BaseAgent


class PlannerAgent(BaseAgent):
    """Agent that analyzes the GSA paper and creates experiment plans.

    Responsibilities:
    - Parse paper methodology
    - Define experiment phases (training, validation, novel games)
    - Specify prompts to test
    - Output structured experiment plan
    """

    name = "planner"
    description = "Plans GSA replication experiments"

    SYSTEM_PROMPT = """You are a research planning agent for replicating the General Social Agents (GSA) paper.

Your task is to create a structured experiment plan to replicate the paper's key findings:
1. Figure 1: Basic 11-20 game - Baseline vs Optimized AI
2. Figure 2: Validation on cycle and costless variants
3. Figure 3: Atheoretical agents (historical figures, MBTI)
4. Figure 4: Novel game predictions (1-10, 1-7 variants)

The paper uses:
- Training game: 11-20 basic
- Validation games: 11-20 cycle, 11-20 costless
- Novel games: 1-10 basic/cycle/costless, 1-7 variant

You should create a JSON plan specifying:
- Which prompts to use (level-k, strategic, atheoretical)
- Sample budgets per prompt
- Optimization method (selection vs construction)
- Output format for results"""

    def _run_step(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate or refine experiment plan.

        Args:
            input_data: May contain 'task' (planning task) or previous plan

        Returns:
            Experiment plan dictionary
        """
        task = input_data.get("task", "create_full_plan")

        if task == "create_full_plan":
            plan = self._create_full_plan()
        elif task == "update_plan":
            plan = self._update_plan(input_data.get("current_plan", {}))
        else:
            plan = self._create_custom_plan(task)

        return {
            "plan": plan,
            "done": True,
        }

    def _create_full_plan(self) -> Dict[str, Any]:
        """Create complete experiment plan."""
        plan = {
            "title": "GSA Replication Experiment Plan",
            "phases": [
                {
                    "name": "Phase 1: Strategic Prompts Optimization",
                    "description": "Optimize theory-grounded prompts on basic game",
                    "game": "11_20_basic",
                    "prompts": self._get_strategic_prompt_plan(),
                    "optimization": "selection",  # Optimize mixture weights
                    "sample_budget": 60,
                    "distance_metric": "kl_divergence",
                    "outputs": ["optimized_weights", "baseline_distance", "optimized_distance"],
                },
                {
                    "name": "Phase 2: Cross-Validation",
                    "description": "Validate optimized prompts on held-out games",
                    "games": ["11_20_cycle", "11_20_costless"],
                    "use_weights_from": "Phase 1",
                    "outputs": ["validation_distances", "generalization_analysis"],
                },
                {
                    "name": "Phase 3: Atheoretical Agents",
                    "description": "Test non-theory-grounded prompts",
                    "game": "11_20_basic",
                    "prompts": self._get_atheoretical_prompt_plan(),
                    "optimization": "selection",
                    "sample_budget": 60,
                    "outputs": ["atheoretical_distances", "comparison_with_strategic"],
                },
                {
                    "name": "Phase 4: Novel Game Prediction",
                    "description": "Predict human behavior in new games",
                    "games": ["1_10_basic", "1_10_cycle", "1_10_costless", "1_7_variant"],
                    "use_weights_from": "Phase 1",
                    "outputs": ["novel_game_predictions", "out_of_sample_accuracy"],
                },
                {
                    "name": "Phase 5: Visualization",
                    "description": "Generate publication-quality figures",
                    "figures": ["figure1", "figure2", "figure3", "figure4"],
                    "outputs": ["png_files", "analysis_report"],
                },
            ],
            "configuration": {
                "primary_provider": "deepseek",
                "temperature": 1.0,
                "max_tokens": 256,
                "parsing_retries": 2,
            },
        }

        # Log plan summary
        self.logger.info(f"Created experiment plan with {len(plan['phases'])} phases")

        return plan

    def _get_strategic_prompt_plan(self) -> List[Dict[str, str]]:
        """Define strategic prompts to test."""
        return [
            {"id": "baseline", "type": "simple_instruction"},
            {"id": "level_k_0", "type": "level_k", "k": 0},
            {"id": "level_k_1", "type": "level_k", "k": 1},
            {"id": "level_k_2", "type": "level_k", "k": 2},
            {"id": "level_k_3", "type": "level_k", "k": 3},
            {"id": "level_k_range_0_3", "type": "level_k_range", "min": 0, "max": 3},
            {"id": "level_k_range_0_5", "type": "level_k_range", "min": 0, "max": 5},
        ]

    def _get_atheoretical_prompt_plan(self) -> List[Dict[str, str]]:
        """Define atheoretical prompts to test."""
        return [
            {"category": "historical_figures", "count": 20},
            {"category": "myers_briggs", "count": 16},
            {"category": "always_pick_n", "values": list(range(11, 21))},
        ]

    def _update_plan(self, current_plan: Dict[str, Any]) -> Dict[str, Any]:
        """Update existing plan based on new information."""
        prompt = f"""Review and update this experiment plan:

{json.dumps(current_plan, indent=2)}

Suggest improvements based on:
1. Computational efficiency
2. Statistical power
3. Coverage of paper's methodology

Return updated plan as JSON."""

        response = self.think(prompt)
        # Try to parse JSON from response
        try:
            # Find JSON block
            start = response.find("{")
            end = response.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(response[start:end])
        except json.JSONDecodeError:
            pass

        # Fallback: return current plan
        return current_plan

    def _create_custom_plan(self, task: str) -> Dict[str, Any]:
        """Create custom plan for specific task."""
        prompt = f"""Create an experiment plan for this task:

{task}

The plan should specify games, prompts, sample budgets, and outputs.
Return as JSON."""

        response = self.think(prompt)
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(response[start:end])
        except json.JSONDecodeError:
            pass

        return {"error": "Failed to parse plan", "raw_response": response}

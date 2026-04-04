"""Runner Agent - Executes experiments and collects results."""

from typing import Any, Dict, List, Optional
from pathlib import Path
import json
from collections import Counter
import re

from .base_agent import BaseAgent
from ..core.games import GameSpec
from ..core.prompts import PromptSpec
from ..core.llm_client import LLMClient


class RunnerAgent(BaseAgent):
    """Agent that executes experiments and collects results.

    Responsibilities:
    - Sample from LLM prompts
    - Parse responses into actions
    - Compute empirical distributions
    - Save raw and aggregated results
    """

    name = "runner"
    description = "Executes GSA experiments"

    def __init__(
        self,
        llm_client: LLMClient,
        output_dir: Optional[Path] = None,
        **kwargs,
    ):
        """Initialize runner agent.

        Args:
            llm_client: LLM client
            output_dir: Output directory
        """
        super().__init__(llm_client, output_dir, **kwargs)
        self._disable_raw_logging = False

    def run_distribution_estimation(
        self,
        game: GameSpec,
        prompts: List[PromptSpec],
        sample_budget: int = 60,
        temperature: float = 1.0,
        max_tokens: int = 256,
        retries: int = 2,
    ) -> Dict[str, Dict[str, Any]]:
        """Estimate choice distributions for multiple prompts.

        Args:
            game: Game specification
            prompts: List of prompts to sample from
            sample_budget: Number of samples per prompt
            temperature: Sampling temperature
            max_tokens: Max tokens per response
            retries: Retry count for invalid responses

        Returns:
            Dictionary mapping prompt_id to results
        """
        results = {}

        for prompt in prompts:
            self.logger.info(f"Sampling from prompt: {prompt.prompt_id}")
            result = self._sample_from_prompt(
                game=game,
                prompt=prompt,
                sample_budget=sample_budget,
                temperature=temperature,
                max_tokens=max_tokens,
                retries=retries,
            )
            results[prompt.prompt_id] = result

        return results

    def _sample_from_prompt(
        self,
        game: GameSpec,
        prompt: PromptSpec,
        sample_budget: int = 60,
        temperature: float = 1.0,
        max_tokens: int = 256,
        retries: int = 2,
    ) -> Dict[str, Any]:
        """Sample actions from a single prompt.

        Args:
            game: Game specification
            prompt: Prompt specification
            sample_budget: Number of samples
            temperature: Sampling temperature
            max_tokens: Max tokens per response
            retries: Retry count

        Returns:
            Sample results with counts and PMF
        """
        messages = prompt.render_messages(game)
        actions = []
        valid_count = 0
        invalid_count = 0
        raw_samples = []

        for i in range(sample_budget):
            response = self.llm.generate_with_retry(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                max_retries=retries,
            )

            if response is None:
                invalid_count += 1
                raw_samples.append({
                    "sample_id": i,
                    "success": False,
                    "error": "API failure",
                })
                continue

            action = self._parse_action(
                response.content,
                game.min_action,
                game.max_action,
            )

            raw_samples.append({
                "sample_id": i,
                "success": action is not None,
                "response": response.content,
                "action": action,
            })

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
            "raw_samples": raw_samples if not self._disable_raw_logging else None,
        }

    def _parse_action(
        self,
        text: str,
        min_action: int,
        max_action: int,
    ) -> Optional[int]:
        """Parse action from LLM response text.

        Args:
            text: Response text
            min_action: Minimum valid action
            max_action: Maximum valid action

        Returns:
            Parsed action or None if invalid
        """
        # Find all numbers in text
        numbers = re.findall(r"\b(\d+)\b", text)

        for num_str in numbers:
            num = int(num_str)
            if min_action <= num <= max_action:
                return num

        return None

    def run_mixture_sampling(
        self,
        game: GameSpec,
        prompts: List[PromptSpec],
        weights: Dict[str, float],
        sample_budget: int = 60,
        temperature: float = 1.0,
        max_tokens: int = 256,
        mixture_id: str = "mixture",
    ) -> Dict[str, Any]:
        """Sample from a mixture of prompts.

        Args:
            game: Game specification
            prompts: List of prompts
            weights: Mixture weights {prompt_id: weight}
            sample_budget: Total number of samples
            temperature: Sampling temperature
            max_tokens: Max tokens per response
            mixture_id: Mixture identifier

        Returns:
            Mixture sampling results
        """
        import numpy as np

        # Normalize weights
        weight_array = np.array([weights.get(p.prompt_id, 0) for p in prompts])
        weight_array = weight_array / weight_array.sum()

        # Determine samples per prompt
        samples_per_prompt = np.random.multinomial(sample_budget, weight_array)

        # Collect all actions
        all_actions = []
        prompt_results = {}

        for prompt, n_samples in zip(prompts, samples_per_prompt):
            if n_samples == 0:
                continue

            result = self._sample_from_prompt(
                game=game,
                prompt=prompt,
                sample_budget=int(n_samples),
                temperature=temperature,
                max_tokens=max_tokens,
            )
            prompt_results[prompt.prompt_id] = result
            all_actions.extend([a] * result["valid_samples"])

        # Compute mixture PMF
        action_counts = Counter(all_actions)
        total = len(all_actions)
        pmf = {
            str(action): count / total if total > 0 else 0
            for action, count in action_counts.items()
        }

        return {
            "mixture_id": mixture_id,
            "game_id": game.game_id,
            "weights": weights,
            "counts": dict(action_counts),
            "pmf": pmf,
            "total_samples": total,
            "prompt_results": prompt_results,
        }

    def save_results(
        self,
        results: Dict[str, Any],
        run_id: str,
        provider: str,
        model: str,
    ) -> Path:
        """Save experiment results to disk.

        Args:
            results: Results dictionary
            run_id: Run identifier
            provider: Provider name
            model: Model identifier

        Returns:
            Path to results directory
        """
        results_dir = self.output_dir / run_id

        # Save distributions
        dist_dir = results_dir / "dist" / provider / model
        dist_dir.mkdir(parents=True, exist_ok=True)

        for prompt_id, result in results.items():
            if "pmf" in result:
                dist_path = dist_dir / f"{prompt_id}.json"
                with open(dist_path, "w") as f:
                    json.dump(result, f, indent=2)

        self.logger.info(f"Results saved to: {dist_dir}")
        return dist_dir

"""Analyst Agent - Analyzes results and generates figures."""

from typing import Any, Dict, List, Optional
from pathlib import Path
import json

from .base_agent import BaseAgent


class AnalystAgent(BaseAgent):
    """Agent that analyzes experiment results and generates visualizations.

    Responsibilities:
    - Load experiment results
    - Compute comparison metrics
    - Generate publication-quality figures
    - Write analysis reports
    """

    name = "analyst"
    description = "Analyzes GSA experiment results"

    def __init__(
        self,
        llm_client=None,
        output_dir: Optional[Path] = None,
        **kwargs,
    ):
        """Initialize analyst agent.

        Args:
            llm_client: LLM client (optional, may not need for analysis)
            output_dir: Output directory
        """
        super().__init__(llm_client or self._create_dummy_llm(), output_dir, **kwargs)

    def _create_dummy_llm(self):
        """Create a dummy LLM client for compatibility."""
        from ..core.llm_client import LLMClient

        class DummyClient:
            def chat(self, *args, **kwargs):
                from ..core.llm_client import ChatResponse
                return ChatResponse(content="", model="dummy")

        return DummyClient()

    def analyze_results(
        self,
        run_id: str,
        provider: str,
        model: str,
        human_data: Dict[str, List[float]],
    ) -> Dict[str, Any]:
        """Analyze experiment results.

        Args:
            run_id: Run identifier
            provider: Provider name
            model: Model identifier
            human_data: Human data PMFs by game

        Returns:
            Analysis results
        """
        # Load AI results
        ai_results = self._load_ai_results(run_id, provider, model)

        # Compute metrics
        metrics = self._compute_metrics(ai_results, human_data)

        # Generate figures
        figures = self._generate_figures(ai_results, human_data, run_id)

        return {
            "run_id": run_id,
            "provider": provider,
            "model": model,
            "metrics": metrics,
            "figures": figures,
        }

    def _load_ai_results(
        self,
        run_id: str,
        provider: str,
        model: str,
    ) -> Dict[str, Dict[str, Any]]:
        """Load AI results from disk.

        Args:
            run_id: Run identifier
            provider: Provider name
            model: Model identifier

        Returns:
            Results by game and prompt
        """
        results = {}
        dist_dir = self.output_dir / run_id / "dist" / provider / model

        if not dist_dir.exists():
            self.logger.warning(f"Results directory not found: {dist_dir}")
            return results

        for game_dir in dist_dir.iterdir():
            if not game_dir.is_dir():
                continue

            game_id = game_dir.name
            results[game_id] = {}

            for result_file in game_dir.glob("*.json"):
                prompt_id = result_file.stem
                with open(result_file) as f:
                    results[game_id][prompt_id] = json.load(f)

        return results

    def _compute_metrics(
        self,
        ai_results: Dict[str, Dict[str, Any]],
        human_data: Dict[str, List[float]],
    ) -> Dict[str, Dict[str, float]]:
        """Compute comparison metrics.

        Args:
            ai_results: AI results by game
            human_data: Human data PMFs

        Returns:
            KL divergences by game and prompt
        """
        import numpy as np

        metrics = {}

        for game_id, prompts in ai_results.items():
            if game_id not in human_data:
                continue

            human_pmf = np.array(human_data[game_id])
            metrics[game_id] = {}

            for prompt_id, result in prompts.items():
                ai_pmf_dict = result.get("pmf", {})
                ai_pmf = np.array([
                    ai_pmf_dict.get(str(a), 0.0)
                    for a in range(11, 21)
                ])

                kl = self._kl_divergence(human_pmf, ai_pmf)
                metrics[game_id][prompt_id] = float(kl)

        return metrics

    def _kl_divergence(
        self,
        p: "np.ndarray",
        q: "np.ndarray",
        eps: float = 1e-10,
    ) -> float:
        """Compute KL divergence."""
        import numpy as np

        p = np.clip(p, eps, 1)
        q = np.clip(q, eps, 1)
        return float(np.sum(p * np.log(p / q)))

    def _generate_figures(
        self,
        ai_results: Dict[str, Dict[str, Any]],
        human_data: Dict[str, List[float]],
        run_id: str,
    ) -> Dict[str, str]:
        """Generate visualization figures.

        Args:
            ai_results: AI results
            human_data: Human data
            run_id: Run identifier

        Returns:
            Dictionary of {figure_name: path}
        """
        figures = {}
        output_dir = self.output_dir / run_id / "figures"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate Figure 1: Basic game comparison
        if "11_20_basic" in ai_results and "11_20_basic" in human_data:
            fig_path = self._plot_basic_game_comparison(
                ai_results["11_20_basic"],
                human_data["11_20_basic"],
                output_dir / "figure1_basic_game.png",
            )
            figures["figure1"] = str(fig_path)

        # Generate Figure 2: Validation games
        if "11_20_cycle" in ai_results or "11_20_costless" in ai_results:
            fig_path = self._plot_validation_games(
                ai_results,
                human_data,
                output_dir / "figure2_validation.png",
            )
            figures["figure2"] = str(fig_path)

        return figures

    def _plot_basic_game_comparison(
        self,
        ai_results: Dict[str, Any],
        human_pmf: List[float],
        save_path: Path,
    ) -> Path:
        """Plot basic game comparison figure."""
        import numpy as np
        import matplotlib.pyplot as plt

        actions = list(range(11, 21))
        human_arr = np.array(human_pmf)

        # Get baseline and optimized
        baseline = ai_results.get("baseline", {}).get("pmf", {})
        baseline_arr = np.array([baseline.get(str(a), 0.0) for a in actions])

        # Find optimized (mixture or best single prompt)
        optimized_arr = None
        for key, result in ai_results.items():
            if "mixture" in key or "optimized" in key:
                optimized_arr = np.array([
                    result.get("pmf", {}).get(str(a), 0.0) for a in actions
                ])
                break

        if optimized_arr is None:
            # Use best single prompt
            best_kl = float("inf")
            best_arr = None
            for key, result in ai_results.items():
                if key == "baseline":
                    continue
                ai_arr = np.array([
                    result.get("pmf", {}).get(str(a), 0.0) for a in actions
                ])
                kl = self._kl_divergence(human_arr, ai_arr)
                if kl < best_kl:
                    best_kl = kl
                    best_arr = ai_arr
            optimized_arr = best_arr

        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Left: Baseline
        ax = axes[0]
        self._plot_distribution_comparison(
            ax, actions, human_arr, baseline_arr,
            "Baseline AI", "#E74C3C",
        )

        # Right: Optimized
        ax = axes[1]
        self._plot_distribution_comparison(
            ax, actions, human_arr, optimized_arr,
            "Optimized AI", "#3498DB",
        )

        plt.suptitle("Figure 1: Basic 11-20 Game Response Distributions",
                    fontsize=13, fontweight="bold")
        plt.tight_layout()

        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        self.logger.info(f"Saved: {save_path}")
        return save_path

    def _plot_distribution_comparison(
        self,
        ax,
        actions: List[int],
        human_pmf: np.ndarray,
        ai_pmf: np.ndarray,
        title: str,
        color: str,
    ):
        """Plot single distribution comparison."""
        # Human as vertical lines
        for action, prob in zip(actions, human_pmf):
            if prob > 0.001:
                ax.axvline(x=action, ymin=0, ymax=prob, color="black",
                          linewidth=2, alpha=0.8)

        # AI as bars
        ax.bar(actions, ai_pmf, alpha=0.7, color=color,
               edgecolor="black", label=title)

        # KL annotation
        kl = self._kl_divergence(human_pmf, ai_pmf)
        ax.text(0.05, 0.95, f"KL = {kl:.2f}", transform=ax.transAxes,
               fontsize=11, fontweight="bold", verticalalignment="top")

        ax.set_xlabel("Choice")
        ax.set_ylabel("Probability")
        ax.set_xticks(actions)
        ax.set_ylim(0, 0.5)
        ax.grid(axis="y", alpha=0.3)

    def _plot_validation_games(
        self,
        ai_results: Dict[str, Dict[str, Any]],
        human_data: Dict[str, List[float]],
        save_path: Path,
    ) -> Path:
        """Plot validation games comparison."""
        import numpy as np
        import matplotlib.pyplot as plt

        games = ["11_20_cycle", "11_20_costless"]
        game_titles = {"11_20_cycle": "Cycle 11-20", "11_20_costless": "Costless 11-20"}

        fig, axes = plt.subplots(len(games), 2, figsize=(12, 10))
        if len(games) == 1:
            axes = [axes]

        for row, game_id in enumerate(games):
            if game_id not in ai_results or game_id not in human_data:
                continue

            ai_pmf_dict = ai_results[game_id].get("baseline", {}).get("pmf", {})
            ai_arr = np.array([ai_pmf_dict.get(str(a), 0.0) for a in range(11, 21)])
            human_arr = np.array(human_data[game_id])

            # Left: Baseline
            ax = axes[row][0] if hasattr(axes[row], '__len__') else axes[row]
            self._plot_distribution_comparison(
                ax, list(range(11, 21)), human_arr, ai_arr,
                "Baseline", "#E74C3C",
            )
            ax.set_title(f"{game_titles[game_id]} - Baseline")

        plt.suptitle("Figure 2: Validation Games", fontsize=13, fontweight="bold")
        plt.tight_layout()

        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        self.logger.info(f"Saved: {save_path}")
        return save_path

    def generate_report(
        self,
        analysis_results: Dict[str, Any],
        output_path: Path,
    ) -> Path:
        """Generate markdown analysis report.

        Args:
            analysis_results: Analysis results
            output_path: Output file path

        Returns:
            Path to generated report
        """
        lines = [
            "# GSA Replication Analysis Report\n",
            f"**Run ID**: {analysis_results.get('run_id', 'N/A')}\n",
            f"**Provider**: {analysis_results.get('provider', 'N/A')}\n",
            f"**Model**: {analysis_results.get('model', 'N/A')}\n",
            "\n## Metrics\n",
        ]

        metrics = analysis_results.get("metrics", {})
        for game_id, prompt_metrics in metrics.items():
            lines.append(f"\n### {game_id}\n")
            lines.append("| Prompt | KL Divergence |")
            lines.append("|--------|---------------|")
            for prompt_id, kl in sorted(prompt_metrics.items(), key=lambda x: x[1]):
                lines.append(f"| {prompt_id} | {kl:.4f} |")

        lines.append("\n## Figures\n")
        for fig_name, fig_path in analysis_results.get("figures", {}).items():
            lines.append(f"- **{fig_name}**: `{fig_path}`")

        with open(output_path, "w") as f:
            f.write("\n".join(lines))

        self.logger.info(f"Report saved to: {output_path}")
        return output_path

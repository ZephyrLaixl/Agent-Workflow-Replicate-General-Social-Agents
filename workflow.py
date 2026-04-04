"""Agent workflow orchestration for GSA replication."""

from typing import Any, Dict, List, Optional
from pathlib import Path
import json
import logging

from .core.config import get_config, Config
from .core.llm_client import LLMClient
from .agents.planner_agent import PlannerAgent
from .agents.coder_agent import CoderAgent
from .agents.runner_agent import RunnerAgent
from .agents.analyst_agent import AnalystAgent
from .tools.file_manager import FileManager


class GSAWorkflow:
    """Orchestrates the multi-agent GSA replication workflow.

    Workflow stages:
    1. Planner: Create experiment plan
    2. Coder: Generate experiment code
    3. Runner: Execute experiments
    4. Analyst: Analyze results and generate figures
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        output_dir: Optional[Path] = None,
        log_level: int = logging.INFO,
    ):
        """Initialize workflow.

        Args:
            config: Configuration instance
            output_dir: Output directory
            log_level: Logging level
        """
        self.config = config or get_config()
        self.output_dir = output_dir or self.config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
        self.logger = logging.getLogger("workflow")

        # Initialize LLM client
        self.llm = LLMClient(
            provider=self.config.deepseek.provider,
            api_key=self.config.deepseek.api_key,
            model=self.config.deepseek.model,
            base_url=self.config.deepseek.base_url,
        )

        # Initialize agents
        self.planner = PlannerAgent(
            self.llm,
            output_dir=self.output_dir,
            log_level=log_level,
        )
        self.coder = CoderAgent(
            self.llm,
            output_dir=self.output_dir,
            log_level=log_level,
        )
        self.runner = RunnerAgent(
            self.llm,
            output_dir=self.output_dir,
            log_level=log_level,
        )
        self.analyst = AnalystAgent(
            output_dir=self.output_dir,
            log_level=log_level,
        )

        # File manager
        self.file_manager = FileManager(self.output_dir)

        # Workflow state
        self.state: Dict[str, Any] = {}

    def run(
        self,
        create_plan: bool = True,
        generate_code: bool = True,
        execute_experiment: bool = True,
        analyze_results: bool = True,
        max_steps: int = 10,
    ) -> Dict[str, Any]:
        """Run the full workflow.

        Args:
            create_plan: Run planner agent
            generate_code: Run coder agent
            execute_experiment: Run runner agent
            analyze_results: Run analyst agent
            max_steps: Max steps per agent

        Returns:
            Workflow results
        """
        self.logger.info("=" * 60)
        self.logger.info("Starting GSA Replication Workflow")
        self.logger.info("=" * 60)

        results = {
            "status": "running",
            "stages": {},
        }

        try:
            # Stage 1: Planning
            if create_plan:
                self.logger.info("\n[Stage 1] Planning experiments...")
                plan_result = self._run_planning(max_steps)
                results["stages"]["planning"] = plan_result
                self.state["plan"] = plan_result.get("plan", {})

            # Stage 2: Code generation
            if generate_code:
                self.logger.info("\n[Stage 2] Generating code...")
                code_result = self._run_coding(self.state.get("plan", {}), max_steps)
                results["stages"]["coding"] = code_result
                self.state["code"] = code_result.get("code", {})

            # Stage 3: Experiment execution
            if execute_experiment:
                self.logger.info("\n[Stage 3] Executing experiments...")
                exec_result = self._run_execution(self.state.get("plan", {}), max_steps)
                results["stages"]["execution"] = exec_result
                self.state["experiment_results"] = exec_result.get("results", {})

            # Stage 4: Analysis
            if analyze_results:
                self.logger.info("\n[Stage 4] Analyzing results...")
                analysis_result = self._run_analysis(self.state.get("experiment_results", {}))
                results["stages"]["analysis"] = analysis_result
                self.state["analysis"] = analysis_result

            results["status"] = "completed"
            self.logger.info("\n" + "=" * 60)
            self.logger.info("Workflow completed successfully!")
            self.logger.info("=" * 60)

        except Exception as e:
            self.logger.error(f"Workflow failed: {e}")
            results["status"] = "failed"
            results["error"] = str(e)
            raise

        # Save workflow results
        self._save_results(results)

        return results

    def _run_planning(self, max_steps: int) -> Dict[str, Any]:
        """Run planning stage."""
        result = self.planner.run(
            input_data={"task": "create_full_plan"},
            max_steps=max_steps,
        )
        self.planner.save_memory()
        return result

    def _run_coding(self, plan: Dict[str, Any], max_steps: int) -> Dict[str, Any]:
        """Run coding stage."""
        result = self.coder.run(
            input_data={"task": "generate_runner", "context": {"plan": plan}},
            max_steps=max_steps,
        )
        self.coder.save_memory()

        # Save generated code
        if "code" in result:
            self.file_manager.write_file(
                self.output_dir / "experiment_runner.py",
                result["code"],
            )

        return result

    def _run_execution(self, plan: Dict[str, Any], max_steps: int) -> Dict[str, Any]:
        """Run execution stage."""
        # For now, execute the generated code
        from .tools.code_executor import CodeExecutor

        executor = CodeExecutor(self.output_dir)

        # Execute the experiment runner
        runner_path = self.output_dir / "experiment_runner.py"
        if runner_path.exists():
            result = executor.execute_script(runner_path, timeout=600)
            return {
                "execution_result": result,
                "results": {},  # Will be populated from output files
            }

        return {"results": {}}

    def _run_analysis(self, experiment_results: Dict[str, Any]) -> Dict[str, Any]:
        """Run analysis stage."""
        # Load human data
        from .tools.data_loader import DataLoader

        loader = DataLoader(self.output_dir / "data")
        human_data = loader.load_human_data()

        # Run analysis
        # For now, just generate figures from existing results
        analysis = self.analyst.analyze_results(
            run_id="latest",  # Will auto-detect
            provider="deepseek",
            model="deepseek-chat",
            human_data=human_data,
        )

        return analysis

    def _save_results(self, results: Dict[str, Any]) -> None:
        """Save workflow results."""
        from datetime import datetime

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = self.output_dir / f"workflow_results_{run_id}.json"

        # Convert any non-serializable objects
        def make_serializable(obj):
            if isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_serializable(v) for v in obj]
            elif hasattr(obj, "__dict__"):
                return obj.__dict__
            else:
                return obj

        serializable_results = make_serializable(results)

        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(serializable_results, f, indent=2, default=str)

        self.logger.info(f"Workflow results saved to: {results_path}")


def run_workflow(
    provider: str = "deepseek",
    skip_planning: bool = False,
    skip_coding: bool = False,
    skip_execution: bool = False,
    skip_analysis: bool = False,
) -> Dict[str, Any]:
    """Run GSA replication workflow.

    Args:
        provider: LLM provider to use
        skip_planning: Skip planning stage
        skip_coding: Skip coding stage
        skip_execution: Skip execution stage
        skip_analysis: Skip analysis stage

    Returns:
        Workflow results
    """
    workflow = GSAWorkflow()
    return workflow.run(
        create_plan=not skip_planning,
        generate_code=not skip_coding,
        execute_experiment=not skip_execution,
        analyze_results=not skip_analysis,
    )

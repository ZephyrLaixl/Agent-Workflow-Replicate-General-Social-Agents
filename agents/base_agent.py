"""Base agent class for GSA Agent Workflow."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from pathlib import Path
import json
import logging

from ..core.llm_client import LLMClient, ChatMessage


class AgentState(Enum):
    """Agent state enumeration."""
    IDLE = "idle"
    RUNNING = "running"
    WAITING = "waiting"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AgentMemory:
    """Agent memory for storing context across steps."""
    short_term: List[Dict[str, Any]] = field(default_factory=list)
    long_term: Dict[str, Any] = field(default_factory=dict)
    trajectory: List[str] = field(default_factory=list)

    def add_observation(self, observation: str) -> None:
        """Add observation to short-term memory."""
        self.short_term.append({"type": "observation", "content": observation})
        self.trajectory.append(f"OBS: {observation[:100]}...")

    def add_action(self, action: str) -> None:
        """Add action to trajectory."""
        self.trajectory.append(f"ACT: {action[:100]}...")

    def set_long_term(self, key: str, value: Any) -> None:
        """Set long-term memory value."""
        self.long_term[key] = value

    def get_long_term(self, key: str) -> Optional[Any]:
        """Get long-term memory value."""
        return self.long_term.get(key)

    def clear_short_term(self) -> None:
        """Clear short-term memory."""
        self.short_term.clear()

    def to_dict(self) -> Dict[str, Any]:
        """Convert memory to dictionary."""
        return {
            "short_term": self.short_term,
            "long_term": self.long_term,
            "trajectory_length": len(self.trajectory),
        }


class BaseAgent(ABC):
    """Abstract base class for all agents.

    Subclasses must implement:
    - name: Agent name
    - _run_step: Core reasoning/execution logic
    """

    name: str = "base_agent"
    description: str = "Base agent for GSA workflow"

    def __init__(
        self,
        llm_client: LLMClient,
        output_dir: Optional[Path] = None,
        log_level: int = logging.INFO,
    ):
        """Initialize base agent.

        Args:
            llm_client: LLM client for reasoning
            output_dir: Directory for outputs (optional)
            log_level: Logging level
        """
        self.llm = llm_client
        self.output_dir = output_dir or Path.cwd()
        self.memory = AgentMemory()
        self.state = AgentState.IDLE

        # Setup logging
        self.logger = logging.getLogger(f"agent.{self.name}")
        self.logger.setLevel(log_level)

        # Create agent-specific log directory
        self.log_dir = self.output_dir / "logs" / self.name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Setup file handler
        file_handler = logging.FileHandler(self.log_dir / f"{self.name}.log")
        file_handler.setLevel(log_level)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

    @abstractmethod
    def _run_step(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute one step of agent logic.

        Args:
            input_data: Input data for this step

        Returns:
            Output data from this step
        """
        pass

    def run(
        self,
        input_data: Optional[Dict[str, Any]] = None,
        max_steps: int = 10,
    ) -> Dict[str, Any]:
        """Run the agent workflow.

        Args:
            input_data: Initial input data
            max_steps: Maximum number of reasoning steps

        Returns:
            Final output data
        """
        self.state = AgentState.RUNNING
        self.logger.info(f"Starting {self.name} agent")

        input_data = input_data or {}
        output = input_data

        for step in range(max_steps):
            self.logger.info(f"Step {step + 1}/{max_steps}")
            self.memory.add_action(f"Starting step {step + 1}")

            try:
                output = self._run_step(output)
                self.memory.add_observation(f"Step {step + 1} completed")

                # Check if agent signals completion
                if output.get("done", False):
                    self.logger.info("Agent signaled completion")
                    break

            except Exception as e:
                self.logger.error(f"Step {step + 1} failed: {e}")
                self.memory.add_observation(f"Error: {str(e)}")
                self.state = AgentState.FAILED
                raise

        self.state = AgentState.COMPLETED
        self.logger.info(f"Agent completed after {max_steps} steps")

        return output

    def save_memory(self, filename: str = "memory.json") -> None:
        """Save agent memory to file.

        Args:
            filename: Output filename
        """
        path = self.log_dir / filename
        with open(path, "w") as f:
            json.dump(self.memory.to_dict(), f, indent=2)
        self.logger.info(f"Memory saved to {path}")

    def load_memory(self, filename: str = "memory.json") -> None:
        """Load agent memory from file.

        Args:
            filename: Memory filename
        """
        path = self.log_dir / filename
        if path.exists():
            with open(path, "r") as f:
                data = json.load(f)
            self.memory.short_term = data.get("short_term", [])
            self.memory.long_term = data.get("long_term", {})
            self.logger.info(f"Memory loaded from {path}")

    def think(self, prompt: str) -> str:
        """Generate a response using the LLM.

        Args:
            prompt: User prompt

        Returns:
            Generated response
        """
        messages = [ChatMessage(role="user", content=prompt)]
        response = self.llm.chat(messages)
        return response.content

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, state={self.state.value})"

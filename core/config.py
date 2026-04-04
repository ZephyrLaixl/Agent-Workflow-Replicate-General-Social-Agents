"""Configuration management for GSA Agent Workflow."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass(frozen=True)
class ProviderConfig:
    """LLM provider configuration."""
    provider: str
    model: str
    api_key: str
    base_url: Optional[str] = None


@dataclass(frozen=True)
class SamplingConfig:
    """LLM sampling configuration."""
    temperature: float = 1.0
    max_tokens: int = 256
    sample_budget: int = 60
    retries: int = 2


@dataclass(frozen=True)
class ExperimentConfig:
    """Experiment configuration."""
    output_dir: Path
    data_csv_path: Path
    sampling: SamplingConfig
    primary_provider: ProviderConfig
    secondary_provider: Optional[ProviderConfig] = None


class Config:
    """Global configuration manager."""

    def __init__(self, env_file: Optional[str] = None):
        """Initialize configuration.

        Args:
            env_file: Path to .env file. If None, uses default locations.
        """
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv()

        self._init_providers()
        self._init_paths()

    def _init_providers(self) -> None:
        """Initialize provider configurations from environment."""
        # DeepSeek
        self.deepseek = ProviderConfig(
            provider="deepseek",
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )

        # SiliconFlow / Qwen
        self.siliconflow = ProviderConfig(
            provider="siliconflow",
            model=os.getenv("SILICONFLOW_MODEL", "Qwen/Qwen3.5-27B"),
            api_key=os.getenv("SILICONFLOW_API_KEY", ""),
            base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
        )

        # OpenAI
        self.openai = ProviderConfig(
            provider="openai",
            model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=None,
        )

    def _init_paths(self) -> None:
        """Initialize path configurations."""
        self.base_dir = Path(__file__).parent.parent
        self.output_dir = self.base_dir / "outputs"
        self.logs_dir = self.base_dir / "logs"
        self.data_dir = self.base_dir / "data"

        # Create directories if they don't exist
        self.output_dir.mkdir(exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)
        self.data_dir.mkdir(exist_ok=True)

    def get_experiment_config(
        self,
        provider: str = "deepseek",
        sample_budget: int = 60,
    ) -> ExperimentConfig:
        """Get experiment configuration for a provider.

        Args:
            provider: Provider name ("deepseek", "siliconflow", "openai")
            sample_budget: Number of samples per prompt

        Returns:
            ExperimentConfig instance
        """
        sampling = SamplingConfig(
            temperature=1.0,
            max_tokens=256,
            sample_budget=sample_budget,
            retries=2,
        )

        provider_cfg = getattr(self, provider)

        return ExperimentConfig(
            output_dir=self.output_dir,
            data_csv_path=self.data_dir / "human_data.csv",
            sampling=sampling,
            primary_provider=provider_cfg,
        )

    def __repr__(self) -> str:
        return f"Config(base_dir={self.base_dir})"


# Global configuration instance
_config: Optional[Config] = None


def get_config(env_file: Optional[str] = None) -> Config:
    """Get global configuration instance.

    Args:
        env_file: Optional path to .env file

    Returns:
        Config instance
    """
    global _config
    if _config is None:
        _config = Config(env_file)
    return _config


def load_config(env_file: Optional[str] = None) -> Config:
    """Load a new configuration.

    Args:
        env_file: Optional path to .env file

    Returns:
        New Config instance
    """
    global _config
    _config = Config(env_file)
    return _config

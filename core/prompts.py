"""Prompt templates for AI agents."""

from dataclasses import dataclass
from typing import List, Dict, Any

from .games import GameSpec


@dataclass(frozen=True)
class PromptSpec:
    """Prompt specification.

    Attributes:
        prompt_id: Unique identifier
        system: System prompt (persona/instruction)
        user_template: User message template with {description} placeholder
    """
    prompt_id: str
    system: str
    user_template: str

    def render_messages(self, game: GameSpec) -> List[Dict[str, str]]:
        """Render messages for API call.

        Args:
            game: Game specification

        Returns:
            List of message dicts for chat API
        """
        user_content = self.user_template.format(
            description=game.description,
            min_action=game.min_action,
            max_action=game.max_action,
        )
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": user_content},
        ]


def baseline_prompt() -> PromptSpec:
    """Simple participant instruction."""
    return PromptSpec(
        prompt_id="baseline",
        system="You are a participant in a decision-making experiment.",
        user_template="""{description}

Please choose a number. Your goal is to maximize your payoff.
Respond with only the number you choose.""",
    )


def level_k_prompt(k: int) -> PromptSpec:
    """Level-k reasoning prompt.

    Args:
        k: Level of reasoning (0=naive, 1=best response to L0, etc.)
    """
    if k == 0:
        system = "You are a level-0 thinker. You choose randomly or pick the most obvious number without strategic thinking."
    elif k == 1:
        system = "You are a level-1 thinker. You assume others are level-0 (non-strategic) and choose the best response to their expected behavior."
    elif k == 2:
        system = "You are a level-2 thinker. You assume others are level-1 and choose the best response to their expected behavior."
    elif k == 3:
        system = "You are a level-3 thinker. You assume others are level-2 and choose the best response to their expected behavior."
    else:
        system = f"You are a level-{k} thinker. You reason {k} steps ahead about others' behavior."

    return PromptSpec(
        prompt_id=f"level_k_{k}",
        system=system,
        user_template="""{description}

Based on your reasoning level, choose the number you would play in this game.
Respond with only the number you choose.""",
    )


def level_k_range_prompt(min_k: int, max_k: int) -> PromptSpec:
    """Level-k range prompt (mixture of reasoning levels).

    Args:
        min_k: Minimum reasoning level
        max_k: Maximum reasoning level
    """
    return PromptSpec(
        prompt_id=f"level_k_range_{min_k}_{max_k}",
        system=f"""You reason with a mixture of level-k strategies from L{min_k} to L{max_k}.

- Level-0: Chooses naively (often 20, the highest safe option)
- Level-1: Best response to L0 (chooses 19 to beat 20)
- Level-2: Best response to L1 (chooses 17-18)
- Level-3: Best response to L2 (chooses 16-17)

You have a distribution over these reasoning levels.""",
        user_template="""{description}

Choose a number based on your mixture of reasoning levels.
Respond with only the number you choose.""",
    )


def strategic_prompts() -> List[PromptSpec]:
    """Return all theory-grounded strategic prompts.

    Returns prompts corresponding to Table 2 in the GSA paper.
    """
    prompts = [
        baseline_prompt(),
        # Level-k single
        level_k_prompt(0),
        level_k_prompt(1),
        level_k_prompt(2),
        level_k_prompt(3),
        level_k_prompt(4),
        level_k_prompt(5),
        # Level-k ranges
        level_k_range_prompt(0, 3),
        level_k_range_prompt(0, 5),
        level_k_range_prompt(1, 3),
    ]
    return prompts


def get_strategic_prompts() -> List[PromptSpec]:
    """Alias for strategic_prompts()."""
    return strategic_prompts()

"""Game specifications for the 11-20 Money Request Game and variants."""

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class GameSpec:
    """Game specification.

    Attributes:
        game_id: Unique identifier for the game
        min_action: Minimum valid action
        max_action: Maximum valid action
        description: Natural language description of game rules
        variant: Variant type ("basic", "cycle", "costless")
    """
    game_id: str
    min_action: int
    max_action: int
    description: str
    variant: str = "basic"

    @property
    def actions(self) -> List[int]:
        """Return list of valid actions."""
        return list(range(self.min_action, self.max_action + 1))


def game_11_20_basic() -> GameSpec:
    """Original 11-20 game (training game)."""
    return GameSpec(
        game_id="11_20_basic",
        min_action=11,
        max_action=20,
        description="""In this game, two players simultaneously choose a number between 11 and 20.
Each player receives the amount they chose. Additionally, if a player chooses exactly one less than
their opponent (e.g., 17 vs 18), they receive a bonus of 20 tokens.

For example:
- If you choose 18 and opponent chooses 19: you get 18 + 20 = 38 tokens
- If you choose 20 and opponent chooses 19: you get 20 tokens (no bonus)
- If both choose 20: each gets 20 tokens""",
        variant="basic",
    )


def game_11_20_cycle() -> GameSpec:
    """Cycle variant with wrap-around bonus."""
    return GameSpec(
        game_id="11_20_cycle",
        min_action=11,
        max_action=20,
        description="""Same as the basic 11-20 game, but with an additional rule:
If you choose 20 and your opponent chooses 11, you ALSO receive the 20 token bonus
(because 20 is considered "one less than 11" in a wrap-around sense).

This creates a cycle: 20 beats 11, 11 beats 12, 12 beats 13, ..., 19 beats 20.""",
        variant="cycle",
    )


def game_11_20_costless() -> GameSpec:
    """Costless iterations variant with fixed base payoff."""
    return GameSpec(
        game_id="11_20_costless",
        min_action=11,
        max_action=20,
        description="""Same as the basic 11-20 game, but with a modified payoff:
- Choosing 11-19 gives a FIXED base payoff of 17 tokens (regardless of which number)
- Choosing 20 still gives 20 tokens base payoff
- The 20 token bonus rule remains the same

This removes the cost of "iterating down" from 20.""",
        variant="costless",
    )


def get_11_20_games() -> List[GameSpec]:
    """Return all 11-20 game variants."""
    return [
        game_11_20_basic(),
        game_11_20_cycle(),
        game_11_20_costless(),
    ]


def get_game_by_id(game_id: str) -> GameSpec:
    """Get game by its ID.

    Args:
        game_id: Game identifier (e.g., "11_20_basic")

    Returns:
        GameSpec for the requested game

    Raises:
        ValueError: If game_id not found
    """
    games = get_11_20_games()
    for game in games:
        if game.game_id == game_id:
            return game
    raise ValueError(f"Game not found: {game_id}")

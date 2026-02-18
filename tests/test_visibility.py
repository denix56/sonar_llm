"""Test coverage for visibility behavior.
"""

from __future__ import annotations

import pytest

from sonar_llm.game.engine import GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.game.visibility import build_role_observation
from sonar_llm.types import Role


@pytest.fixture()
def engine() -> GameEngine:
    """Validate that engine.
    
    Returns:
        Computed value produced by the routine.
    """
    return GameEngine(game_map=GameMap.from_config(6, 6, []), seed=2)


def test_captain_has_full_position_and_trail(engine: GameEngine) -> None:
    """Validate that captain has full position and trail.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    obs = build_role_observation(engine.state, team_id, Role.CAPTAIN, [])
    assert "position" in obs.visible_state["team"]
    assert "trail" in obs.visible_state["team"]
    assert "mines" in obs.visible_state["team"]


def test_engineer_does_not_have_position(engine: GameEngine) -> None:
    """Validate that engineer does not have position.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    obs = build_role_observation(engine.state, team_id, Role.ENGINEER, [])
    assert "position" not in obs.visible_state["team"]
    assert "systems" in obs.visible_state["team"]


def test_radio_operator_has_enemy_hypothesis_map(engine: GameEngine) -> None:
    """Validate that radio operator has enemy hypothesis map.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    obs = build_role_observation(engine.state, team_id, Role.RADIO_OPERATOR, [])
    assert "enemy_hypotheses" in obs.visible_state["team"]
    assert "enemy_hypothesis_count" in obs.visible_state["team"]

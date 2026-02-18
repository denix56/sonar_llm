"""Test coverage for server boat names behavior.
"""

from __future__ import annotations

from sonar_llm.game.engine import GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.rl.schemas import ExperimentMode
from sonar_llm.server import (
    _board_state,
    _display_team_boat_names,
    _fallback_team_boat_names,
    _initial_board_state,
    _parse_team_boat_names,
)


def test_parse_team_boat_names_from_simple_json() -> None:
    """Validate that parse team boat names from simple json.
    """
    fallback = {"blue": "Blue Fallback", "red": "Red Fallback"}
    parsed = _parse_team_boat_names(
        '{"blue":"Neon Kraken","red":"Rusty Otter"}',
        fallback=fallback,
    )
    assert parsed == {"blue": "Neon Kraken", "red": "Rusty Otter"}


def test_parse_team_boat_names_from_nested_json_fence() -> None:
    """Validate that parse team boat names from nested json fence.
    """
    fallback = {"blue": "Blue Fallback", "red": "Red Fallback"}
    parsed = _parse_team_boat_names(
        "```json\n"
        '{"teams":{"blue":{"boat_name":"Turbo Tuna"},"red":{"name":"Disco Manta"}}}\n'
        "```",
        fallback=fallback,
    )
    assert parsed == {"blue": "Turbo Tuna", "red": "Disco Manta"}


def test_initial_and_runtime_board_state_include_boat_names() -> None:
    """Validate that initial and runtime board state include boat names.
    
    Notes:
        Important flow: this routine coordinates `_initial_board_state`, `GameEngine`,
        `_board_state` to keep validation, transformation, and state updates aligned.
    """
    names = {"blue": "Azure Nautilus", "red": "Crimson Walrus"}
    init_state = _initial_board_state(names)
    assert init_state["team_boat_names"] == names
    assert init_state["teams"]["blue"]["boat_name"] == "Azure Nautilus"
    assert init_state["teams"]["red"]["boat_name"] == "Crimson Walrus"

    engine = GameEngine(game_map=GameMap.from_config(10, 10, []), seed=3)
    board_state = _board_state(engine, team_boat_names=names)
    assert board_state["team_boat_names"] == names
    assert board_state["teams"]["blue"]["boat_name"] == "Azure Nautilus"
    assert board_state["teams"]["red"]["boat_name"] == "Crimson Walrus"


def test_fallback_team_boat_names_are_stable_and_distinct() -> None:
    """Validate that fallback team boat names are stable and distinct.
    """
    names_a = _fallback_team_boat_names(match_id=5, seed=11)
    names_b = _fallback_team_boat_names(match_id=5, seed=11)
    assert names_a == names_b
    assert names_a["blue"] != names_a["red"]


def test_display_team_boat_names_marks_trained_vs_no_rl_routes() -> None:
    """Validate that display team boat names marks trained vs no rl routes.
    """
    names = {"blue": "Azure Nautilus", "red": "Crimson Walrus"}
    labeled = _display_team_boat_names(
        team_boat_names=names,
        team_routes={"blue": "trained", "red": "baseline"},
        mode=ExperimentMode.RUN_TRAINED,
        run_profile="trained_vs_no_rl",
    )
    assert labeled["blue"] == "Azure Nautilus - RL"
    assert labeled["red"] == "Crimson Walrus - No RL"

    unchanged = _display_team_boat_names(
        team_boat_names=names,
        team_routes={"blue": "trained", "red": "baseline"},
        mode=ExperimentMode.RUN_TRAINED,
        run_profile="mirror_self_play",
    )
    assert unchanged == names

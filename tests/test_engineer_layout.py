"""Test coverage for engineer layout behavior.
"""

from __future__ import annotations

import pytest

from sonar_llm.game.engine import GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.game.rules import validate_turn_actions
from sonar_llm.game.state import (
    ENGINEER_PANEL_NODES_BY_DIRECTION,
    ENGINEER_RADIATION_NODE_IDS,
)
from sonar_llm.types import ActionSpec, ActionType, Position, Role


@pytest.fixture()
def engine() -> GameEngine:
    """Validate that engine.
    
    Returns:
        Computed value produced by the routine.
    """
    return GameEngine(game_map=GameMap.from_config(6, 6, []), seed=41)


def _turn_actions(*, direction: str, engineer_track: str) -> list[ActionSpec]:
    """Validate that turn actions.
    
    Args:
        direction: Cardinal direction used for movement or panel selection.
        engineer_track: Engineer track used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    """
    return [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": direction}),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": engineer_track},
        ),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]


def test_mark_breakdown_track_must_exist_on_move_direction_panel(engine: GameEngine) -> None:
    """Validate that mark breakdown track must exist on move direction panel.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]

    # Silence does not exist on the W panel in the engineer card layout.
    actions = _turn_actions(direction="W", engineer_track="silence")
    result = validate_turn_actions(engine.state, team_id, actions)

    assert not result.valid
    assert any("not on panel W" in error for error in result.errors)


def test_engine_rejects_disconnected_engineer_track_at_apply_time(engine: GameEngine) -> None:
    """Validate that engine rejects disconnected engineer track at apply time.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]

    actions = _turn_actions(direction="W", engineer_track="silence")
    with pytest.raises(ValueError, match="not on panel W"):
        engine.apply_team_turn(team_id, actions)


def test_move_direction_uses_direction_specific_panel_capacity(engine: GameEngine) -> None:
    """Validate that move direction uses direction specific panel capacity.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.engineer_panels["W"] = set(ENGINEER_PANEL_NODES_BY_DIRECTION["W"])

    actions = _turn_actions(direction="W", engineer_track="torpedo")
    result = validate_turn_actions(engine.state, team_id, actions)

    assert not result.valid
    assert any("engineer panel is full" in error.lower() for error in result.errors)


def test_direction_panel_fullness_counts_ungrouped_lower_nodes(engine: GameEngine) -> None:
    """Validate that direction panel fullness counts ungrouped lower nodes.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]

    # W panel has 5 total nodes (3 top + 2 lower ungrouped radiation nodes).
    # Fill with a mix that includes both lower ungrouped nodes to assert they count.
    team.engineer_panels["W"] = {
        "W.top_torpedo",
        "W.top_mine",
        "W.top_sonar",
        "W.lower_radiation_left",
        "W.lower_radiation_right",
    }

    actions = _turn_actions(direction="W", engineer_track="torpedo")
    result = validate_turn_actions(engine.state, team_id, actions)

    assert not result.valid
    assert any("engineer panel is full" in error.lower() for error in result.errors)


def test_auto_repair_grey_group_clears_w_nodes_and_e_red(engine: GameEngine) -> None:
    """Validate that auto repair grey group clears w nodes and e red.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `_apply_engineer_breakdown`, `any`, `get` to
        keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    events: list[dict[str, object]] = []

    # Pre-mark E red and two W nodes. Final W mark should complete group "grey".
    team.engineer_panels["E"] = {"E.top_torpedo"}
    team.engineer_panels["W"] = {"W.top_mine", "W.top_sonar"}

    engine._apply_engineer_breakdown(  # noqa: SLF001
        team=team,
        direction="W",
        track="torpedo",
        events=events,
    )

    assert "E.top_torpedo" not in team.engineer_panels["E"]
    assert "W.top_torpedo" not in team.engineer_panels["W"]
    assert "W.top_mine" not in team.engineer_panels["W"]
    assert "W.top_sonar" not in team.engineer_panels["W"]
    assert any(
        event.get("type") == "engineer_auto_repair" and event.get("group") == "grey"
        for event in events
    )
    assert not any(event.get("type") == "engineer_damage" for event in events)


def test_duplicate_track_symbols_can_be_marked_until_direction_track_exhausted(
    engine: GameEngine,
) -> None:
    """Validate that duplicate track symbols can be marked until direction track exhausted.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    events: list[dict[str, object]] = []

    engine._apply_engineer_breakdown(  # noqa: SLF001
        team=team,
        direction="N",
        track="mine",
        events=events,
    )
    engine._apply_engineer_breakdown(  # noqa: SLF001
        team=team,
        direction="N",
        track="mine",
        events=events,
    )

    assert team.engineer_panels["N"] == {"N.top_mine", "N.lower_mine"}

    with pytest.raises(ValueError, match="already fully marked in panel N"):
        engine._apply_engineer_breakdown(  # noqa: SLF001
            team=team,
            direction="N",
            track="mine",
            events=events,
        )


def test_all_radiation_nodes_crossed_causes_damage_and_clears_only_radiation_nodes(
    engine: GameEngine,
) -> None:
    """Validate that all radiation nodes crossed causes damage and clears only radiation nodes.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `list`, `add`, `_apply_engineer_breakdown` to
        keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    events: list[dict[str, object]] = []

    team.health = 4
    radiation_nodes = list(ENGINEER_RADIATION_NODE_IDS)
    # Leave N.lower_radiation unmarked; the final mark should trigger radiation overload.
    for node_id in radiation_nodes:
        if node_id == "N.lower_radiation":
            continue
        direction = node_id.split(".", maxsplit=1)[0]
        team.engineer_panels.setdefault(direction, set()).add(node_id)
    # Non-radiation marks should remain after radiation overload clear.
    team.engineer_panels["W"].add("W.top_torpedo")
    team.engineer_panels["N"].add("N.top_mine")

    engine._apply_engineer_breakdown(  # noqa: SLF001
        team=team,
        direction="N",
        track="radiation",
        events=events,
    )

    assert team.health == 3
    assert all(
        radiation_node
        not in team.engineer_panels.get(radiation_node.split(".", maxsplit=1)[0], set())
        for radiation_node in ENGINEER_RADIATION_NODE_IDS
    )
    assert "W.top_torpedo" in team.engineer_panels["W"]
    assert "N.top_mine" in team.engineer_panels["N"]
    assert any(
        event.get("type") == "engineer_damage" and event.get("reason") == "radiation_overload"
        for event in events
    )
    assert any(
        event.get("type") == "engineer_clear"
        and event.get("reason") == "radiation_overload"
        and event.get("scope") == "radiation"
        for event in events
    )


def test_panel_overload_clears_only_overloaded_direction_panel(engine: GameEngine) -> None:
    """Validate that panel overload clears only overloaded direction panel.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `_apply_engineer_breakdown`, `any`, `set` to
        keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    events: list[dict[str, object]] = []

    team.health = 4
    team.engineer_panels["N"] = {
        "N.top_mine",
        "N.top_torpedo",
        "N.top_sonar",
        "N.lower_mine",
    }
    team.engineer_panels["W"] = {"W.top_torpedo"}

    engine._apply_engineer_breakdown(  # noqa: SLF001
        team=team,
        direction="N",
        track="radiation",
        events=events,
    )

    assert team.health == 3
    assert team.engineer_panels["N"] == set()
    assert team.engineer_panels["W"] == {"W.top_torpedo"}
    assert any(
        event.get("type") == "engineer_damage" and event.get("reason") == "panel_overload"
        for event in events
    )
    assert any(
        event.get("type") == "engineer_clear"
        and event.get("reason") == "panel_overload"
        and event.get("scope") == "panel"
        and event.get("direction") == "N"
        for event in events
    )

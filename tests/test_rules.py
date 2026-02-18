"""Test coverage for rules behavior.
"""

from __future__ import annotations

from typing import Any

import pytest

from sonar_llm.game.engine import GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.game.rules import DIRECTION_DELTAS, compute_next_position, legal_hints_for_team, validate_turn_actions
from sonar_llm.types import ActionSpec, ActionType, Position, Role


@pytest.fixture()
def engine() -> GameEngine:
    """Validate that engine.
    
    Returns:
        Computed value produced by the routine.
    """
    return GameEngine(game_map=GameMap.from_config(5, 5, []), seed=1)


def _first_legal_direction(engine: GameEngine, team_id: str) -> str:
    """Validate that first legal direction.
    
    Args:
        engine: Game engine instance that owns mutable game state.
        team_id: Identifier of the team this operation targets.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        AssertionError: If an internal invariant is violated.
    """
    team = engine.state.teams[team_id]
    game_map = engine.state.game_map
    for direction in DIRECTION_DELTAS:
        candidate = compute_next_position(team.position, direction)
        if game_map.in_bounds(candidate) and not game_map.blocked(candidate) and candidate not in team.trail:
            return direction
    raise AssertionError("No legal move direction found for test setup.")


def test_valid_move_and_charge(engine: GameEngine) -> None:
    """Validate that valid move and charge.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    direction = _first_legal_direction(engine, team_id)
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": direction}),
        ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.CHARGE_SYSTEM,
            payload={"system": "torpedo"},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors


def test_invalid_move_out_of_bounds(engine: GameEngine) -> None:
    """Validate that invalid move out of bounds.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=0, y=0)
    team.trail = [team.position]
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "W"}),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert any("out of bounds" in error for error in result.errors)


def test_move_diagonal_direction_is_illegal(engine: GameEngine) -> None:
    """Validate that move diagonal direction is illegal.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "NE"}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "MOVE requires direction in {N,S,E,W}." in result.errors


def test_torpedo_requires_charge(engine: GameEngine) -> None:
    """Validate that torpedo requires charge.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 1, "target_y": 1},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Torpedo not charged." in result.errors


def test_torpedo_can_fire_on_same_turn_when_first_mate_completes_charge(engine: GameEngine) -> None:
    """Validate that USE_TORPEDO is legal when CHARGE_SYSTEM completes torpedo charge this turn."""
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["torpedo"] = 2
    direction = _first_legal_direction(engine, team_id)
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": direction}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 4, "target_y": 2},
        ),
        ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.CHARGE_SYSTEM,
            payload={"system": "torpedo"},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors


def test_engine_applies_charge_before_torpedo_activation_in_same_turn(engine: GameEngine) -> None:
    """Validate engine execution order for same-turn charge-and-fire torpedo actions."""
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["torpedo"] = 2
    direction = _first_legal_direction(engine, team_id)
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": direction}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 4, "target_y": 2},
        ),
        ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.CHARGE_SYSTEM,
            payload={"system": "torpedo"},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors

    outcome = engine.apply_team_turn(team_id, actions)
    event_types = [event["type"] for event in outcome.events]
    assert "charge" in event_types
    assert "torpedo" in event_types
    assert event_types.index("charge") < event_types.index("torpedo")
    assert engine.state.teams[team_id].systems["torpedo"] == 0


def test_use_torpedo_must_be_captain(engine: GameEngine) -> None:
    """Validate that use torpedo must be captain.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 1, "target_y": 1},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Only captain can issue USE_TORPEDO." in result.errors


def test_track_enemy_must_be_radio_operator(engine: GameEngine) -> None:
    """Validate that track enemy must be radio operator.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(role=Role.ENGINEER, action_type=ActionType.TRACK_ENEMY, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Only radio_operator can issue TRACK_ENEMY." in result.errors


def test_use_mine_must_be_captain(engine: GameEngine) -> None:
    """Validate that use mine must be captain.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    engine.state.teams[team_id].systems["mine"] = 2
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.USE_MINE,
            payload={"target_x": 1, "target_y": 1},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Only captain can issue USE_MINE." in result.errors


def test_move_into_own_mine_is_illegal(engine: GameEngine) -> None:
    """Validate that move into own mine is illegal.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=0, y=0)
    team.trail = [team.position]
    team.mines.add(Position(x=1, y=0))
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Illegal move E: cannot move onto own mine." in result.errors


def test_use_mine_target_must_be_adjacent(engine: GameEngine) -> None:
    """Validate that use mine target must be adjacent.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    engine.state.teams[team_id].systems["mine"] = 2
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_MINE,
            payload={"target_x": 3, "target_y": 3},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert any("Mine target must be adjacent to current position" in error for error in result.errors)


def test_use_mine_with_move_uses_post_move_adjacency_reference(engine: GameEngine) -> None:
    """Validate that use mine with move uses post move adjacency reference.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.systems["mine"] = 2

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_MINE,
            payload={"target_x": 3, "target_y": 1},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors


def test_use_mine_target_cannot_be_on_trail(engine: GameEngine) -> None:
    """Validate that use mine target cannot be on trail.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.systems["mine"] = 2
    team.position = Position(x=2, y=2)
    team.trail = [team.position, Position(x=3, y=2)]
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_MINE,
            payload={"target_x": 3, "target_y": 2},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Mine target cannot be on your trail." in result.errors


def test_trigger_mine_must_be_captain(engine: GameEngine) -> None:
    """Validate that trigger mine must be captain.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.mines.add(Position(x=1, y=0))
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 1, "target_y": 0},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Only captain can issue TRIGGER_MINE." in result.errors


def test_trigger_mine_requires_existing_mine(engine: GameEngine) -> None:
    """Validate that trigger mine requires existing mine.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    actions = [
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.MOVE,
            payload={"direction": _first_legal_direction(engine, team_id)},
        ),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 1, "target_y": 1},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "TRIGGER_MINE target must match one of your placed mines." in result.errors


def test_trigger_mine_allowed_on_surface_turn(engine: GameEngine) -> None:
    """Validate that trigger mine allowed on surface turn.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=4, y=4)
    team.trail = [team.position]
    team.mines.add(Position(x=1, y=0))
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 1, "target_y": 0},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors


def test_trigger_mine_self_damage_rejected_without_decisive_win(engine: GameEngine) -> None:
    """Validate that trigger mine self damage rejected without decisive win.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `Position`, `add`, `validate_turn_actions` to
        keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    enemy.position = Position(x=4, y=4)
    enemy.trail = [enemy.position]
    team.mines.add(Position(x=2, y=1))
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 2, "target_y": 1},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert any("avoidable self-damage" in error for error in result.errors)


def test_trigger_mine_self_damage_allowed_when_it_secures_win(engine: GameEngine) -> None:
    """Validate that trigger mine self damage allowed when it secures win.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `Position`, `add`, `validate_turn_actions` to
        keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.health = 4
    enemy.position = Position(x=2, y=1)
    enemy.trail = [enemy.position]
    enemy.health = 1
    team.mines.add(Position(x=2, y=1))
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 2, "target_y": 1},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors


def test_use_torpedo_self_damage_rejected_without_decisive_win(engine: GameEngine) -> None:
    """Validate that use torpedo self damage rejected without decisive win.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `Position`, `validate_turn_actions`, `any` to
        keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["torpedo"] = 3
    enemy.position = Position(x=5, y=5)
    enemy.trail = [enemy.position]
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 2, "target_y": 1},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "mine"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert any("USE_TORPEDO would cause avoidable self-damage" in error for error in result.errors)


def test_use_torpedo_self_damage_allowed_when_it_secures_win(engine: GameEngine) -> None:
    """Validate that use torpedo self damage allowed when it secures win.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `Position`, `validate_turn_actions`,
        `opposing_team_id` to keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.health = 4
    team.systems["torpedo"] = 3
    enemy.position = Position(x=2, y=1)
    enemy.trail = [enemy.position]
    enemy.health = 1
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 2, "target_y": 1},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "mine"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors


def test_use_torpedo_self_damage_allowed_on_first_enemy_hit_win_rule(engine: GameEngine) -> None:
    """Validate that use torpedo self damage allowed on first enemy hit win rule.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `Position`, `validate_turn_actions`,
        `opposing_team_id` to keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.health = 4
    team.systems["torpedo"] = 3
    enemy.position = Position(x=2, y=1)
    enemy.trail = [enemy.position]
    enemy.health = 4
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 2, "target_y": 1},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "mine"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors


def test_trigger_mine_requires_functional_mine_system(engine: GameEngine) -> None:
    """Validate that trigger mine requires functional mine system.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.mines.add(Position(x=1, y=0))
    team.engineer_blocked_systems.add("mine")
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 1, "target_y": 0},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Mine system is blocked by engineer breakdown." in result.errors


def test_legal_hints_hide_trigger_mine_when_mine_system_blocked(engine: GameEngine) -> None:
    """Validate that legal hints hide trigger mine when mine system blocked.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `add`, `legal_hints_for_team`, `Position` to
        keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.mines.add(Position(x=1, y=1))

    unblocked_hints = legal_hints_for_team(engine.state, team_id)
    unblocked_types = [entry["action_type"] for entry in unblocked_hints["captain"]["actions"]]
    assert "trigger_mine" in unblocked_types

    team.engineer_blocked_systems.add("mine")
    blocked_hints = legal_hints_for_team(engine.state, team_id)
    blocked_types = [entry["action_type"] for entry in blocked_hints["captain"]["actions"]]
    assert "trigger_mine" not in blocked_types


def test_cannot_revisit_start_without_surface(engine: GameEngine) -> None:
    """Validate that cannot revisit start without surface.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=1)
    team.trail = [Position(x=1, y=1), Position(x=2, y=1)]
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "W"}),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Illegal move W: revisits trail position." in result.errors


def test_cannot_activate_two_systems_in_one_turn(engine: GameEngine) -> None:
    """Validate that cannot activate two systems in one turn.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `Position`, `validate_turn_actions`, `any` to
        keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["torpedo"] = 3
    team.systems["mine"] = 2
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 1, "target_y": 1},
        ),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_MINE,
            payload={"target_x": 2, "target_y": 3},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert any("At most one system activation is allowed per turn" in error for error in result.errors)


def test_trigger_mine_does_not_count_as_system_activation(engine: GameEngine) -> None:
    """Validate that trigger mine does not count as system activation.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.systems["torpedo"] = 3
    team.mines.add(Position(x=4, y=1))
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 4, "target_y": 1},
        ),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 4, "target_y": 1},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors


def test_engineer_mark_rejects_avoidable_self_damage(engine: GameEngine) -> None:
    """Validate that engineer mark rejects avoidable self damage.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `Position`, `validate_turn_actions`, `any` to
        keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.engineer_panels["W"] = {"W.lower_radiation_left", "W.lower_radiation_right"}
    team.engineer_panels["S"] = {"S.lower_radiation"}
    team.engineer_panels["E"] = {"E.lower_radiation"}
    team.engineer_panels["N"] = {"N.top_mine", "N.top_torpedo"}

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "radiation"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert any("causes avoidable self-damage" in error for error in result.errors)


def test_engineer_mark_allows_unavoidable_self_damage(engine: GameEngine) -> None:
    """Validate that engineer mark allows unavoidable self damage.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `Position`, `validate_turn_actions`,
        `ActionSpec` to keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.engineer_panels["W"] = {"W.lower_radiation_left", "W.lower_radiation_right"}
    team.engineer_panels["S"] = {"S.lower_radiation"}
    team.engineer_panels["E"] = {"E.lower_radiation"}
    team.engineer_panels["N"] = {
        "N.top_mine",
        "N.lower_mine",
        "N.top_torpedo",
        "N.top_sonar",
    }

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "radiation"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors


def test_same_turn_engineer_mark_can_block_sonar_and_invalidate_use_sonar(engine: GameEngine) -> None:
    """Validate that same turn engineer mark can block sonar and invalidate use sonar.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    
    Notes:
        Important flow: this routine coordinates `Position`, `validate_turn_actions`, `any` to
        keep validation, transformation, and state updates aligned.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["sonar"] = 2
    # One sonar mark already present; second sonar mark this turn blocks sonar/drone.
    team.engineer_panels["W"] = {"W.top_sonar"}

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "sonar"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.USE_SONAR, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert any("would be blocked after engineer breakdown this turn" in error for error in result.errors)


@pytest.mark.parametrize(
    ("activation_action", "setup"),
    [
        (
            ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.USE_TORPEDO,
                payload={"target_x": 1, "target_y": 1},
            ),
            lambda team: team.systems.__setitem__("torpedo", 3),
        ),
        (
            ActionSpec(
                role=Role.FIRST_MATE,
                action_type=ActionType.USE_SONAR,
                payload={},
            ),
            lambda team: team.systems.__setitem__("sonar", 2),
        ),
        (
            ActionSpec(
                role=Role.FIRST_MATE,
                action_type=ActionType.USE_DRONE,
                payload={"sector": 2},
            ),
            lambda team: team.systems.__setitem__("drone", 3),
        ),
        (
            ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.USE_MINE,
                payload={"target_x": 2, "target_y": 1},
            ),
            lambda team: team.systems.__setitem__("mine", 2),
        ),
        (
            ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.USE_SILENCE,
                payload={"direction": "E", "distance": 2},
            ),
            lambda team: team.systems.__setitem__("silence", 5),
        ),
    ],
)
def test_surface_turn_disallows_system_activation(
    engine: GameEngine,
    activation_action: ActionSpec,
    setup: Any,
) -> None:
    """Validate that surface turn disallows system activation.
    
    Args:
        engine: Game engine instance that owns mutable game state.
        activation_action: Activation action used by this routine.
        setup: Setup used by this routine.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    setup(team)
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        activation_action,
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert any(
        "System activation is not allowed on a SURFACE turn" in error
        for error in result.errors
    )


def test_use_silence_must_be_captain(engine: GameEngine) -> None:
    """Validate that use silence must be captain.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.USE_SILENCE,
            payload={"direction": "E", "distance": 2},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Only captain can issue USE_SILENCE." in result.errors


def test_use_silence_rejects_diagonal_direction(engine: GameEngine) -> None:
    """Validate that use silence rejects diagonal direction.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.systems["silence"] = 5
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_SILENCE,
            payload={"direction": "NE", "distance": 2},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "USE_SILENCE requires direction in {N,S,E,W}." in result.errors


def test_use_silence_rejects_distance_above_four(engine: GameEngine) -> None:
    """Validate that use silence rejects distance above four.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.systems["silence"] = 5
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_SILENCE,
            payload={"direction": "E", "distance": 5},
        ),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "USE_SILENCE distance must be between 0 and 4." in result.errors


def test_engineer_mark_not_required_on_silence_zero(engine: GameEngine) -> None:
    """Validate that engineer mark not required on silence zero.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.systems["silence"] = 5
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": _first_legal_direction(engine, team_id)}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_SILENCE,
            payload={"direction": "E", "distance": 0},
        ),
        ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert result.valid, result.errors


def test_engineer_mark_forbidden_on_silence_zero(engine: GameEngine) -> None:
    """Validate that engineer mark forbidden on silence zero.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.systems["silence"] = 5
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": _first_legal_direction(engine, team_id)}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_SILENCE,
            payload={"direction": "E", "distance": 0},
        ),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Engineer cannot issue MARK_BREAKDOWN when USE_SILENCE distance is 0." in result.errors


def test_legal_hints_include_silence_zero_distance(engine: GameEngine) -> None:
    """Validate that legal hints include silence zero distance.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.systems["silence"] = 5
    hints = legal_hints_for_team(engine.state, team_id)
    silence_actions = [
        entry for entry in hints["captain"]["actions"] if entry.get("action_type") == "use_silence"
    ]
    assert silence_actions
    assert 0 in silence_actions[0]["payload"]["distance"]


def test_use_sonar_must_be_first_mate(engine: GameEngine) -> None:
    """Validate that use sonar must be first mate.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.USE_SONAR, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Only first_mate can issue USE_SONAR." in result.errors


def test_use_drone_must_be_first_mate(engine: GameEngine) -> None:
    """Validate that use drone must be first mate.
    
    Args:
        engine: Game engine instance that owns mutable game state.
    """
    team_id = engine.active_team_id
    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.USE_DRONE, payload={}),
    ]
    result = validate_turn_actions(engine.state, team_id, actions)
    assert not result.valid
    assert "Only first_mate can issue USE_DRONE." in result.errors

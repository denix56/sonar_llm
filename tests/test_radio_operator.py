"""Test coverage for radio operator behavior.
"""

from __future__ import annotations

from sonar_llm.game.engine import GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.types import ActionSpec, ActionType, Position, Role


def _noop_actions_for_non_captain(*, engineer_action: ActionSpec | None = None) -> list[ActionSpec]:
    """Validate that noop actions for non captain.
    
    Args:
        engineer_action: Engineer action used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    """
    if engineer_action is None:
        engineer_action = ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={})
    return [
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        engineer_action,
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]


def test_radio_hypotheses_start_as_all_open_cells() -> None:
    """Validate that radio hypotheses start as all open cells.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=11)
    for team in engine.state.teams.values():
        assert len(team.enemy_hypotheses) == 36


def test_enemy_move_updates_observer_hypotheses() -> None:
    """Validate that enemy move updates observer hypotheses.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `extend` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=12)
    blue = engine.state.teams["blue"]
    blue.position = Position(x=1, y=1)
    blue.trail = [blue.position]

    actions = [ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"})]
    actions.extend(
        _noop_actions_for_non_captain(
            engineer_action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "torpedo"},
            )
        )
    )
    engine.apply_team_turn("blue", actions)

    red_hypotheses = engine.state.teams["red"].enemy_hypotheses
    assert len(red_hypotheses) == 30
    assert all(pos.x >= 1 for pos in red_hypotheses)


def test_enemy_surface_resets_observer_hypotheses_to_sector() -> None:
    """Validate that enemy surface resets observer hypotheses to sector.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `extend` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=13)
    blue = engine.state.teams["blue"]
    blue.position = Position(x=5, y=1)  # Sector 2 on a 6x6 map.
    blue.trail = [blue.position]

    actions = [ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={})]
    actions.extend(_noop_actions_for_non_captain())
    engine.apply_team_turn("blue", actions)

    red = engine.state.teams["red"]
    assert red.enemy_surface_sector == 2
    assert len(red.enemy_hypotheses) == 9
    assert all(pos.x >= 3 and pos.y < 3 for pos in red.enemy_hypotheses)


def test_enemy_surface_intersects_existing_hypotheses_with_sector() -> None:
    """Validate that enemy surface intersects existing hypotheses with sector.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `extend` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=16)
    blue = engine.state.teams["blue"]
    red = engine.state.teams["red"]
    blue.position = Position(x=5, y=1)  # Sector 2 on 6x6.
    blue.trail = [blue.position]
    red.enemy_hypotheses = {
        Position(x=4, y=0),  # sector 2
        Position(x=5, y=1),  # sector 2
        Position(x=0, y=5),  # sector 3
        Position(x=1, y=1),  # sector 1
    }

    actions = [ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={})]
    actions.extend(_noop_actions_for_non_captain())
    engine.apply_team_turn("blue", actions)

    assert red.enemy_surface_sector == 2
    assert red.enemy_hypotheses == {
        Position(x=4, y=0),
        Position(x=5, y=1),
    }


def test_enemy_surface_uses_sector_fallback_when_intersection_empty() -> None:
    """Validate that enemy surface uses sector fallback when intersection empty.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `extend` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=17)
    blue = engine.state.teams["blue"]
    red = engine.state.teams["red"]
    blue.position = Position(x=5, y=1)  # Sector 2 on 6x6.
    blue.trail = [blue.position]
    red.enemy_hypotheses = {
        Position(x=0, y=0),  # sector 1
        Position(x=1, y=1),  # sector 1
        Position(x=2, y=5),  # sector 3
    }

    actions = [ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={})]
    actions.extend(_noop_actions_for_non_captain())
    engine.apply_team_turn("blue", actions)

    assert red.enemy_surface_sector == 2
    assert len(red.enemy_hypotheses) == 9
    assert all(pos.x >= 3 and pos.y < 3 for pos in red.enemy_hypotheses)


def test_enemy_silence_expands_hypotheses_by_full_hidden_range() -> None:
    """Validate that enemy silence expands hypotheses by full hidden range.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `extend` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(10, 10, []), seed=15)
    blue = engine.state.teams["blue"]
    red = engine.state.teams["red"]
    blue.position = Position(x=1, y=1)
    blue.trail = [blue.position]
    blue.systems["silence"] = 5
    red.enemy_hypotheses = {Position(x=5, y=5)}

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_SILENCE,
            payload={"direction": "E", "distance": 1},
        ),
    ]
    actions.extend(
        _noop_actions_for_non_captain(
            engineer_action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "torpedo"},
            )
        )
    )
    engine.apply_team_turn("blue", actions)

    # After MOVE E, baseline becomes (6,5). Hidden silence then expands uncertainty
    # as if enemy could have moved 0..4, not just the declared distance=1.
    assert Position(x=2, y=5) in red.enemy_hypotheses


def test_track_enemy_filters_with_same_turn_drone_intel() -> None:
    """Validate that track enemy filters with same turn drone intel.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `apply_team_turn` to
        keep validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=14)
    blue = engine.state.teams["blue"]
    red = engine.state.teams["red"]
    blue.position = Position(x=2, y=2)
    blue.trail = [blue.position]
    red.position = Position(x=4, y=2)
    red.trail = [red.position]
    blue.systems["drone"] = 3

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.USE_DRONE, payload={"sector": 2}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.TRACK_ENEMY, payload={}),
    ]
    outcome = engine.apply_team_turn("blue", actions)

    hypotheses = blue.enemy_hypotheses
    assert len(hypotheses) == 9
    assert all(pos.x >= 3 and pos.y < 3 for pos in hypotheses)

    tracking_events = [event for event in outcome.events if event.get("type") == "track_enemy"]
    assert tracking_events
    assert tracking_events[0]["after_count"] == 9


def test_enemy_torpedo_filters_observer_hypotheses_to_straight_line_band() -> None:
    """Validate that enemy torpedo launch constrains observer hypotheses."""
    engine = GameEngine(game_map=GameMap.from_config(8, 8, []), seed=18)
    blue = engine.state.teams["blue"]
    red = engine.state.teams["red"]
    blue.position = Position(x=2, y=2)
    blue.trail = [blue.position]
    blue.systems["torpedo"] = 3
    engine.state.active_team_id = "blue"

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 6, "target_y": 2},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]
    engine.apply_team_turn("blue", actions)

    expected = (
        {Position(x=x, y=2) for x in range(2, 8)}
        | {Position(x=6, y=y) for y in range(0, 7)}
    )
    assert red.enemy_hypotheses == expected
    assert red.enemy_surface_sector is None


def test_track_enemy_filters_with_same_turn_torpedo_intel() -> None:
    """Validate that track_enemy consumes same-turn torpedo intel."""
    engine = GameEngine(game_map=GameMap.from_config(8, 8, []), seed=19)
    blue = engine.state.teams["blue"]
    red = engine.state.teams["red"]
    blue.position = Position(x=2, y=2)
    blue.trail = [blue.position]
    blue.systems["torpedo"] = 3
    red.position = Position(x=0, y=7)
    red.trail = [red.position]

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 6, "target_y": 2},
        ),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.TRACK_ENEMY, payload={}),
    ]
    outcome = engine.apply_team_turn("blue", actions)

    expected = (
        {Position(x=x, y=2) for x in range(2, 8)}
        | {Position(x=6, y=y) for y in range(0, 7)}
    )
    assert blue.enemy_hypotheses == expected
    tracking_events = [event for event in outcome.events if event.get("type") == "track_enemy"]
    assert tracking_events
    assert "torpedo_line" in tracking_events[0]["intel_used"]

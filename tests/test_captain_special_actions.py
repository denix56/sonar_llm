"""Test coverage for captain special actions behavior.
"""

from __future__ import annotations

from sonar_llm.game.engine import GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.types import ActionSpec, ActionType, Position, Role


def _base_actions(
    *,
    captain_action: ActionSpec,
    captain_extra: ActionSpec | None = None,
    engineer_action: ActionSpec | None = None,
) -> list[ActionSpec]:
    """Validate that base actions.
    
    Args:
        captain_action: Captain action used by this routine.
        captain_extra: Captain extra used by this routine.
        engineer_action: Engineer action used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    """
    actions = [captain_action]
    if captain_extra is not None:
        actions.append(captain_extra)
    if engineer_action is None:
        engineer_action = ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={})
    actions.extend(
        [
            ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
            engineer_action,
            ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
        ]
    )
    return actions


def test_captain_use_mine_places_mine() -> None:
    """Validate that captain use mine places mine.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `_base_actions` to
        keep validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=31)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.systems["mine"] = 2

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_MINE,
            payload={"target_x": 3, "target_y": 1},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )
    outcome = engine.apply_team_turn(team_id, actions)

    assert Position(x=3, y=1) in team.mines
    assert any(event["type"] == "mine_placed" for event in outcome.events)


def test_mine_does_not_trigger_automatically_on_enemy_move() -> None:
    """Validate that mine does not trigger automatically on enemy move.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `add` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=32)
    blue = engine.state.teams["blue"]
    red = engine.state.teams["red"]
    blue.position = Position(x=0, y=0)
    blue.trail = [blue.position]
    red.position = Position(x=1, y=0)
    red.trail = [red.position]
    blue.mines.add(Position(x=2, y=0))
    engine.state.active_team_id = "red"

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )
    outcome = engine.apply_team_turn("red", actions)

    assert red.health == 4
    assert Position(x=2, y=0) in blue.mines
    assert not any(event["type"] == "mine_triggered" for event in outcome.events)


def test_captain_trigger_mine_detonates_and_removes_mine() -> None:
    """Validate that captain trigger mine detonates and removes mine.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `add` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=321)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=0, y=0)
    team.trail = [team.position]
    enemy.position = Position(x=2, y=2)
    enemy.trail = [enemy.position]
    team.mines.add(Position(x=2, y=2))

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 2, "target_y": 2},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )
    outcome = engine.apply_team_turn(team_id, actions)

    assert Position(x=2, y=2) not in team.mines
    assert enemy.health == 2
    trigger_events = [event for event in outcome.events if event["type"] == "mine_triggered"]
    assert trigger_events
    assert trigger_events[0]["enemy_damage"] == 2


def test_captain_trigger_mine_deals_diagonal_splash_damage() -> None:
    """Validate that captain trigger mine deals diagonal splash damage.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `add` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=325)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=0, y=0)
    team.trail = [team.position]
    enemy.position = Position(x=3, y=3)
    enemy.trail = [enemy.position]
    team.mines.add(Position(x=2, y=2))

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 2, "target_y": 2},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )
    outcome = engine.apply_team_turn(team_id, actions)

    trigger_events = [event for event in outcome.events if event["type"] == "mine_triggered"]
    assert trigger_events
    assert trigger_events[0]["enemy_damage"] == 1
    assert enemy.health == 3


def test_captain_move_always_advances_one_cell() -> None:
    """Validate that captain move always advances one cell.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `_base_actions` to
        keep validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=320)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]

    actions = _base_actions(
        captain_action=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.MOVE,
            payload={"direction": "E", "distance": 4},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )
    outcome = engine.apply_team_turn(team_id, actions)

    assert team.position == Position(x=3, y=2)
    move_events = [event for event in outcome.events if event["type"] == "move"]
    assert len(move_events) == 1
    assert move_events[0]["position"] == {"x": 3, "y": 2}


def test_captain_torpedo_deals_diagonal_splash_damage() -> None:
    """Validate that captain torpedo deals diagonal splash damage.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `_base_actions` to
        keep validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(7, 7, []), seed=326)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.systems["torpedo"] = 3
    enemy.position = Position(x=5, y=3)
    enemy.trail = [enemy.position]

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 4, "target_y": 2},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )
    outcome = engine.apply_team_turn(team_id, actions)

    torpedo_events = [event for event in outcome.events if event["type"] == "torpedo"]
    assert torpedo_events
    assert torpedo_events[0]["enemy_damage"] == 1
    assert torpedo_events[0]["direct_hit"] is False
    assert enemy.health == 3


def test_first_hit_torpedo_declares_immediate_winner() -> None:
    """Validate that first hit torpedo declares immediate winner.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `_base_actions` to
        keep validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(7, 7, []), seed=327)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.systems["torpedo"] = 3
    enemy.position = Position(x=5, y=3)
    enemy.trail = [enemy.position]
    enemy.health = 4

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 4, "target_y": 2},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )
    outcome = engine.apply_team_turn(team_id, actions)

    assert outcome.winner == team_id
    assert engine.state.winner == team_id
    assert engine.state.terminal_reason == "first_hit_enemy"
    assert enemy.health == 3


def test_first_hit_trigger_mine_declares_immediate_winner() -> None:
    """Validate that first hit trigger mine declares immediate winner.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `add` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=328)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=0, y=0)
    team.trail = [team.position]
    enemy.position = Position(x=3, y=3)
    enemy.trail = [enemy.position]
    enemy.health = 4
    team.mines.add(Position(x=2, y=2))

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 2, "target_y": 2},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )
    outcome = engine.apply_team_turn(team_id, actions)

    assert outcome.winner == team_id
    assert engine.state.winner == team_id
    assert engine.state.terminal_reason == "first_hit_enemy"
    assert enemy.health == 3


def test_captain_trigger_mine_allowed_on_surface_turn() -> None:
    """Validate that captain trigger mine allowed on surface turn.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `add` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=322)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[engine.state.opposing_team_id(team_id)]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    enemy.position = Position(x=3, y=1)
    enemy.trail = [enemy.position]
    team.mines.add(Position(x=3, y=1))

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 3, "target_y": 1},
        ),
    )
    outcome = engine.apply_team_turn(team_id, actions)

    assert Position(x=3, y=1) not in team.mines
    trigger_events = [event for event in outcome.events if event["type"] == "mine_triggered"]
    assert trigger_events


def test_captain_trigger_mine_blocked_when_mine_system_broken() -> None:
    """Validate that captain trigger mine blocked when mine system broken.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `add` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=323)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.mines.add(Position(x=3, y=1))
    team.engineer_panels["W"] = {"W.top_mine"}

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.TRIGGER_MINE,
            payload={"target_x": 3, "target_y": 1},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "mine"},
        ),
    )

    try:
        engine.apply_team_turn(team_id, actions)
        raised = False
    except ValueError as exc:
        raised = True
        assert "mine system" in str(exc).lower()
        assert "broken" in str(exc).lower()

    assert raised


def test_captain_use_silence_moves_submarine() -> None:
    """Validate that captain use silence moves submarine.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `_base_actions` to
        keep validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(7, 7, []), seed=33)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.systems["silence"] = 5

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_SILENCE,
            payload={"direction": "E", "distance": 3},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )
    outcome = engine.apply_team_turn(team_id, actions)

    assert team.position == Position(x=5, y=1)
    assert any(event["type"] == "silence" for event in outcome.events)


def test_surface_turn_rejects_system_activation() -> None:
    """Validate that surface turn rejects system activation.
    """
    engine = GameEngine(game_map=GameMap.from_config(7, 7, []), seed=333)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.systems["silence"] = 5

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_SILENCE,
            payload={"direction": "E", "distance": 2},
        ),
    )

    try:
        engine.apply_team_turn(team_id, actions)
        raised = False
    except ValueError as exc:
        raised = True
        assert "System activation is not allowed on a SURFACE turn" in str(exc)

    assert raised


def test_captain_use_silence_zero_skips_engineer_marking() -> None:
    """Validate that captain use silence zero skips engineer marking.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Position`, `_base_actions` to
        keep validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(7, 7, []), seed=331)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.systems["silence"] = 5

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_SILENCE,
            payload={"direction": "N", "distance": 0},
        ),
        engineer_action=ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={}),
    )
    outcome = engine.apply_team_turn(team_id, actions)

    assert team.position == Position(x=2, y=1)
    assert not any(event["type"] == "engineer_mark_breakdown" for event in outcome.events)
    assert any(event["type"] == "silence" and event["distance"] == 0 for event in outcome.events)


def test_captain_use_silence_zero_rejects_engineer_marking() -> None:
    """Validate that captain use silence zero rejects engineer marking.
    """
    engine = GameEngine(game_map=GameMap.from_config(7, 7, []), seed=332)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.systems["silence"] = 5

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
        captain_extra=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.USE_SILENCE,
            payload={"direction": "N", "distance": 0},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )

    try:
        engine.apply_team_turn(team_id, actions)
        raised = False
    except ValueError as exc:
        raised = True
        assert "mark_breakdown" in str(exc).lower()
        assert "distance is 0" in str(exc).lower()

    assert raised


def test_surface_resets_route_to_current_position() -> None:
    """Validate that surface resets route to current position.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=334)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.position = Position(x=3, y=3)
    team.trail = [Position(x=3, y=3), Position(x=4, y=3), Position(x=4, y=4)]

    actions = _base_actions(
        captain_action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
    )
    engine.apply_team_turn(team_id, actions)

    assert team.trail == [team.position]


def test_engine_rejects_non_captain_torpedo_execution() -> None:
    """Validate that engine rejects non captain torpedo execution.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=34)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.systems["torpedo"] = 3

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.USE_TORPEDO,
            payload={"target_x": 1, "target_y": 1},
        ),
        ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]

    try:
        engine.apply_team_turn(team_id, actions)
        raised = False
    except ValueError as exc:
        raised = True
        assert "captain" in str(exc).lower()

    assert raised


def test_engine_rejects_diagonal_move_execution() -> None:
    """Validate that engine rejects diagonal move execution.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=341)
    team_id = engine.active_team_id

    actions = _base_actions(
        captain_action=ActionSpec(
            role=Role.CAPTAIN,
            action_type=ActionType.MOVE,
            payload={"direction": "NE"},
        ),
        engineer_action=ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "torpedo"},
        ),
    )

    try:
        engine.apply_team_turn(team_id, actions)
        raised = False
    except ValueError as exc:
        raised = True
        assert "direction in {n,s,e,w}" in str(exc).lower()

    assert raised


def test_engine_rejects_non_first_mate_sonar_execution() -> None:
    """Validate that engine rejects non first mate sonar execution.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=35)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.systems["sonar"] = 2

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.USE_SONAR, payload={}),
        ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]

    try:
        engine.apply_team_turn(team_id, actions)
        raised = False
    except ValueError as exc:
        raised = True
        assert "first_mate" in str(exc).lower()

    assert raised


def test_engine_rejects_non_first_mate_drone_execution() -> None:
    """Validate that engine rejects non first mate drone execution.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=36)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    team.systems["drone"] = 3

    actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.USE_DRONE, payload={}),
        ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
    ]

    try:
        engine.apply_team_turn(team_id, actions)
        raised = False
    except ValueError as exc:
        raised = True
        assert "first_mate" in str(exc).lower()

    assert raised

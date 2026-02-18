"""Test coverage for arbiter behavior.
"""

from __future__ import annotations

from dataclasses import dataclass

from sonar_llm.game.engine import GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.game.rules import DIRECTION_DELTAS, compute_next_position, legal_hints_for_team, validate_turn_actions
from sonar_llm.orchestrator.arbiter import Arbiter
from sonar_llm.types import ActionSpec, ActionType, Message, Position, Role, RoleProposal


@dataclass
class _CaptainStub:
    """Represent captain stub.
    
    Attributes:
        actions: Actions involved in this operation.
    """
    actions: list[ActionSpec]

    def resolve_conflicts(self, **_: object) -> list[ActionSpec]:
        """Validate that resolve conflicts.
        
        Args:
            **_: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Ordered collection produced by this routine.
        """
        return self.actions


def _base_proposals() -> list[RoleProposal]:
    """Validate that base proposals.
    
    Returns:
        Ordered collection produced by this routine.
    """
    return [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(
                role=Role.FIRST_MATE,
                action_type=ActionType.CHARGE_SYSTEM,
                payload={"system": "torpedo"},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]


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
        if (
            game_map.in_bounds(candidate)
            and not game_map.blocked(candidate)
            and candidate not in team.trail
            and candidate not in team.mines
        ):
            return direction
    raise AssertionError("No legal direction for captain move.")


def _valid_minimal_proposals(engine: GameEngine, team_id: str) -> list[RoleProposal]:
    """Validate that valid minimal proposals.
    
    Args:
        engine: Game engine instance that owns mutable game state.
        team_id: Identifier of the team this operation targets.
    
    Returns:
        Ordered collection produced by this routine.
    """
    direction = _first_legal_direction(engine, team_id)
    return [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.MOVE,
                payload={"direction": direction},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "torpedo"},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]


def _valid_proposals_with_engineer_track(
    engine: GameEngine,
    team_id: str,
    *,
    direction: str,
    track: str,
    captain_messages: list[Message] | None = None,
) -> list[RoleProposal]:
    """Validate that valid proposals with engineer track.
    
    Args:
        engine: Game engine instance that owns mutable game state.
        team_id: Identifier of the team this operation targets.
        direction: Cardinal direction used for movement or panel selection.
        track: Track used by this routine.
        captain_messages: Collection of captain messages values.
    
    Returns:
        Ordered collection produced by this routine.
    """
    return [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.MOVE,
                payload={"direction": direction},
            ),
            outgoing_messages=captain_messages or [],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": track},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]


def test_arbiter_uses_captain_tiebreak() -> None:
    """Validate that arbiter uses captain tiebreak.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=3)
    team_id = engine.active_team_id
    arbiter = Arbiter()

    captain_actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.CHARGE_SYSTEM,
            payload={"system": "torpedo"},
        ),
    ]

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_base_proposals(),
        captain_agent=_CaptainStub(actions=captain_actions),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    assert decision.resolution_source == "captain_tiebreak"
    assert any(action.role == Role.CAPTAIN for action in decision.actions)


def test_arbiter_falls_back_when_tiebreak_invalid() -> None:
    """Validate that arbiter falls back when tiebreak invalid.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=4)
    team_id = engine.active_team_id
    arbiter = Arbiter()

    bad_actions = [ActionSpec(role=Role.CAPTAIN, action_type=ActionType.NOOP, payload={})]
    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_base_proposals(),
        captain_agent=_CaptainStub(actions=bad_actions),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    assert decision.resolution_source == "fallback"
    assert any(action.action_type in {ActionType.MOVE, ActionType.SURFACE} for action in decision.actions)


def test_arbiter_fallback_tracks_enemy_with_radio_operator() -> None:
    """Validate that arbiter fallback tracks enemy with radio operator.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=41)
    team_id = engine.active_team_id
    arbiter = Arbiter()

    bad_actions = [ActionSpec(role=Role.CAPTAIN, action_type=ActionType.NOOP, payload={})]
    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_base_proposals(),
        captain_agent=_CaptainStub(actions=bad_actions),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    radio = next(action for action in decision.actions if action.role == Role.RADIO_OPERATOR)
    assert decision.resolution_source == "fallback"
    assert radio.action_type == ActionType.TRACK_ENEMY
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_sanitizes_full_first_mate_charge_before_validation() -> None:
    """Validate that arbiter sanitizes full first mate charge before validation.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`,
        `_first_legal_direction` to keep validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=42)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.systems["sonar"] = 2
    direction = _first_legal_direction(engine, team_id)
    proposals = [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.MOVE,
                payload={"direction": direction},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(
                role=Role.FIRST_MATE,
                action_type=ActionType.CHARGE_SYSTEM,
                payload={"system": "sonar"},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "torpedo"},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    first_mate = next(action for action in decision.actions if action.role == Role.FIRST_MATE)
    assert first_mate.action_type != ActionType.CHARGE_SYSTEM or first_mate.payload.get("system") != "sonar"
    assert decision.resolution_source != "fallback"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_promotes_radio_tracking_when_first_mate_uses_sonar() -> None:
    """Validate that arbiter promotes radio tracking when first mate uses sonar.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`,
        `_first_legal_direction` to keep validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=43)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.systems["sonar"] = 2
    direction = _first_legal_direction(engine, team_id)
    proposals = [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.MOVE,
                payload={"direction": direction},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.USE_SONAR, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "torpedo"},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    radio = next(action for action in decision.actions if action.role == Role.RADIO_OPERATOR)
    assert radio.action_type == ActionType.TRACK_ENEMY
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_promotes_first_mate_from_noop_to_active_action() -> None:
    """Validate that arbiter promotes first mate from noop to active action.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=8)
    team_id = engine.active_team_id
    arbiter = Arbiter()

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    first_mate_actions = [action for action in decision.actions if action.role == Role.FIRST_MATE]
    assert first_mate_actions
    assert first_mate_actions[0].action_type != ActionType.NOOP
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_promotes_captain_to_use_torpedo_when_ready() -> None:
    """Validate that arbiter promotes captain to use torpedo when ready.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=9)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.systems["torpedo"] = 3
    team.enemy_hypotheses = {Position(x=min(team.position.x + 1, 5), y=team.position.y)}

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    assert any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
        for action in decision.actions
    )
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_fires_torpedo_without_delay_when_enemy_uncertainty_is_tight() -> None:
    """Validate that arbiter fires torpedo without delay when enemy uncertainty is tight.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=30)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.systems["torpedo"] = 3
    team.enemy_hypotheses = {
        Position(x=min(team.position.x + 1, 5), y=team.position.y),
        Position(x=team.position.x, y=min(team.position.y + 1, 5)),
        Position(x=min(team.position.x + 2, 5), y=team.position.y),
        Position(x=team.position.x, y=min(team.position.y + 2, 5)),
        Position(x=max(team.position.x - 1, 0), y=team.position.y),
        Position(x=team.position.x, y=max(team.position.y - 1, 0)),
    }

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    assert any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
        for action in decision.actions
    )
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_torpedo_target_prefers_splash_band_over_single_direct_cell() -> None:
    """Validate that arbiter torpedo target prefers splash band over single direct cell.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `Position` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(8, 8, []), seed=37)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=1, y=3)
    team.trail = [team.position]
    team.systems["torpedo"] = 3
    team.systems["mine"] = 0
    team.systems["silence"] = 0
    team.enemy_hypotheses = {
        Position(x=4, y=2),
        Position(x=4, y=4),
        Position(x=5, y=3),
    }

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_proposals_with_engineer_track(
            engine,
            team_id,
            direction="E",
            track="torpedo",
        ),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    torpedo_action = next(
        action
        for action in decision.actions
        if action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
    )
    assert torpedo_action.payload["target_x"] == 5
    assert torpedo_action.payload["target_y"] == 3
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_prefers_intel_charging_when_enemy_uncertainty_high() -> None:
    """Validate that arbiter prefers intel charging when enemy uncertainty high.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `resolve_turn` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=19)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.systems["torpedo"] = 3
    team.systems["drone"] = 0
    team.systems["sonar"] = 0
    # Keep uncertainty wide so long-horizon play should prioritize intel collection.
    team.enemy_hypotheses = {
        Position(x=x, y=y)
        for x in range(engine.state.game_map.width)
        for y in range(engine.state.game_map.height)
    }

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    first_mate = next(action for action in decision.actions if action.role == Role.FIRST_MATE)
    assert first_mate.action_type == ActionType.CHARGE_SYSTEM
    assert first_mate.payload["system"] in {"drone", "sonar"}
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_prefers_torpedo_charge_when_enemy_uncertainty_low() -> None:
    """Validate that arbiter prefers torpedo charge when enemy uncertainty low.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `resolve_turn` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=20)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.systems["torpedo"] = 2
    team.systems["drone"] = 0
    team.systems["sonar"] = 0
    team.enemy_hypotheses = {Position(x=min(team.position.x + 1, 5), y=team.position.y)}

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    first_mate = next(action for action in decision.actions if action.role == Role.FIRST_MATE)
    assert first_mate.action_type == ActionType.CHARGE_SYSTEM
    assert first_mate.payload["system"] == "torpedo"
    assert any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
        for action in decision.actions
    )
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_can_hold_torpedo_when_uncertainty_is_very_high() -> None:
    """Validate that arbiter can hold torpedo when uncertainty is very high.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `resolve_turn` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=21)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.systems["torpedo"] = 3
    team.systems["mine"] = 0
    team.systems["silence"] = 0
    team.enemy_hypotheses = {
        Position(x=x, y=y)
        for x in range(engine.state.game_map.width)
        for y in range(engine.state.game_map.height)
    }

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    assert not any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
        for action in decision.actions
    )
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_does_not_hold_torpedo_too_long() -> None:
    """Validate that arbiter does not hold torpedo too long.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `resolve_turn` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=22)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    engine.state.turn_index = 20
    team.systems["torpedo"] = 3
    team.systems["mine"] = 0
    team.systems["silence"] = 0
    team.enemy_hypotheses = {
        Position(x=min(team.position.x + 1, 5), y=team.position.y),
        Position(x=team.position.x, y=min(team.position.y + 1, 5)),
        Position(x=min(team.position.x + 2, 5), y=team.position.y),
        Position(x=team.position.x, y=min(team.position.y + 2, 5)),
        Position(x=max(team.position.x - 1, 0), y=team.position.y),
        Position(x=team.position.x, y=max(team.position.y - 1, 0)),
        Position(x=min(team.position.x + 1, 5), y=min(team.position.y + 1, 5)),
        Position(x=max(team.position.x - 1, 0), y=max(team.position.y - 1, 0)),
        Position(x=min(team.position.x + 2, 5), y=min(team.position.y + 1, 5)),
        Position(x=min(team.position.x + 1, 5), y=min(team.position.y + 2, 5)),
    }

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    assert any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
        for action in decision.actions
    )
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def _setup_recent_torpedo_medium_uncertainty(engine: GameEngine, team_id: str) -> None:
    """Validate that setup recent torpedo medium uncertainty.
    
    Args:
        engine: Game engine instance that owns mutable game state.
        team_id: Identifier of the team this operation targets.
    
    Notes:
        Important flow: this routine coordinates `Position` to keep validation, transformation,
        and state updates aligned.
    """
    team = engine.state.teams[team_id]
    team.position = Position(x=2, y=3)
    team.trail = [team.position]
    team.systems["torpedo"] = 3
    team.systems["mine"] = 0
    team.systems["silence"] = 0
    team.enemy_surface_sector = None
    engine.state.turn_index = 10
    team.intel = [{"type": "torpedo", "turn": 9}]
    team.enemy_hypotheses = {
        Position(x=7, y=0),
        Position(x=7, y=2),
        Position(x=7, y=4),
        Position(x=7, y=6),
        Position(x=5, y=0),
        Position(x=5, y=6),
        Position(x=4, y=1),
        Position(x=4, y=5),
    }


def test_arbiter_fires_torpedo_with_medium_uncertainty_without_ambush_setup() -> None:
    """Validate that arbiter now fires torpedo earlier under medium uncertainty.
    """
    engine = GameEngine(game_map=GameMap.from_config(8, 8, []), seed=25)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    _setup_recent_torpedo_medium_uncertainty(engine, team_id)
    team.mines = set()

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    assert any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
        for action in decision.actions
    )
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_can_fire_torpedo_as_lure_when_mines_cover_pursuit_corridor() -> None:
    """Validate that arbiter can fire torpedo as lure when mines cover pursuit corridor.
    """
    engine = GameEngine(game_map=GameMap.from_config(8, 8, []), seed=26)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    _setup_recent_torpedo_medium_uncertainty(engine, team_id)
    team.mines = {Position(x=3, y=3), Position(x=4, y=3)}

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    assert any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
        for action in decision.actions
    )
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_prefers_mine_deployment_when_uncertainty_is_medium() -> None:
    """Validate that arbiter prefers mine deployment when uncertainty is medium.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `Position` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(8, 8, []), seed=33)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=3)
    team.trail = [team.position]
    team.systems["torpedo"] = 3
    team.systems["mine"] = 2
    team.systems["silence"] = 0
    engine.state.turn_index = 10
    team.intel = [{"type": "torpedo", "turn": 8}]
    team.enemy_hypotheses = {
        Position(x=7, y=0),
        Position(x=7, y=2),
        Position(x=7, y=4),
        Position(x=7, y=6),
        Position(x=5, y=0),
        Position(x=5, y=6),
        Position(x=4, y=1),
        Position(x=4, y=5),
    }
    team.mines = set()

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    assert any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.USE_MINE
        for action in decision.actions
    )
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_mine_target_prefers_adjacent_splash_cluster() -> None:
    """Validate that arbiter mine target prefers adjacent splash cluster.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `Position` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(8, 8, []), seed=38)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["torpedo"] = 0
    team.systems["mine"] = 2
    team.systems["silence"] = 0
    team.enemy_hypotheses = {
        Position(x=4, y=1),
        Position(x=4, y=3),
        Position(x=5, y=2),
    }
    team.mines = set()

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_proposals_with_engineer_track(
            engine,
            team_id,
            direction="E",
            track="torpedo",
        ),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    mine_action = next(
        action
        for action in decision.actions
        if action.role == Role.CAPTAIN and action.action_type == ActionType.USE_MINE
    )
    assert mine_action.payload["target_x"] == 4
    assert mine_action.payload["target_y"] == 2
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_still_prefers_torpedo_when_enemy_position_is_very_tight() -> None:
    """Validate that arbiter still prefers torpedo when enemy position is very tight.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `Position` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=34)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=1, y=1)
    team.trail = [team.position]
    team.systems["torpedo"] = 3
    team.systems["mine"] = 2
    team.enemy_hypotheses = {
        Position(x=4, y=1),
        Position(x=4, y=2),
    }
    team.mines = set()

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    assert any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
        for action in decision.actions
    )
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_first_mate_can_hold_intel_tools_to_finish_strike_charge() -> None:
    """Validate that arbiter first mate can hold intel tools to finish strike charge.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `resolve_turn` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=23)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.systems["torpedo"] = 2
    team.systems["drone"] = 3
    team.systems["sonar"] = 2
    team.systems["mine"] = 0
    team.systems["silence"] = 0
    team.enemy_hypotheses = {
        Position(x=min(team.position.x + 1, 5), y=team.position.y),
        Position(x=team.position.x, y=min(team.position.y + 1, 5)),
        Position(x=min(team.position.x + 1, 5), y=min(team.position.y + 1, 5)),
    }

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=_valid_minimal_proposals(engine, team_id),
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    first_mate = next(action for action in decision.actions if action.role == Role.FIRST_MATE)
    assert first_mate.action_type == ActionType.CHARGE_SYSTEM
    assert first_mate.payload["system"] == "torpedo"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_adjusts_engineer_track_to_avoid_breaking_captain_priority_system() -> None:
    """Validate that arbiter adjusts engineer track to avoid breaking captain priority system.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `Position` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=24)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.engineer_panels["W"] = {"W.top_torpedo"}
    team.engineer_panels["E"] = set()

    proposals = _valid_proposals_with_engineer_track(
        engine,
        team_id,
        direction="E",
        track="torpedo",
        captain_messages=[
            Message(
                to_role=Role.ENGINEER,
                kind="priority_plan",
                content="Need torpedo soon.",
            )
        ],
    )
    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    engineer = next(action for action in decision.actions if action.role == Role.ENGINEER)
    assert engineer.action_type == ActionType.MARK_BREAKDOWN
    assert engineer.payload.get("track") != "torpedo"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_rejects_same_turn_sonar_activation_if_engineer_mark_blocks_it() -> None:
    """Validate that arbiter rejects same turn sonar activation if engineer mark blocks it.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `Position` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=27)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["sonar"] = 2
    team.engineer_panels["W"] = {"W.top_sonar"}

    proposals = [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.USE_SONAR, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "sonar"},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    first_mate = next(action for action in decision.actions if action.role == Role.FIRST_MATE)
    engineer = next(action for action in decision.actions if action.role == Role.ENGINEER)
    if first_mate.action_type == ActionType.USE_SONAR:
        assert engineer.payload.get("track") != "sonar"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid
    engine.apply_team_turn(team_id, decision.actions)


def test_arbiter_follows_engineer_priority_repair_direction_hint() -> None:
    """Validate that arbiter follows engineer priority repair direction hint.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `Position` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=28)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    # One-mark auto-repair urgency: blue group misses only E.top_sonar.
    team.engineer_panels["N"] = {
        "N.top_mine",
        "N.top_torpedo",
        "N.top_sonar",
    }

    proposals = [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "torpedo"},
            ),
            outgoing_messages=[
                Message(
                    to_role=Role.CAPTAIN,
                    kind="engineer_priority_repair_hint",
                    content="Priority systems at risk. Recommend MOVE N to trigger priority auto-repair.",
                )
            ],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    captain = next(action for action in decision.actions if action.role == Role.CAPTAIN)
    assert captain.action_type == ActionType.MOVE
    assert captain.payload.get("direction") == "N"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_ignores_engineer_direction_hint_when_illegal() -> None:
    """Validate that arbiter ignores engineer direction hint when illegal.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `Position` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=29)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=0, y=0)
    team.trail = [team.position]

    proposals = [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "E"}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "torpedo"},
            ),
            outgoing_messages=[
                Message(
                    to_role=Role.CAPTAIN,
                    kind="engineer_priority_repair_hint",
                    content="Priority systems at risk. Recommend MOVE W.",
                )
            ],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    captain = next(action for action in decision.actions if action.role == Role.CAPTAIN)
    assert captain.action_type == ActionType.MOVE
    assert captain.payload.get("direction") == "E"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_biases_navigation_toward_better_strike_setup() -> None:
    """Validate that arbiter can retarget move toward better strike setup lanes."""
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=33)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["torpedo"] = 2
    team.systems["mine"] = 2
    team.enemy_hypotheses = {
        Position(x=5, y=1),
        Position(x=5, y=2),
        Position(x=4, y=2),
        Position(x=5, y=3),
    }

    proposals = _valid_proposals_with_engineer_track(
        engine,
        team_id,
        direction="W",
        track="torpedo",
    )
    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    captain = next(
        action
        for action in decision.actions
        if action.role == Role.CAPTAIN and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
    )
    assert captain.action_type == ActionType.MOVE
    assert captain.payload.get("direction") == "E"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_keeps_navigation_when_tracking_signal_is_too_broad() -> None:
    """Validate that arbiter keeps route when tracker confidence is low."""
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=34)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.enemy_hypotheses = {Position(x=x, y=y) for y in range(6) for x in range(6)}

    proposals = _valid_proposals_with_engineer_track(
        engine,
        team_id,
        direction="W",
        track="torpedo",
    )
    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    captain = next(
        action
        for action in decision.actions
        if action.role == Role.CAPTAIN and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
    )
    assert captain.action_type == ActionType.MOVE
    assert captain.payload.get("direction") == "W"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_prioritizes_enemy_bias_over_nonurgent_engineer_hint() -> None:
    """Validate that enemy bias wins when engineer hints are not urgent."""
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=35)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["torpedo"] = 2
    team.systems["mine"] = 2
    team.enemy_hypotheses = {
        Position(x=5, y=1),
        Position(x=5, y=2),
        Position(x=4, y=2),
        Position(x=5, y=3),
    }

    proposals = [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "W"}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "torpedo"},
            ),
            outgoing_messages=[
                Message(
                    to_role=Role.CAPTAIN,
                    kind="engineer_priority_repair_hint",
                    content="Priority systems at risk. Recommend MOVE N.",
                )
            ],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]
    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    captain = next(
        action
        for action in decision.actions
        if action.role == Role.CAPTAIN and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
    )
    assert captain.action_type == ActionType.MOVE
    assert captain.payload.get("direction") == "E"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_prioritizes_engineer_hint_over_enemy_bias_when_system_fix_is_urgent() -> None:
    """Validate that urgent blocked-system repair keeps engineer hint priority."""
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=36)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["torpedo"] = 2
    team.systems["mine"] = 2
    team.engineer_blocked_systems = {"torpedo"}
    team.enemy_hypotheses = {
        Position(x=5, y=1),
        Position(x=5, y=2),
        Position(x=4, y=2),
        Position(x=5, y=3),
    }

    proposals = [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "W"}),
            outgoing_messages=[
                Message(
                    to_role=Role.FIRST_MATE,
                    kind="charge_priority",
                    content="Urgent: keep torpedo online.",
                )
            ],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "torpedo"},
            ),
            outgoing_messages=[
                Message(
                    to_role=Role.CAPTAIN,
                    kind="engineer_priority_repair_hint",
                    content="Priority systems at risk. Recommend MOVE N.",
                )
            ],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]
    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    captain = next(
        action
        for action in decision.actions
        if action.role == Role.CAPTAIN and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
    )
    assert captain.action_type == ActionType.MOVE
    assert captain.payload.get("direction") == "N"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_prioritizes_engineer_hint_over_enemy_bias_to_avoid_hull_damage() -> None:
    """Validate that hull-damage avoidance keeps engineer hint priority."""
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=37)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.engineer_panels["W"] = {
        "W.top_torpedo",
        "W.top_mine",
        "W.top_sonar",
        "W.lower_radiation_left",
    }
    team.systems["torpedo"] = 2
    team.systems["mine"] = 2
    team.enemy_hypotheses = {
        Position(x=5, y=1),
        Position(x=5, y=2),
        Position(x=4, y=2),
        Position(x=5, y=3),
    }

    proposals = [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "W"}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "radiation"},
            ),
            outgoing_messages=[
                Message(
                    to_role=Role.CAPTAIN,
                    kind="engineer_priority_repair_hint",
                    content="Risk is rising. Recommend MOVE N.",
                )
            ],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]
    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    captain = next(
        action
        for action in decision.actions
        if action.role == Role.CAPTAIN and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
    )
    assert captain.action_type == ActionType.MOVE
    assert captain.payload.get("direction") == "N"
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_prefers_surface_over_non_winning_engineer_self_damage() -> None:
    """Validate that arbiter prefers surface over non winning engineer self damage.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `Arbiter`, `Position` to keep
        validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=31)
    team_id = engine.active_team_id
    team = engine.state.teams[team_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.engineer_panels["N"] = {
        "N.top_mine",
        "N.top_torpedo",
        "N.top_sonar",
        "N.lower_mine",
    }

    proposals = [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "radiation"},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    captain = next(action for action in decision.actions if action.role == Role.CAPTAIN)
    engineer = next(action for action in decision.actions if action.role == Role.ENGINEER)
    assert captain.action_type == ActionType.SURFACE
    assert engineer.action_type == ActionType.NOOP
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid


def test_arbiter_keeps_self_damage_line_if_it_is_immediate_win() -> None:
    """Validate that arbiter keeps self damage line if it is immediate win.
    
    Notes:
        Important flow: this routine coordinates `GameEngine`, `opposing_team_id`, `Arbiter` to
        keep validation, transformation, and state updates aligned.
    """
    engine = GameEngine(game_map=GameMap.from_config(6, 6, []), seed=32)
    team_id = engine.active_team_id
    enemy_id = engine.state.opposing_team_id(team_id)
    team = engine.state.teams[team_id]
    enemy = engine.state.teams[enemy_id]
    arbiter = Arbiter()

    team.position = Position(x=2, y=2)
    team.trail = [team.position]
    team.systems["torpedo"] = 3
    team.engineer_panels["N"] = {
        "N.top_mine",
        "N.top_torpedo",
        "N.top_sonar",
        "N.lower_mine",
    }
    enemy.position = Position(x=3, y=2)
    enemy.health = 2
    team.enemy_hypotheses = {enemy.position}

    proposals = [
        RoleProposal(
            role=Role.CAPTAIN,
            action=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.MOVE, payload={"direction": "N"}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.FIRST_MATE,
            action=ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.ENGINEER,
            action=ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": "radiation"},
            ),
            outgoing_messages=[],
        ),
        RoleProposal(
            role=Role.RADIO_OPERATOR,
            action=ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={}),
            outgoing_messages=[],
        ),
    ]

    decision = arbiter.resolve_turn(
        game_state=engine.state,
        team_id=team_id,
        proposals=proposals,
        captain_agent=_CaptainStub(actions=[]),  # type: ignore[arg-type]
        legal_hints=legal_hints_for_team(engine.state, team_id),
    )

    captain_navigation = next(
        action
        for action in decision.actions
        if action.role == Role.CAPTAIN and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
    )
    assert captain_navigation.action_type == ActionType.MOVE
    assert any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
        for action in decision.actions
    )
    assert validate_turn_actions(engine.state, team_id, decision.actions).valid

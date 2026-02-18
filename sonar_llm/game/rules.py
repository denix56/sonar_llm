"""Application logic for sonar_llm.game.rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sonar_llm.game.state import (
    ENGINEER_AUTO_REPAIR_GROUPS,
    ENGINEER_BLOCKED_THRESHOLD,
    ENGINEER_DIRECTIONS,
    ENGINEER_NODE_TRACK,
    ENGINEER_PANEL_NODES_BY_DIRECTION,
    ENGINEER_RADIATION_NODE_IDS,
    ENGINEER_RADIATION_TRACK,
    ENGINEER_TRACKS,
    ENGINEER_TRACK_NODE_IDS_BY_DIRECTION,
    ENGINEER_TRACK_TO_SYSTEMS,
    ENGINEER_TRACK_TOTAL_NODE_COUNTS,
    ENGINEER_TRACKS_BY_DIRECTION,
    SYSTEM_THRESHOLDS,
)
from sonar_llm.types import ActionSpec, ActionType, Position, Role, ValidationResult


DIRECTION_DELTAS: dict[str, tuple[int, int]] = {
    "N": (0, -1),
    "S": (0, 1),
    "E": (1, 0),
    "W": (-1, 0),
}


TACTICAL_ACTIONS = {
    ActionType.USE_TORPEDO,
    ActionType.USE_SONAR,
    ActionType.USE_DRONE,
}

SYSTEM_ACTIVATION_ACTIONS = {
    ActionType.USE_MINE,
    ActionType.USE_SILENCE,
    ActionType.USE_TORPEDO,
    ActionType.USE_SONAR,
    ActionType.USE_DRONE,
}

CAPTAIN_SPECIAL_ACTIONS = {
    ActionType.USE_MINE,
    ActionType.USE_SILENCE,
}


@dataclass(frozen=True)
class RuleCheckContext:
    """Represent rule check context.
    
    Attributes:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
    """
    game_state: Any
    team_id: str

    @property
    def team(self) -> Any:
        """Handle team.
        
        Returns:
            Computed value produced by the routine.
        """
        return self.game_state.teams[self.team_id]

    @property
    def enemy(self) -> Any:
        """Handle enemy.
        
        Returns:
            Computed value produced by the routine.
        """
        enemy_id = self.game_state.opposing_team_id(self.team_id)
        return self.game_state.teams[enemy_id]


def compute_next_position(current: Position, direction: str) -> Position:
    """Compute next position.
    
    Args:
        current: Current value before applying the operation.
        direction: Cardinal direction used for movement or panel selection.
    
    Returns:
        Computed value produced by the routine.
    """
    dx, dy = DIRECTION_DELTAS[direction]
    return Position(x=current.x + dx, y=current.y + dy)


def _engineer_tracks_for_direction(direction: str) -> tuple[str, ...]:
    """Handle engineer tracks for direction.
    
    Args:
        direction: Cardinal direction used for movement or panel selection.
    
    Returns:
        Tuple with structured values produced by this routine.
    """
    return ENGINEER_TRACKS_BY_DIRECTION.get(direction, ())


def _engineer_nodes_for_direction(direction: str) -> tuple[str, ...]:
    """Handle engineer nodes for direction.
    
    Args:
        direction: Cardinal direction used for movement or panel selection.
    
    Returns:
        Tuple with structured values produced by this routine.
    """
    return ENGINEER_PANEL_NODES_BY_DIRECTION.get(direction, ())


def _engineer_track_node_ids_for_direction(direction: str, track: str) -> tuple[str, ...]:
    """Handle engineer track node identifiers for direction.
    
    Args:
        direction: Cardinal direction used for movement or panel selection.
        track: Track used by this routine.
    
    Returns:
        Tuple with structured values produced by this routine.
    """
    return ENGINEER_TRACK_NODE_IDS_BY_DIRECTION.get(direction, {}).get(track, ())


def _captain_silence_distance(actions: list[ActionSpec]) -> int | None:
    """Handle captain silence distance.
    
    Args:
        actions: Actions involved in this operation.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `int`, `get` to keep validation,
        transformation, and state updates aligned.
    """
    for action in actions:
        if action.role != Role.CAPTAIN or action.action_type != ActionType.USE_SILENCE:
            continue
        try:
            return int(action.payload.get("distance"))
        except (TypeError, ValueError):
            return None
    return None


def _effective_system_charge(
    *,
    team: Any,
    actions: list[ActionSpec],
    system: str,
) -> int:
    """Return effective same-turn system charge, including first-mate charging.

    Args:
        team: Team state object for the acting team.
        actions: Actions involved in this operation.
        system: System name to evaluate.

    Returns:
        Effective charge level after applying at most one same-turn charge action.
    """
    value = int(team.systems.get(system, 0))
    charging_now = any(
        action.role == Role.FIRST_MATE
        and action.action_type == ActionType.CHARGE_SYSTEM
        and str(action.payload.get("system", "")).lower() == system
        for action in actions
    )
    if charging_now:
        value += 1
    return value


def validate_turn_actions(
    game_state: Any, team_id: str, actions: list[ActionSpec]
) -> ValidationResult:
    """Validate a candidate turn before the engine mutates state.

    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Candidate role actions for one turn.

    Returns:
        ValidationResult with `valid=False` and accumulated errors when any rule
        is violated.

    Notes:
        Important flow: enforce per-role action cardinality, captain activation
        limits, and surface-turn constraints, then run detailed action validators
        plus engineer/self-damage safety checks.
    """
    errors: list[str] = []
    context = RuleCheckContext(game_state=game_state, team_id=team_id)

    captain_actions = [
        a
        for a in actions
        if a.role == Role.CAPTAIN and a.action_type in {ActionType.MOVE, ActionType.SURFACE}
    ]
    if len(captain_actions) != 1:
        errors.append("Exactly one captain navigation action (move or surface) is required.")

    first_mate_non_noop = [
        a
        for a in actions
        if a.role == Role.FIRST_MATE and a.action_type not in {ActionType.NOOP}
    ]
    if len(first_mate_non_noop) > 1:
        errors.append("First mate may only perform one non-noop action per turn.")

    captain_special_non_noop = [
        a for a in actions if a.role == Role.CAPTAIN and a.action_type in CAPTAIN_SPECIAL_ACTIONS
    ]
    if len(captain_special_non_noop) > 1:
        errors.append("Captain may only perform one captain activation action (use_mine or use_silence) per turn.")

    trigger_mine_actions = [
        a for a in actions if a.role == Role.CAPTAIN and a.action_type == ActionType.TRIGGER_MINE
    ]
    if len(trigger_mine_actions) > 1:
        errors.append("Captain may only issue one TRIGGER_MINE action per turn.")

    tactical_count = len([a for a in actions if a.action_type in TACTICAL_ACTIONS])
    if tactical_count > 1:
        errors.append("At most one tactical action is allowed per turn.")

    activation_count = len([a for a in actions if a.action_type in SYSTEM_ACTIVATION_ACTIONS])
    if activation_count > 1:
        errors.append(
            "At most one system activation is allowed per turn "
            "(use_torpedo/use_sonar/use_drone/use_mine/use_silence)."
        )

    surface_turn = any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.SURFACE
        for action in actions
    )
    if surface_turn and any(action.action_type in SYSTEM_ACTIVATION_ACTIONS for action in actions):
        errors.append(
            "System activation is not allowed on a SURFACE turn "
            "(use_torpedo/use_sonar/use_drone/use_mine/use_silence)."
        )

    for action in actions:
        errors.extend(_validate_single_action(context, action, actions=actions))

    errors.extend(_validate_engineer_action_requirements(context=context, actions=actions))
    errors.extend(_validate_activation_post_engineer_blocking(context=context, actions=actions))
    errors.extend(_validate_silence_path(context=context, actions=actions))
    errors.extend(_validate_self_damage_discipline(context=context, actions=actions))

    return ValidationResult(valid=not errors, errors=errors)


def _validate_single_action(
    context: RuleCheckContext,
    action: ActionSpec,
    *,
    actions: list[ActionSpec],
) -> list[str]:
    """Validate single action.
    
    Args:
        context: Context used by this routine.
        action: Action payload for the current operation.
        actions: Actions involved in this operation.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `append`, `get`, `upper` to keep validation,
        transformation, and state updates aligned.
    """
    errors: list[str] = []
    team = context.team
    game_map = context.game_state.game_map

    if action.action_type == ActionType.NOOP:
        return errors

    if action.action_type == ActionType.TRACK_ENEMY:
        if action.role != Role.RADIO_OPERATOR:
            errors.append("Only radio_operator can issue TRACK_ENEMY.")
            return errors
        sector = action.payload.get("sector")
        if sector is not None:
            try:
                sector_int = int(sector)
            except (TypeError, ValueError):
                errors.append("TRACK_ENEMY payload.sector must be an integer in {1,2,3,4}.")
                return errors
            if sector_int not in {1, 2, 3, 4}:
                errors.append("TRACK_ENEMY payload.sector must be in {1,2,3,4}.")
        return errors

    if action.action_type == ActionType.MOVE:
        if action.role != Role.CAPTAIN:
            errors.append("Only captain can issue MOVE.")
            return errors
        direction = str(action.payload.get("direction", "")).upper()
        if direction not in DIRECTION_DELTAS:
            errors.append("MOVE requires direction in {N,S,E,W}.")
            return errors
        candidate = compute_next_position(team.position, direction)
        if not game_map.in_bounds(candidate):
            errors.append(f"Illegal move {direction}: out of bounds.")
        if game_map.blocked(candidate):
            errors.append(f"Illegal move {direction}: island collision.")
        if candidate in team.trail:
            errors.append(f"Illegal move {direction}: revisits trail position.")
        if candidate in team.mines:
            errors.append(f"Illegal move {direction}: cannot move onto own mine.")
        panel_marks = team.engineer_panels.get(direction, set())
        if len(panel_marks) >= len(_engineer_nodes_for_direction(direction)):
            errors.append(f"Illegal move {direction}: engineer panel is full.")
        return errors

    if action.action_type == ActionType.SURFACE:
        if action.role != Role.CAPTAIN:
            errors.append("Only captain can issue SURFACE.")
        return errors

    if action.action_type == ActionType.MARK_BREAKDOWN:
        if action.role != Role.ENGINEER:
            errors.append("Only engineer can issue MARK_BREAKDOWN.")
            return errors
        track = str(action.payload.get("track", "")).lower()
        if track not in ENGINEER_TRACKS:
            allowed_text = ",".join(ENGINEER_TRACKS)
            errors.append(
                f"MARK_BREAKDOWN requires payload.track in {{{allowed_text}}}."
            )
        return errors

    if action.action_type == ActionType.USE_MINE:
        if action.role != Role.CAPTAIN:
            errors.append("Only captain can issue USE_MINE.")
            return errors
        if "mine" in team.engineer_blocked_systems:
            errors.append("Mine system is blocked by engineer breakdown.")
            return errors
        if _effective_system_charge(team=team, actions=actions, system="mine") < SYSTEM_THRESHOLDS["mine"]:
            errors.append("Mine not charged.")
            return errors
        target_x = action.payload.get("target_x")
        target_y = action.payload.get("target_y")
        try:
            target = Position(x=int(target_x), y=int(target_y))
        except (TypeError, ValueError):
            errors.append("USE_MINE requires integer target_x and target_y.")
            return errors
        if not game_map.in_bounds(target):
            errors.append("Mine target out of bounds.")
            return errors
        if game_map.blocked(target):
            errors.append("Mine target cannot be an island.")
            return errors
        mine_reference = _mine_reference_position(context=context, actions=actions)
        distance = abs(target.x - mine_reference.x) + abs(target.y - mine_reference.y)
        if distance != 1:
            errors.append("Mine target must be adjacent to current position after MOVE (or current position on SURFACE).")
            return errors
        if target in team.trail:
            errors.append("Mine target cannot be on your trail.")
            return errors
        if target in team.mines:
            errors.append("Mine already present at target.")
            return errors
        return errors

    if action.action_type == ActionType.TRIGGER_MINE:
        if action.role != Role.CAPTAIN:
            errors.append("Only captain can issue TRIGGER_MINE.")
            return errors
        if "mine" in team.engineer_blocked_systems:
            errors.append("Mine system is blocked by engineer breakdown.")
            return errors
        target_x = action.payload.get("target_x")
        target_y = action.payload.get("target_y")
        try:
            target = Position(x=int(target_x), y=int(target_y))
        except (TypeError, ValueError):
            errors.append("TRIGGER_MINE requires integer target_x and target_y.")
            return errors
        if target not in team.mines:
            errors.append("TRIGGER_MINE target must match one of your placed mines.")
        return errors

    if action.action_type == ActionType.USE_SILENCE:
        if action.role != Role.CAPTAIN:
            errors.append("Only captain can issue USE_SILENCE.")
            return errors
        if "silence" in team.engineer_blocked_systems:
            errors.append("Silence system is blocked by engineer breakdown.")
            return errors
        if _effective_system_charge(team=team, actions=actions, system="silence") < SYSTEM_THRESHOLDS["silence"]:
            errors.append("Silence not charged.")
            return errors
        direction = str(action.payload.get("direction", "")).upper()
        if direction not in DIRECTION_DELTAS:
            errors.append("USE_SILENCE requires direction in {N,S,E,W}.")
            return errors
        distance_raw = action.payload.get("distance")
        try:
            distance = int(distance_raw)
        except (TypeError, ValueError):
            errors.append("USE_SILENCE requires integer distance in [0,4].")
            return errors
        if distance < 0 or distance > 4:
            errors.append("USE_SILENCE distance must be between 0 and 4.")
        return errors

    if action.action_type == ActionType.CHARGE_SYSTEM:
        if action.role != Role.FIRST_MATE:
            errors.append("Only first_mate can issue CHARGE_SYSTEM.")
            return errors
        system = str(action.payload.get("system", "")).lower()
        if system not in SYSTEM_THRESHOLDS:
            errors.append(f"Unknown system '{system}' for CHARGE_SYSTEM.")
            return errors
        if team.systems[system] >= SYSTEM_THRESHOLDS[system]:
            errors.append(f"System '{system}' is already fully charged.")
        return errors

    if action.action_type == ActionType.USE_TORPEDO:
        if action.role != Role.CAPTAIN:
            errors.append("Only captain can issue USE_TORPEDO.")
            return errors
        if "torpedo" in team.engineer_blocked_systems:
            errors.append("Torpedo system is blocked by engineer breakdown.")
            return errors
        if _effective_system_charge(team=team, actions=actions, system="torpedo") < SYSTEM_THRESHOLDS["torpedo"]:
            errors.append("Torpedo not charged.")
            return errors
        target = Position(
            x=int(action.payload.get("target_x", -1)),
            y=int(action.payload.get("target_y", -1)),
        )
        if not game_map.in_bounds(target):
            errors.append("Torpedo target out of bounds.")
            return errors
        distance = abs(target.x - team.position.x) + abs(target.y - team.position.y)
        if distance > 4:
            errors.append("Torpedo target is out of range (>4).")
        return errors

    if action.action_type == ActionType.USE_SONAR:
        if action.role != Role.FIRST_MATE:
            errors.append("Only first_mate can issue USE_SONAR.")
            return errors
        if "sonar" in team.engineer_blocked_systems:
            errors.append("Sonar system is blocked by engineer breakdown.")
            return errors
        if _effective_system_charge(team=team, actions=actions, system="sonar") < SYSTEM_THRESHOLDS["sonar"]:
            errors.append("Sonar not charged.")
        return errors

    if action.action_type == ActionType.USE_DRONE:
        if action.role != Role.FIRST_MATE:
            errors.append("Only first_mate can issue USE_DRONE.")
            return errors
        if "drone" in team.engineer_blocked_systems:
            errors.append("Drone system is blocked by engineer breakdown.")
            return errors
        if _effective_system_charge(team=team, actions=actions, system="drone") < SYSTEM_THRESHOLDS["drone"]:
            errors.append("Drone not charged.")
            return errors
        sector = action.payload.get("sector")
        try:
            requested_sector = int(sector)
        except (TypeError, ValueError):
            errors.append("USE_DRONE requires payload.sector in {1,2,3,4}.")
            return errors
        if requested_sector not in {1, 2, 3, 4}:
            errors.append("USE_DRONE payload.sector must be in {1,2,3,4}.")
        return errors

    errors.append(f"Unsupported action type '{action.action_type.value}'.")
    return errors


def legal_hints_for_team(game_state: Any, team_id: str) -> dict[str, Any]:
    """Build action-space hints that keep agent proposals near legal moves.

    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.

    Returns:
        Structured hint payload describing legal moves, available captain
        activations, first-mate options, and engineer constraints.

    Notes:
        Important flow: derive legal navigation first, then compose role-specific
        candidate actions from current charge levels, mine placement state, and
        engineer panel availability.
    """
    team = game_state.teams[team_id]
    game_map = game_state.game_map

    legal_moves: list[str] = []
    for direction in DIRECTION_DELTAS:
        candidate = compute_next_position(team.position, direction)
        if (
            game_map.in_bounds(candidate)
            and not game_map.blocked(candidate)
            and candidate not in team.trail
            and candidate not in team.mines
            and len(team.engineer_panels.get(direction, set()))
            < len(_engineer_nodes_for_direction(direction))
        ):
            legal_moves.append(direction)

    first_mate_actions: list[dict[str, Any]] = [{"action_type": "noop"}]
    for system, threshold in SYSTEM_THRESHOLDS.items():
        if team.systems[system] < threshold:
            first_mate_actions.append(
                {"action_type": "charge_system", "payload": {"system": system}}
            )

    if team.systems["sonar"] >= SYSTEM_THRESHOLDS["sonar"]:
        first_mate_actions.append({"action_type": "use_sonar"})
    if team.systems["drone"] >= SYSTEM_THRESHOLDS["drone"]:
        first_mate_actions.extend(
            [
                {"action_type": "use_drone", "payload": {"sector": 1}},
                {"action_type": "use_drone", "payload": {"sector": 2}},
                {"action_type": "use_drone", "payload": {"sector": 3}},
                {"action_type": "use_drone", "payload": {"sector": 4}},
            ]
        )

    captain_actions: list[dict[str, Any]] = [
        {"action_type": "move", "payload": {"direction": legal_moves or ["SURFACE"]}},
        {"action_type": "surface"},
    ]
    mine_drop_targets = []
    for direction in DIRECTION_DELTAS:
        candidate = compute_next_position(team.position, direction)
        if (
            game_map.in_bounds(candidate)
            and not game_map.blocked(candidate)
            and candidate not in team.trail
            and candidate not in team.mines
        ):
            mine_drop_targets.append({"x": candidate.x, "y": candidate.y})

    if (
        "mine" not in team.engineer_blocked_systems
        and team.systems["mine"] >= SYSTEM_THRESHOLDS["mine"]
        and mine_drop_targets
    ):
        captain_actions.append(
            {
                "action_type": "use_mine",
                "payload": {"target_x": "<int>", "target_y": "<int>"},
                "available_targets": mine_drop_targets,
            }
        )
    if "mine" not in team.engineer_blocked_systems and team.mines:
        captain_actions.append(
            {
                "action_type": "trigger_mine",
                "payload": {"target_x": "<int>", "target_y": "<int>"},
                "available_targets": [
                    {"x": pos.x, "y": pos.y}
                    for pos in sorted(team.mines, key=lambda p: (p.y, p.x))
                ],
            }
        )
    if team.systems["silence"] >= SYSTEM_THRESHOLDS["silence"]:
        captain_actions.append(
            {
                "action_type": "use_silence",
                "payload": {"direction": legal_moves or ["N"], "distance": [0, 1, 2, 3, 4]},
            }
        )
    if team.systems["torpedo"] >= SYSTEM_THRESHOLDS["torpedo"]:
        captain_actions.append(
            {
                "action_type": "use_torpedo",
                "payload": {"target_x": "<int>", "target_y": "<int>"},
            }
        )

    engineer_available_by_direction = {
        direction: sorted(
            [
                track
                for track in _engineer_tracks_for_direction(direction)
                if any(
                    node_id not in team.engineer_panels.get(direction, set())
                    for node_id in _engineer_track_node_ids_for_direction(direction, track)
                )
            ]
        )
        for direction in ENGINEER_DIRECTIONS
    }
    engineer_available_tracks = sorted(
        {
            track
            for tracks in engineer_available_by_direction.values()
            for track in tracks
        }
    )
    engineer_actions: list[dict[str, Any]] = [{"action_type": "noop"}]
    engineer_actions.extend(
        {"action_type": "mark_breakdown", "payload": {"track": track}}
        for track in engineer_available_tracks
    )

    return {
        "captain": {
            "required": True,
            "surface_enemy_consecutive_turns": 3,
            "actions": captain_actions,
        },
        "first_mate": {"actions": first_mate_actions},
        "engineer": {
            "required_on_move": True,
            "blocked_systems": sorted(list(team.engineer_blocked_systems)),
            "available_tracks_by_direction": engineer_available_by_direction,
            "actions": engineer_actions,
        },
        "radio_operator": {
            "actions": [
                {"action_type": "track_enemy", "payload": {}},
                {"action_type": "track_enemy", "payload": {"sector": 1}},
                {"action_type": "track_enemy", "payload": {"sector": 2}},
                {"action_type": "track_enemy", "payload": {"sector": 3}},
                {"action_type": "track_enemy", "payload": {"sector": 4}},
                {"action_type": "noop"},
            ]
        },
    }


def _validate_engineer_action_requirements(
    *,
    context: RuleCheckContext,
    actions: list[ActionSpec],
) -> list[str]:
    """Validate engineer action requirements.
    
    Args:
        context: Context used by this routine.
        actions: Actions involved in this operation.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `_captain_silence_distance`, `upper`, `get` to
        keep validation, transformation, and state updates aligned.
    """
    errors: list[str] = []
    navigation_actions = [
        action
        for action in actions
        if action.role == Role.CAPTAIN and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
    ]
    if len(navigation_actions) != 1:
        return errors

    navigation = navigation_actions[0]
    engineer_marks = [
        action
        for action in actions
        if action.role == Role.ENGINEER and action.action_type == ActionType.MARK_BREAKDOWN
    ]
    silence_distance = _captain_silence_distance(actions)

    if navigation.action_type == ActionType.SURFACE:
        if engineer_marks:
            errors.append("Engineer cannot issue MARK_BREAKDOWN on SURFACE.")
        return errors

    if silence_distance == 0:
        if engineer_marks:
            errors.append("Engineer cannot issue MARK_BREAKDOWN when USE_SILENCE distance is 0.")
        return errors

    if len(engineer_marks) != 1:
        errors.append("Engineer must issue exactly one MARK_BREAKDOWN when captain moves.")
        return errors

    direction = str(navigation.payload.get("direction", "")).upper()
    if direction not in DIRECTION_DELTAS:
        return errors
    panel_marks = context.team.engineer_panels.get(direction, set())
    panel_nodes = _engineer_nodes_for_direction(direction)
    available_tracks = _engineer_tracks_for_direction(direction)
    if len(panel_marks) >= len(panel_nodes):
        errors.append(f"Engineer panel {direction} is full; captain must SURFACE.")
        return errors

    track = str(engineer_marks[0].payload.get("track", "")).lower()
    if track not in available_tracks:
        allowed_text = ",".join(available_tracks)
        errors.append(
            f"Engineer track '{track}' is not on panel {direction}; choose one of {{{allowed_text}}}."
        )
        return errors
    available_node_ids = [
        node_id
        for node_id in _engineer_track_node_ids_for_direction(direction, track)
        if node_id not in panel_marks
    ]
    if not available_node_ids:
        errors.append(
            f"Engineer track '{track}' is already marked in panel {direction}; choose another track."
        )
        return errors

    selected_is_damaging = _engineer_mark_would_cause_self_damage(
        team=context.team,
        direction=direction,
        track=track,
    )
    if selected_is_damaging:
        safer_track_exists = any(
            candidate_track != track
            and _engineer_track_has_available_node(
                team=context.team,
                direction=direction,
                track=candidate_track,
            )
            and not _engineer_mark_would_cause_self_damage(
                team=context.team,
                direction=direction,
                track=candidate_track,
            )
            for candidate_track in available_tracks
        )
        if safer_track_exists:
            errors.append(
                f"Engineer track '{track}' causes avoidable self-damage on panel {direction}; "
                "choose a safer track or SURFACE."
            )
    return errors


def _validate_self_damage_discipline(
    *,
    context: RuleCheckContext,
    actions: list[ActionSpec],
) -> list[str]:
    """Validate self damage discipline.
    
    Args:
        context: Context used by this routine.
        actions: Actions involved in this operation.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `_mine_trigger_damage`, `Position`, `append` to
        keep validation, transformation, and state updates aligned.
    """
    errors: list[str] = []
    team = context.team
    enemy = context.enemy

    torpedo_actions = [
        action
        for action in actions
        if action.role == Role.CAPTAIN and action.action_type == ActionType.USE_TORPEDO
    ]
    for action in torpedo_actions:
        try:
            target = Position(
                x=int(action.payload.get("target_x")),
                y=int(action.payload.get("target_y")),
            )
        except (TypeError, ValueError):
            continue
        self_damage = _mine_trigger_damage(target=target, position=team.position)
        if self_damage <= 0:
            continue
        enemy_damage = _mine_trigger_damage(target=target, position=enemy.position)
        decisive_win = enemy_damage > 0
        if not decisive_win:
            errors.append(
                "USE_TORPEDO would cause avoidable self-damage; "
                "only use it when it decisively secures a win."
            )

    trigger_actions = [
        action
        for action in actions
        if action.role == Role.CAPTAIN and action.action_type == ActionType.TRIGGER_MINE
    ]
    for action in trigger_actions:
        try:
            target = Position(
                x=int(action.payload.get("target_x")),
                y=int(action.payload.get("target_y")),
            )
        except (TypeError, ValueError):
            continue
        if target not in team.mines:
            continue
        self_damage = _mine_trigger_damage(target=target, position=team.position)
        if self_damage <= 0:
            continue
        enemy_damage = _mine_trigger_damage(target=target, position=enemy.position)
        decisive_win = enemy_damage > 0
        if not decisive_win:
            errors.append(
                "TRIGGER_MINE would cause avoidable self-damage; "
                "only use it when it decisively secures a win."
            )
    return errors


def _mine_reference_position(
    *,
    context: RuleCheckContext,
    actions: list[ActionSpec],
) -> Position:
    """Handle mine reference position.
    
    Args:
        context: Context used by this routine.
        actions: Actions involved in this operation.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `upper`, `compute_next_position`, `len` to keep
        validation, transformation, and state updates aligned.
    """
    navigation_actions = [
        action
        for action in actions
        if action.role == Role.CAPTAIN and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
    ]
    if len(navigation_actions) != 1:
        return context.team.position
    navigation = navigation_actions[0]
    if navigation.action_type != ActionType.MOVE:
        return context.team.position
    direction = str(navigation.payload.get("direction", "")).upper()
    if direction not in DIRECTION_DELTAS:
        return context.team.position
    return compute_next_position(context.team.position, direction)


def _validate_activation_post_engineer_blocking(
    *,
    context: RuleCheckContext,
    actions: list[ActionSpec],
) -> list[str]:
    """Validate activation post engineer blocking.
    
    Args:
        context: Context used by this routine.
        actions: Actions involved in this operation.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates
        `_blocked_systems_after_navigation_and_engineer`, `set`, `get` to keep validation,
        transformation, and state updates aligned.
    """
    errors: list[str] = []
    blocked_after = _blocked_systems_after_navigation_and_engineer(
        context=context,
        actions=actions,
    )
    newly_blocked = blocked_after - set(context.team.engineer_blocked_systems)
    if not newly_blocked:
        return errors

    required_systems: dict[ActionType, set[str]] = {
        ActionType.USE_TORPEDO: {"torpedo"},
        ActionType.USE_SONAR: {"sonar"},
        ActionType.USE_DRONE: {"drone"},
        ActionType.USE_MINE: {"mine"},
        ActionType.TRIGGER_MINE: {"mine"},
        ActionType.USE_SILENCE: {"silence"},
    }
    for action in actions:
        required = required_systems.get(action.action_type)
        if not required:
            continue
        blocked_required = required & newly_blocked
        if not blocked_required:
            continue
        systems_text = ",".join(sorted(blocked_required))
        errors.append(
            f"{action.action_type.value.upper()} would be blocked after engineer breakdown this turn ({systems_text})."
        )
    return errors


def _blocked_systems_after_navigation_and_engineer(
    *,
    context: RuleCheckContext,
    actions: list[ActionSpec],
) -> set[str]:
    """Handle blocked systems after navigation and engineer.
    
    Args:
        context: Context used by this routine.
        actions: Actions involved in this operation.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `_captain_silence_distance`, `upper`, `lower`
        to keep validation, transformation, and state updates aligned.
    """
    panel_marks = {
        direction: set(context.team.engineer_panels.get(direction, set()))
        for direction in ENGINEER_DIRECTIONS
    }
    navigation_actions = [
        action
        for action in actions
        if action.role == Role.CAPTAIN and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
    ]
    if len(navigation_actions) != 1:
        return _blocked_systems_from_panel_marks(panel_marks)
    navigation = navigation_actions[0]
    if navigation.action_type == ActionType.SURFACE:
        for direction in ENGINEER_DIRECTIONS:
            panel_marks[direction].clear()
        return _blocked_systems_from_panel_marks(panel_marks)

    silence_distance = _captain_silence_distance(actions)
    if silence_distance == 0:
        return _blocked_systems_from_panel_marks(panel_marks)

    direction = str(navigation.payload.get("direction", "")).upper()
    if direction not in DIRECTION_DELTAS:
        return _blocked_systems_from_panel_marks(panel_marks)

    engineer_marks = [
        action
        for action in actions
        if action.role == Role.ENGINEER and action.action_type == ActionType.MARK_BREAKDOWN
    ]
    if len(engineer_marks) != 1:
        return _blocked_systems_from_panel_marks(panel_marks)

    track = str(engineer_marks[0].payload.get("track", "")).lower()
    track_nodes = _engineer_track_node_ids_for_direction(direction, track)
    selected_node = next(
        (node_id for node_id in track_nodes if node_id not in panel_marks.get(direction, set())),
        None,
    )
    if selected_node is None:
        return _blocked_systems_from_panel_marks(panel_marks)
    panel_marks[direction].add(selected_node)

    while True:
        marked_nodes = {
            node_id
            for candidate_direction in ENGINEER_DIRECTIONS
            for node_id in panel_marks.get(candidate_direction, set())
        }
        repaired_any = False
        for group_nodes in ENGINEER_AUTO_REPAIR_GROUPS.values():
            if all(node_id in marked_nodes for node_id in group_nodes):
                for node_id in group_nodes:
                    node_direction = node_id.split(".", maxsplit=1)[0]
                    panel_marks[node_direction].discard(node_id)
                repaired_any = True
        if not repaired_any:
            break

    radiation_full = all(
        radiation_node in panel_marks.get(radiation_node.split(".", maxsplit=1)[0], set())
        for radiation_node in ENGINEER_RADIATION_NODE_IDS
    )
    if radiation_full:
        for radiation_node in ENGINEER_RADIATION_NODE_IDS:
            radiation_direction = radiation_node.split(".", maxsplit=1)[0]
            panel_marks[radiation_direction].discard(radiation_node)
        return _blocked_systems_from_panel_marks(panel_marks)

    overloaded_direction = next(
        (
            candidate_direction
            for candidate_direction in ENGINEER_DIRECTIONS
            if len(panel_marks.get(candidate_direction, set()))
            >= len(_engineer_nodes_for_direction(candidate_direction))
        ),
        None,
    )
    if overloaded_direction is not None:
        panel_marks[overloaded_direction].clear()

    return _blocked_systems_from_panel_marks(panel_marks)


def _blocked_systems_from_panel_marks(panel_marks: dict[str, set[str]]) -> set[str]:
    """Handle blocked systems from panel marks.
    
    Args:
        panel_marks: Mapping that provides panel marks data.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `set`, `get`, `sum` to keep validation,
        transformation, and state updates aligned.
    """
    marked_nodes = {
        node_id
        for direction in ENGINEER_DIRECTIONS
        for node_id in panel_marks.get(direction, set())
    }
    blocked: set[str] = set()
    for track in ENGINEER_TRACKS:
        if track == ENGINEER_RADIATION_TRACK:
            continue
        total_nodes = ENGINEER_TRACK_TOTAL_NODE_COUNTS.get(track, 0)
        if total_nodes <= 0:
            continue
        marks = sum(1 for node_id in marked_nodes if ENGINEER_NODE_TRACK.get(node_id) == track)
        if marks >= min(ENGINEER_BLOCKED_THRESHOLD, total_nodes):
            blocked.update(ENGINEER_TRACK_TO_SYSTEMS.get(track, (track,)))
    return blocked


def _validate_silence_path(
    *,
    context: RuleCheckContext,
    actions: list[ActionSpec],
) -> list[str]:
    """Validate silence path.
    
    Args:
        context: Context used by this routine.
        actions: Actions involved in this operation.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `len`, `upper`, `compute_next_position` to keep
        validation, transformation, and state updates aligned.
    """
    errors: list[str] = []
    game_map = context.game_state.game_map
    team = context.team

    navigation_actions = [
        a
        for a in actions
        if a.role == Role.CAPTAIN and a.action_type in {ActionType.MOVE, ActionType.SURFACE}
    ]
    if len(navigation_actions) != 1:
        return errors

    navigation = navigation_actions[0]
    if navigation.action_type == ActionType.MOVE:
        direction = str(navigation.payload.get("direction", "")).upper()
        if direction not in DIRECTION_DELTAS:
            return errors
        start_position = compute_next_position(team.position, direction)
        if (
            not game_map.in_bounds(start_position)
            or game_map.blocked(start_position)
            or start_position in team.trail
            or start_position in team.mines
        ):
            return errors
        simulated_trail = list(team.trail)
        simulated_trail.append(start_position)
    else:
        start_position = team.position
        simulated_trail = [team.position]

    silence_actions = [
        a
        for a in actions
        if a.role == Role.CAPTAIN and a.action_type == ActionType.USE_SILENCE
    ]
    for action in silence_actions:
        direction = str(action.payload.get("direction", "")).upper()
        if direction not in DIRECTION_DELTAS:
            continue
        distance_raw = action.payload.get("distance")
        try:
            distance = int(distance_raw)
        except (TypeError, ValueError):
            continue
        if distance < 0 or distance > 4:
            continue
        if distance == 0:
            continue

        candidate = start_position
        simulated = list(simulated_trail)
        for _ in range(distance):
            candidate = compute_next_position(candidate, direction)
            if not game_map.in_bounds(candidate):
                errors.append("USE_SILENCE path moves out of bounds.")
                break
            if game_map.blocked(candidate):
                errors.append("USE_SILENCE path collides with island.")
                break
            if candidate in simulated:
                errors.append("USE_SILENCE path revisits trail position.")
                break
            if candidate in team.mines:
                errors.append("USE_SILENCE path crosses your own mine.")
                break
            simulated.append(candidate)

    return errors


def _engineer_mark_would_cause_self_damage(*, team: Any, direction: str, track: str) -> bool:
    """Handle engineer mark would cause self damage.
    
    Args:
        team: Team state object for the acting team.
        direction: Cardinal direction used for movement or panel selection.
        track: Track used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `_engineer_track_node_ids_for_direction`,
        `next`, `add` to keep validation, transformation, and state updates aligned.
    """
    panel_marks = {
        d: set(team.engineer_panels.get(d, set()))
        for d in ENGINEER_DIRECTIONS
    }
    track_nodes = _engineer_track_node_ids_for_direction(direction, track)
    selected_node = next((node_id for node_id in track_nodes if node_id not in panel_marks[direction]), None)
    if selected_node is None:
        return False
    panel_marks[direction].add(selected_node)

    while True:
        marked_nodes = {
            node_id
            for d in ENGINEER_DIRECTIONS
            for node_id in panel_marks.get(d, set())
        }
        repaired_any = False
        for group_nodes in ENGINEER_AUTO_REPAIR_GROUPS.values():
            if all(node_id in marked_nodes for node_id in group_nodes):
                for node_id in group_nodes:
                    node_direction = node_id.split(".", maxsplit=1)[0]
                    panel_marks[node_direction].discard(node_id)
                repaired_any = True
        if not repaired_any:
            break

    radiation_full = all(
        radiation_node in panel_marks.get(radiation_node.split(".", maxsplit=1)[0], set())
        for radiation_node in ENGINEER_RADIATION_NODE_IDS
    )
    panel_full = any(
        len(panel_marks.get(candidate, set())) >= len(_engineer_nodes_for_direction(candidate))
        for candidate in ENGINEER_DIRECTIONS
    )
    return radiation_full or panel_full


def _engineer_track_has_available_node(*, team: Any, direction: str, track: str) -> bool:
    """Handle engineer track has available node.
    
    Args:
        team: Team state object for the acting team.
        direction: Cardinal direction used for movement or panel selection.
        track: Track used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    """
    panel_marks = team.engineer_panels.get(direction, set())
    return any(
        node_id not in panel_marks
        for node_id in _engineer_track_node_ids_for_direction(direction, track)
    )


def _mine_trigger_damage(*, target: Position, position: Position) -> int:
    """Handle mine trigger damage.
    
    Args:
        target: Target value or entity for the operation.
        position: Board position represented by row and column coordinates.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `abs`, `max` to keep validation,
        transformation, and state updates aligned.
    """
    dx = abs(target.x - position.x)
    dy = abs(target.y - position.y)
    if dx == 0 and dy == 0:
        return 2
    if max(dx, dy) == 1:
        return 1
    return 0

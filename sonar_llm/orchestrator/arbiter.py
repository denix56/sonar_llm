"""Application logic for sonar_llm.orchestrator.arbiter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from sonar_llm.agents.role_agent import RoleAgent
from sonar_llm.game.rules import (
    DIRECTION_DELTAS,
    SYSTEM_ACTIVATION_ACTIONS,
    compute_next_position,
    validate_turn_actions,
)
from sonar_llm.game.state import (
    ENGINEER_AUTO_REPAIR_GROUPS,
    ENGINEER_BLOCKED_THRESHOLD,
    ENGINEER_DIRECTIONS,
    ENGINEER_NODE_TRACK,
    ENGINEER_PANEL_NODES_BY_DIRECTION,
    ENGINEER_RADIATION_NODE_IDS,
    ENGINEER_TRACK_NODE_IDS_BY_DIRECTION,
    ENGINEER_TRACK_TO_SYSTEMS,
    ENGINEER_TRACK_TOTAL_NODE_COUNTS,
    ENGINEER_TRACKS_BY_DIRECTION,
    SYSTEM_THRESHOLDS,
)
from sonar_llm.types import ActionSpec, ActionType, Message, Position, Role, RoleProposal

_ENEMY_NAVIGATION_MAX_HYPOTHESES = 20
_ENEMY_NAVIGATION_MAX_HYPOTHESES_WITHOUT_SURFACE = 16
_ENEMY_NAVIGATION_MIN_SCORE_GAIN = 0.7
_ENEMY_NAVIGATION_MIN_BEST_MARGIN = 0.15


@dataclass
class ArbiterDecision:
    """Capture arbiter outcome data.
    
    Attributes:
        actions: Actions involved in this operation.
        initial_errors: Collection of initial errors values.
        final_errors: Collection of final errors values.
        resolution_source: Resolution source used by this routine.
    """
    actions: list[ActionSpec]
    initial_errors: list[str] = field(default_factory=list)
    final_errors: list[str] = field(default_factory=list)
    resolution_source: str = "direct"


class Arbiter:
    """Resolve a team's final action set from role proposals.

    The arbiter runs a three-step strategy: validate proposals directly, ask the
    captain to break conflicts, then synthesize a guaranteed-safe fallback.
    """
    def resolve_turn(
        self,
        *,
        game_state: Any,
        team_id: str,
        proposals: list[RoleProposal],
        captain_agent: RoleAgent,
        legal_hints: dict[str, Any],
    ) -> ArbiterDecision:
        """Resolve one team turn into a legal action set.

        Args:
            game_state: Mutable game state snapshot for the current match.
            team_id: Identifier of the team this operation targets.
            proposals: Role proposals collected from the four role agents.
            captain_agent: Captain agent used to break ties when proposals conflict.
            legal_hints: Precomputed legal-action hints for the acting team.

        Returns:
            ArbiterDecision containing chosen actions, validation diagnostics, and
            the resolution source label.

        Raises:
            RuntimeError: If even the synthesized fallback action bundle is invalid.

        Notes:
            Important flow: sanitize and validate proposals first, request captain
            conflict resolution only when needed, then fall back to a conservative
            auto-generated turn that is revalidated before returning.
        """
        proposed_actions = _sanitize_proposed_actions(
            game_state=game_state,
            team_id=team_id,
            actions=[proposal.action for proposal in proposals],
        )
        initial_result = validate_turn_actions(game_state, team_id, proposed_actions)
        if initial_result.valid:
            promoted = _promote_system_activity(
                game_state,
                team_id,
                proposed_actions,
                proposals=proposals,
            )
            return ArbiterDecision(actions=promoted, resolution_source="direct")

        tiebreak_actions = captain_agent.resolve_conflicts(
            game_snapshot=_snapshot_for_tiebreak(game_state, team_id),
            candidate_proposals=proposals,
            validation_errors=initial_result.errors,
            legal_hints=legal_hints,
        )
        tiebreak_result = validate_turn_actions(game_state, team_id, tiebreak_actions)
        if tiebreak_result.valid:
            promoted = _promote_system_activity(
                game_state,
                team_id,
                tiebreak_actions,
                proposals=proposals,
            )
            return ArbiterDecision(
                actions=promoted,
                initial_errors=initial_result.errors,
                resolution_source="captain_tiebreak",
            )

        fallback_actions = _build_safe_fallback(game_state, team_id)
        fallback_result = validate_turn_actions(game_state, team_id, fallback_actions)
        if not fallback_result.valid:
            raise RuntimeError(f"Fallback action generation failed: {fallback_result.errors}")
        promoted_fallback = _promote_system_activity(
            game_state,
            team_id,
            fallback_actions,
            proposals=proposals,
        )
        return ArbiterDecision(
            actions=promoted_fallback,
            initial_errors=initial_result.errors,
            final_errors=tiebreak_result.errors,
            resolution_source="fallback",
        )


def _build_safe_fallback(game_state: Any, team_id: str) -> list[ActionSpec]:
    """Construct a conservative fallback action set for the team.

    The fallback first tries legal MOVE turns with a compatible engineer track
    and minimal first-mate/radio actions. If no movement candidate validates, it
    degrades to SURFACE-based bundles to guarantee progress.

    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.

    Returns:
        A legal four-role action bundle that can be safely applied.

    Notes:
        Important flow: iterate move directions and engineer tracks, validate
        each candidate bundle, then degrade to SURFACE variants if needed.
    """
    team = game_state.teams[team_id]
    game_map = game_state.game_map

    charge_candidate: ActionSpec | None = None
    for system, threshold in SYSTEM_THRESHOLDS.items():
        if team.systems[system] < threshold:
            charge_candidate = ActionSpec(
                role=Role.FIRST_MATE,
                action_type=ActionType.CHARGE_SYSTEM,
                payload={"system": system},
            )
            break

    if charge_candidate is None:
        charge_candidate = ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={})

    for direction in DIRECTION_DELTAS:
        candidate = compute_next_position(team.position, direction)
        if (
            not game_map.in_bounds(candidate)
            or game_map.blocked(candidate)
            or candidate in team.trail
            or candidate in team.mines
        ):
            continue
        panel_marks = team.engineer_panels.get(direction, set())
        available_tracks = [
            track
            for track in ENGINEER_TRACKS_BY_DIRECTION.get(direction, ())
            if any(
                node_id not in panel_marks
                for node_id in ENGINEER_TRACK_NODE_IDS_BY_DIRECTION.get(direction, {}).get(track, ())
            )
        ]
        for track in available_tracks:
            candidate_actions = [
                ActionSpec(
                    role=Role.CAPTAIN,
                    action_type=ActionType.MOVE,
                    payload={"direction": direction},
                ),
                charge_candidate,
                ActionSpec(
                    role=Role.ENGINEER,
                    action_type=ActionType.MARK_BREAKDOWN,
                    payload={"track": track},
                ),
                _fallback_radio_action(team=team),
            ]
            if validate_turn_actions(game_state, team_id, candidate_actions).valid:
                return candidate_actions

    surface_actions = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        charge_candidate,
        ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={}),
        _fallback_radio_action(team=team),
    ]
    if validate_turn_actions(game_state, team_id, surface_actions).valid:
        return surface_actions

    return [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
        ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={}),
        ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={}),
        _fallback_radio_action(team=team),
    ]


def _fallback_radio_action(*, team: Any) -> ActionSpec:
    """Handle fallback radio action.
    
    Args:
        team: Team state object for the acting team.
    
    Returns:
        Action specification data generated from the current inputs.
    
    Notes:
        Important flow: this routine coordinates `ActionSpec`, `int`, `getattr` to keep
        validation, transformation, and state updates aligned.
    """
    payload: dict[str, Any] = {}
    try:
        sector = int(getattr(team, "enemy_surface_sector", 0) or 0)
    except (TypeError, ValueError):
        sector = 0
    if sector in {1, 2, 3, 4}:
        payload["sector"] = sector
    return ActionSpec(
        role=Role.RADIO_OPERATOR,
        action_type=ActionType.TRACK_ENEMY,
        payload=payload,
    )


def _sanitize_proposed_actions(
    *,
    game_state: Any,
    team_id: str,
    actions: list[ActionSpec],
) -> list[ActionSpec]:
    """Sanitize proposed actions.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Actions involved in this operation.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `list`, `next`, `lower` to keep validation,
        transformation, and state updates aligned.
    """
    sanitized = list(actions)
    first_mate_index = next(
        (
            index
            for index, action in enumerate(sanitized)
            if action.role == Role.FIRST_MATE
        ),
        None,
    )
    if first_mate_index is None:
        return sanitized

    team = game_state.teams[team_id]
    first_mate_action = sanitized[first_mate_index]
    if first_mate_action.action_type != ActionType.CHARGE_SYSTEM:
        return sanitized

    system = str(first_mate_action.payload.get("system", "")).lower()
    threshold = SYSTEM_THRESHOLDS.get(system)
    charged_value = int(team.systems.get(system, 0))
    if threshold is not None and charged_value < threshold:
        return sanitized

    replacement = _preferred_charge_action(
        team=team,
        game_map=game_state.game_map,
        turn_index=int(getattr(game_state, "turn_index", 0)),
        actions=sanitized,
    )
    if replacement is None:
        replacement = ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={})
    sanitized[first_mate_index] = replacement
    return sanitized


def _promote_system_activity(
    game_state: Any,
    team_id: str,
    actions: list[ActionSpec],
    *,
    proposals: list[RoleProposal] | None = None,
) -> list[ActionSpec]:
    """Upgrade a legal action bundle with tactical system-usage heuristics.

    Promotion passes through captain, first-mate, radio, and engineer helpers to
    improve strategic quality while preserving legality. If a promoted bundle
    becomes illegal, the original `actions` are returned unchanged.

    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Baseline legal actions selected for the current turn.
        proposals: Optional role proposals used to infer captain priorities.

    Returns:
        Promoted legal actions, or the original actions if promotion fails
        validation.

    Notes:
        Important flow: apply staged role-specific promotion helpers and perform
        a final legality check before committing the promoted bundle.
    """
    promoted = list(actions)
    parsed_proposals = proposals or []
    captain_priority_systems = _captain_priority_systems_from_proposals(parsed_proposals)
    promoted = _promote_captain_navigation_from_enemy_intel(
        game_state,
        team_id,
        promoted,
        priority_systems=captain_priority_systems,
    )
    promoted = _promote_captain_navigation_from_engineer_hints(
        game_state,
        team_id,
        promoted,
        proposals=parsed_proposals,
        priority_systems=captain_priority_systems,
    )
    promoted = _promote_captain_activity(game_state, team_id, promoted)
    promoted = _promote_first_mate_activity(game_state, team_id, promoted)
    promoted = _promote_captain_activity(game_state, team_id, promoted)
    promoted = _promote_radio_tracking(game_state, team_id, promoted)
    promoted = _promote_engineer_activity(
        game_state,
        team_id,
        promoted,
        priority_systems=captain_priority_systems,
    )
    promoted = _prefer_surface_over_self_damage(game_state, team_id, promoted)
    if _is_valid_action_set(game_state, team_id, promoted):
        return promoted
    return actions


def _prefer_surface_over_self_damage(
    game_state: Any,
    team_id: str,
    actions: list[ActionSpec],
) -> list[ActionSpec]:
    """Handle prefer surface over self damage.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Actions involved in this operation.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `_predicted_engineer_damage_this_turn`,
        `_actions_secure_immediate_win`, `opposing_team_id` to keep validation, transformation,
        and state updates aligned.
    """
    team = game_state.teams[team_id]
    enemy = game_state.teams[game_state.opposing_team_id(team_id)]
    engineer_damage = _predicted_engineer_damage_this_turn(team=team, actions=actions)
    if engineer_damage <= 0:
        return actions
    if _actions_secure_immediate_win(
        actions=actions,
        team=team,
        enemy=enemy,
        engineer_damage=engineer_damage,
    ):
        return actions

    for keep_trigger in (True, False):
        candidate = _surface_variant(actions=actions, keep_trigger_mine=keep_trigger)
        if _is_valid_action_set(game_state, team_id, candidate):
            return candidate
    return actions


def _predicted_engineer_damage_this_turn(
    *,
    team: Any,
    actions: list[ActionSpec],
) -> int:
    """Handle predicted engineer damage this turn.
    
    Args:
        team: Team state object for the acting team.
        actions: Actions involved in this operation.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `_captain_navigation`, `next`, `upper` to keep
        validation, transformation, and state updates aligned.
    """
    navigation = _captain_navigation(actions)
    if navigation is None or navigation.action_type != ActionType.MOVE:
        return 0
    engineer_mark = next(
        (
            action
            for action in actions
            if action.role == Role.ENGINEER and action.action_type == ActionType.MARK_BREAKDOWN
        ),
        None,
    )
    if engineer_mark is None:
        return 0
    direction = str(navigation.payload.get("direction", "")).upper()
    track = str(engineer_mark.payload.get("track", "")).lower()
    if direction not in ENGINEER_DIRECTIONS:
        return 0
    predicted = _simulate_engineer_damage_result(
        team=team,
        direction=direction,
        track=track,
    )
    if predicted is None:
        return 0
    radiation_full, panel_full = predicted
    return 1 if radiation_full or panel_full else 0


def _simulate_engineer_damage_result(
    *,
    team: Any,
    direction: str,
    track: str,
) -> tuple[bool, bool] | None:
    """Handle simulate engineer damage result.
    
    Args:
        team: Team state object for the acting team.
        direction: Cardinal direction used for movement or panel selection.
        track: Track used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `get`, `next`, `add` to keep validation,
        transformation, and state updates aligned.
    """
    panel_marks = {
        candidate_direction: set(team.engineer_panels.get(candidate_direction, set()))
        for candidate_direction in ENGINEER_DIRECTIONS
    }
    track_nodes = ENGINEER_TRACK_NODE_IDS_BY_DIRECTION.get(direction, {}).get(track, ())
    selected_node = next(
        (node_id for node_id in track_nodes if node_id not in panel_marks.get(direction, set())),
        None,
    )
    if selected_node is None:
        return None
    panel_marks[direction].add(selected_node)

    while True:
        marked_nodes = {
            mark
            for marks in panel_marks.values()
            for mark in marks
        }
        repaired = False
        for group_nodes in ENGINEER_AUTO_REPAIR_GROUPS.values():
            if all(group_node in marked_nodes for group_node in group_nodes):
                for group_node in group_nodes:
                    group_direction = group_node.split(".", maxsplit=1)[0]
                    panel_marks[group_direction].discard(group_node)
                repaired = True
        if not repaired:
            break

    radiation_full = all(
        radiation_node in panel_marks.get(radiation_node.split(".", maxsplit=1)[0], set())
        for radiation_node in ENGINEER_RADIATION_NODE_IDS
    )
    panel_full = any(
        len(panel_marks.get(candidate_direction, set()))
        >= len(ENGINEER_PANEL_NODES_BY_DIRECTION.get(candidate_direction, ()))
        for candidate_direction in ENGINEER_DIRECTIONS
    )
    return radiation_full, panel_full


def _actions_secure_immediate_win(
    *,
    actions: list[ActionSpec],
    team: Any,
    enemy: Any,
    engineer_damage: int,
) -> bool:
    """Handle actions secure immediate win.
    
    Args:
        actions: Actions involved in this operation.
        team: Team state object for the acting team.
        enemy: Enemy used by this routine.
        engineer_damage: Engineer damage used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `Position`, `_mine_explosion_damage`, `int` to
        keep validation, transformation, and state updates aligned.
    """
    enemy_hit = False
    for action in actions:
        if action.role != Role.CAPTAIN:
            continue
        if action.action_type == ActionType.USE_TORPEDO:
            target = Position(
                x=int(action.payload.get("target_x", -999)),
                y=int(action.payload.get("target_y", -999)),
            )
            enemy_damage = _mine_explosion_damage(target=target, position=enemy.position)
            if enemy_damage > 0:
                enemy_hit = True
        if action.action_type == ActionType.TRIGGER_MINE:
            target = Position(
                x=int(action.payload.get("target_x", -999)),
                y=int(action.payload.get("target_y", -999)),
            )
            enemy_damage = _mine_explosion_damage(target=target, position=enemy.position)
            if enemy_damage > 0:
                enemy_hit = True
    return enemy_hit


def _surface_variant(
    *,
    actions: list[ActionSpec],
    keep_trigger_mine: bool,
) -> list[ActionSpec]:
    """Handle surface variant.
    
    Args:
        actions: Actions involved in this operation.
        keep_trigger_mine: Keep trigger mine used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `next`, `extend`, `ActionSpec` to keep
        validation, transformation, and state updates aligned.
    """
    first_mate = next((action for action in actions if action.role == Role.FIRST_MATE), None)
    radio = next((action for action in actions if action.role == Role.RADIO_OPERATOR), None)

    if first_mate is None:
        first_mate_action = ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={})
    elif first_mate.action_type in {ActionType.NOOP, ActionType.CHARGE_SYSTEM}:
        first_mate_action = first_mate
    else:
        first_mate_action = ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={})

    radio_action = radio or ActionSpec(role=Role.RADIO_OPERATOR, action_type=ActionType.NOOP, payload={})
    captain_trigger = next(
        (
            action
            for action in actions
            if action.role == Role.CAPTAIN and action.action_type == ActionType.TRIGGER_MINE
        ),
        None,
    )

    result: list[ActionSpec] = [
        ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
    ]
    if keep_trigger_mine and captain_trigger is not None:
        result.append(captain_trigger)
    result.extend(
        [
            first_mate_action,
            ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={}),
            radio_action,
        ]
    )
    return result


def _mine_explosion_damage(*, target: Position, position: Position) -> int:
    """Handle mine explosion damage.
    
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


def _expected_hypothesis_blast_damage(
    *,
    target: Position,
    hypotheses: set[Position],
) -> float:
    """Handle expected hypothesis blast damage.
    
    Args:
        target: Target value or entity for the operation.
        hypotheses: Hypotheses used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    if not hypotheses:
        return 0.0
    total_damage = sum(
        _mine_explosion_damage(target=target, position=hypothesis)
        for hypothesis in hypotheses
    )
    return float(total_damage) / float(len(hypotheses))


def _promote_captain_navigation_from_enemy_intel(
    game_state: Any,
    team_id: str,
    actions: list[ActionSpec],
    *,
    priority_systems: set[str],
) -> list[ActionSpec]:
    """Bias captain navigation toward high-value strike setup lanes from tracker intel.

    The retarget is soft and confidence-gated: only move when enemy hypotheses are
    sufficiently focused and an alternate legal direction offers a meaningful gain
    in expected torpedo/mine setup potential.
    """
    navigation = _captain_navigation(actions)
    if navigation is None or navigation.action_type != ActionType.MOVE:
        return actions
    current_direction = str(navigation.payload.get("direction", "")).upper()
    if current_direction not in DIRECTION_DELTAS:
        return actions

    team = game_state.teams[team_id]
    game_map = game_state.game_map
    ranked_directions = _rank_navigation_directions_by_strike_setup(
        team=team,
        game_map=game_map,
    )
    if not ranked_directions:
        return actions
    scores = {direction: score for direction, score in ranked_directions}
    current_score = scores.get(current_direction)
    if current_score is None:
        return actions

    best_direction, best_score = ranked_directions[0]
    if best_direction == current_direction:
        return actions
    if best_score - current_score < _ENEMY_NAVIGATION_MIN_SCORE_GAIN:
        return actions
    if len(ranked_directions) >= 2 and (best_score - ranked_directions[1][1]) < _ENEMY_NAVIGATION_MIN_BEST_MARGIN:
        return actions

    for direction, score in ranked_directions:
        if direction == current_direction:
            continue
        if score <= current_score:
            continue
        retargeted = _retarget_navigation_with_engineer(
            game_state=game_state,
            team_id=team_id,
            actions=actions,
            navigation=ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.MOVE,
                payload={"direction": direction},
            ),
            priority_systems=priority_systems,
        )
        if retargeted is not None and _is_valid_action_set(game_state, team_id, retargeted):
            return retargeted
    return actions


def _rank_navigation_directions_by_strike_setup(
    *,
    team: Any,
    game_map: Any,
) -> list[tuple[str, float]]:
    """Score legal move directions by near-term strike setup value."""
    hypotheses = _enemy_navigation_focus_hypotheses(team=team, game_map=game_map)
    if not hypotheses:
        return []

    blast_targets = _blast_target_candidates_from_hypotheses(
        hypotheses=hypotheses,
        game_map=game_map,
    )
    torpedo_weight = _strike_setup_system_weight(team=team, system="torpedo")
    mine_weight = _strike_setup_system_weight(team=team, system="mine")
    if "torpedo" in team.engineer_blocked_systems:
        torpedo_weight *= 0.35
    if "mine" in team.engineer_blocked_systems:
        mine_weight *= 0.35

    scored: list[tuple[str, float]] = []
    for direction in DIRECTION_DELTAS:
        destination = compute_next_position(team.position, direction)
        if (
            not game_map.in_bounds(destination)
            or game_map.blocked(destination)
            or destination in team.trail
            or destination in team.mines
        ):
            continue
        if not _available_engineer_tracks_for_direction(team=team, direction=direction):
            continue

        average_distance = sum(_manhattan(destination, hyp) for hyp in hypotheses) / float(len(hypotheses))
        torpedo_setup = _best_torpedo_setup_damage(
            destination=destination,
            hypotheses=hypotheses,
            blast_targets=blast_targets,
        )
        mine_setup = _best_mine_setup_damage(
            destination=destination,
            team=team,
            game_map=game_map,
            hypotheses=hypotheses,
        )
        score = (torpedo_setup * torpedo_weight * 2.8) + (mine_setup * mine_weight * 2.2) - (
            average_distance * 0.55
        )
        scored.append((direction, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def _enemy_navigation_focus_hypotheses(*, team: Any, game_map: Any) -> set[Position]:
    """Return hypotheses when confidence is high enough to retarget navigation."""
    hypotheses = set(team.enemy_hypotheses)
    if not hypotheses:
        return set()
    if len(hypotheses) > _ENEMY_NAVIGATION_MAX_HYPOTHESES:
        return set()

    surface_sector = team.enemy_surface_sector
    if surface_sector in {1, 2, 3, 4}:
        sector_hypotheses = {
            hypothesis
            for hypothesis in hypotheses
            if _sector_for_position(hypothesis, game_map) == int(surface_sector)
        }
        if sector_hypotheses:
            hypotheses = sector_hypotheses

    if (
        surface_sector not in {1, 2, 3, 4}
        and len(hypotheses) > _ENEMY_NAVIGATION_MAX_HYPOTHESES_WITHOUT_SURFACE
    ):
        return set()
    return hypotheses


def _blast_target_candidates_from_hypotheses(
    *,
    hypotheses: set[Position],
    game_map: Any,
) -> set[Position]:
    """Build plausible blast centers around each hypothesis."""
    targets: set[Position] = set()
    for hypothesis in hypotheses:
        for delta_x in (-1, 0, 1):
            for delta_y in (-1, 0, 1):
                target = Position(x=hypothesis.x + delta_x, y=hypothesis.y + delta_y)
                if not game_map.in_bounds(target) or game_map.blocked(target):
                    continue
                targets.add(target)
    return targets


def _best_torpedo_setup_damage(
    *,
    destination: Position,
    hypotheses: set[Position],
    blast_targets: set[Position],
) -> float:
    """Estimate best expected torpedo damage from the destination next turn."""
    best = 0.0
    for target in blast_targets:
        if _manhattan(destination, target) > 4:
            continue
        expected_damage = _expected_hypothesis_blast_damage(
            target=target,
            hypotheses=hypotheses,
        )
        if expected_damage > best:
            best = expected_damage
    return best


def _best_mine_setup_damage(
    *,
    destination: Position,
    team: Any,
    game_map: Any,
    hypotheses: set[Position],
) -> float:
    """Estimate best expected mine-placement damage from the destination."""
    best = 0.0
    for direction in DIRECTION_DELTAS:
        target = compute_next_position(destination, direction)
        if (
            not game_map.in_bounds(target)
            or game_map.blocked(target)
            or target in team.trail
            or target in team.mines
        ):
            continue
        expected_damage = _expected_hypothesis_blast_damage(
            target=target,
            hypotheses=hypotheses,
        )
        if expected_damage > best:
            best = expected_damage
    return best


def _strike_setup_system_weight(*, team: Any, system: str) -> float:
    """Weight strike setup by how soon the system can be used."""
    threshold = int(SYSTEM_THRESHOLDS.get(system, 0))
    if threshold <= 0:
        return 0.0
    charge = int(team.systems.get(system, 0))
    missing = max(0, threshold - charge)
    if missing <= 1:
        return 1.0
    if missing == 2:
        return 0.75
    return 0.45


def _promote_captain_navigation_from_engineer_hints(
    game_state: Any,
    team_id: str,
    actions: list[ActionSpec],
    *,
    proposals: list[RoleProposal],
    priority_systems: set[str],
) -> list[ActionSpec]:
    """Handle promote captain navigation from engineer hints.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Actions involved in this operation.
        proposals: Role proposals considered for arbitration.
        priority_systems: Priority systems used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `_captain_navigation`,
        `_engineer_navigation_hints_from_proposals`, `_retarget_navigation_with_engineer` to
        keep validation, transformation, and state updates aligned.
    """
    navigation = _captain_navigation(actions)
    if navigation is None:
        return actions
    team = game_state.teams[team_id]
    hints = _engineer_navigation_hints_from_proposals(proposals)
    if hints is None:
        return actions
    if not _should_prioritize_engineer_navigation_hints(
        team=team,
        actions=actions,
        proposal_actions=[proposal.action for proposal in proposals],
        priority_systems=priority_systems,
    ):
        return actions

    if hints["prefer_surface"]:
        surfaced = _retarget_navigation_with_engineer(
            game_state=game_state,
            team_id=team_id,
            actions=actions,
            navigation=ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={}),
            priority_systems=priority_systems,
        )
        if surfaced is not None and _is_valid_action_set(game_state, team_id, surfaced):
            return surfaced

    current_direction = (
        str(navigation.payload.get("direction", "")).upper()
        if navigation.action_type == ActionType.MOVE
        else ""
    )
    for direction in hints["directions"]:
        if direction == current_direction:
            continue
        retargeted = _retarget_navigation_with_engineer(
            game_state=game_state,
            team_id=team_id,
            actions=actions,
            navigation=ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.MOVE,
                payload={"direction": direction},
            ),
            priority_systems=priority_systems,
        )
        if retargeted is not None and _is_valid_action_set(game_state, team_id, retargeted):
            return retargeted
    return actions


def _should_prioritize_engineer_navigation_hints(
    *,
    team: Any,
    actions: list[ActionSpec],
    proposal_actions: list[ActionSpec] | None,
    priority_systems: set[str],
) -> bool:
    """Return whether engineer navigation guidance should override enemy bias."""
    blocked_systems = set(getattr(team, "engineer_blocked_systems", set()))
    if blocked_systems & set(priority_systems):
        return True
    if _auto_repair_one_mark_away(team=team):
        return True
    if _predicted_engineer_damage_this_turn(team=team, actions=actions) > 0:
        return True
    if proposal_actions and _predicted_engineer_damage_this_turn(team=team, actions=proposal_actions) > 0:
        return True
    return False


def _auto_repair_one_mark_away(*, team: Any) -> bool:
    """Return whether any auto-repair group is one mark away from completion."""
    marked_nodes = {
        node_id
        for direction in ENGINEER_DIRECTIONS
        for node_id in team.engineer_panels.get(direction, set())
    }
    for group_nodes in ENGINEER_AUTO_REPAIR_GROUPS.values():
        missing_marks = sum(1 for node_id in group_nodes if node_id not in marked_nodes)
        if missing_marks == 1:
            return True
    return False


def _engineer_navigation_hints_from_proposals(
    proposals: list[RoleProposal],
) -> dict[str, Any] | None:
    """Handle engineer navigation hints from proposals.
    
    Args:
        proposals: Role proposals considered for arbitration.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `str`, `lower`, `_extract_directions_from_text`
        to keep validation, transformation, and state updates aligned.
    """
    strong_directions: list[str] = []
    soft_directions: list[str] = []
    prefer_surface = False
    for proposal in proposals:
        if proposal.role != Role.ENGINEER:
            continue
        for message in proposal.outgoing_messages:
            if message.to_role != Role.CAPTAIN:
                continue
            content = str(message.content)
            kind = str(message.kind).lower()
            directions = _extract_directions_from_text(content)
            if "surface" in kind or "surface" in content.lower():
                prefer_surface = True
            if kind in {"engineer_priority_repair_hint", "engineer_surface_hint"}:
                for direction in directions:
                    if direction not in strong_directions:
                        strong_directions.append(direction)
            elif kind == "engineer_route_hint":
                for direction in directions:
                    if direction not in soft_directions:
                        soft_directions.append(direction)
    ordered_directions = strong_directions + [
        direction for direction in soft_directions if direction not in strong_directions
    ]
    if not prefer_surface and not ordered_directions:
        return None
    return {
        "prefer_surface": prefer_surface,
        "directions": ordered_directions,
    }


def _extract_directions_from_text(text: str) -> list[str]:
    """Extract directions from text.
    
    Args:
        text: Text content used for parsing or prompt construction.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `findall`, `upper`, `append` to keep
        validation, transformation, and state updates aligned.
    """
    found: list[str] = []
    for direction in re.findall(r"\b([NSEW])\b", text.upper()):
        if direction not in found:
            found.append(direction)
    return found


def _retarget_navigation_with_engineer(
    *,
    game_state: Any,
    team_id: str,
    actions: list[ActionSpec],
    navigation: ActionSpec,
    priority_systems: set[str],
) -> list[ActionSpec] | None:
    """Handle retarget navigation with engineer.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Actions involved in this operation.
        navigation: Navigation used by this routine.
        priority_systems: Priority systems used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `next`, `list`, `upper` to keep validation,
        transformation, and state updates aligned.
    """
    team = game_state.teams[team_id]
    navigation_index = next(
        (
            index
            for index, action in enumerate(actions)
            if action.role == Role.CAPTAIN
            and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
        ),
        None,
    )
    if navigation_index is None:
        return None

    candidate = list(actions)
    candidate[navigation_index] = navigation
    engineer_index = next(
        (index for index, action in enumerate(candidate) if action.role == Role.ENGINEER),
        None,
    )
    if engineer_index is None:
        return None

    if navigation.action_type == ActionType.SURFACE:
        candidate[engineer_index] = ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={})
        return candidate

    direction = str(navigation.payload.get("direction", "")).upper()
    if direction not in ENGINEER_DIRECTIONS:
        return None

    current_engineer = candidate[engineer_index]
    current_track = (
        str(current_engineer.payload.get("track", "")).lower()
        if current_engineer.action_type == ActionType.MARK_BREAKDOWN
        else None
    )
    available_tracks = _available_engineer_tracks_for_direction(team=team, direction=direction)
    if not available_tracks:
        return None

    track_order = _rank_engineer_tracks_for_direction(
        team=team,
        direction=direction,
        available_tracks=available_tracks,
        priority_systems=priority_systems,
        preferred_track=current_track,
    )
    for track in track_order:
        adjusted = list(candidate)
        adjusted[engineer_index] = ActionSpec(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": track},
        )
        if _is_valid_action_set(game_state, team_id, adjusted):
            return adjusted
    return None


def _available_engineer_tracks_for_direction(*, team: Any, direction: str) -> list[str]:
    """Handle available engineer tracks for direction.
    
    Args:
        team: Team state object for the acting team.
        direction: Cardinal direction used for movement or panel selection.
    
    Returns:
        Ordered collection produced by this routine.
    """
    panel_marks = team.engineer_panels.get(direction, set())
    return [
        track
        for track in ENGINEER_TRACKS_BY_DIRECTION.get(direction, ())
        if any(
            node_id not in panel_marks
            for node_id in ENGINEER_TRACK_NODE_IDS_BY_DIRECTION.get(direction, {}).get(track, ())
        )
    ]


def _rank_engineer_tracks_for_direction(
    *,
    team: Any,
    direction: str,
    available_tracks: list[str],
    priority_systems: set[str],
    preferred_track: str | None,
) -> list[str]:
    """Handle rank engineer tracks for direction.
    
    Args:
        team: Team state object for the acting team.
        direction: Cardinal direction used for movement or panel selection.
        available_tracks: Collection of available tracks values.
        priority_systems: Priority systems used by this routine.
        preferred_track: Preferred track used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `set`, `sort`, `_simulate_engineer_mark_result`
        to keep validation, transformation, and state updates aligned.
    """
    baseline_blocked = set(team.engineer_blocked_systems)
    scored: list[tuple[tuple[int, int, int, int], str]] = []
    for track in available_tracks:
        blocked_after, completed_groups = _simulate_engineer_mark_result(
            team=team,
            direction=direction,
            track=track,
        )
        if blocked_after is None:
            continue
        newly_blocked = blocked_after - baseline_blocked
        score = (
            len(newly_blocked & priority_systems),
            len(blocked_after & priority_systems),
            len(blocked_after),
            -len(completed_groups),
        )
        scored.append((score, track))
    scored.sort(key=lambda item: (item[0], item[1]))
    ranked = [track for _, track in scored]
    if preferred_track and preferred_track in ranked:
        ranked.remove(preferred_track)
        ranked.insert(0, preferred_track)
    return ranked


def _promote_engineer_activity(
    game_state: Any,
    team_id: str,
    actions: list[ActionSpec],
    *,
    priority_systems: set[str],
) -> list[ActionSpec]:
    """Handle promote engineer activity.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Actions involved in this operation.
        priority_systems: Priority systems used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `_captain_navigation`, `upper`, `next` to keep
        validation, transformation, and state updates aligned.
    """
    if not priority_systems:
        return actions
    team = game_state.teams[team_id]
    navigation = _captain_navigation(actions)
    if navigation is None or navigation.action_type != ActionType.MOVE:
        return actions
    direction = str(navigation.payload.get("direction", "")).upper()
    if direction not in ENGINEER_DIRECTIONS:
        return actions

    engineer_index = next(
        (
            index
            for index, action in enumerate(actions)
            if action.role == Role.ENGINEER and action.action_type == ActionType.MARK_BREAKDOWN
        ),
        None,
    )
    if engineer_index is None:
        return actions
    current_engineer = actions[engineer_index]
    current_track = str(current_engineer.payload.get("track", "")).lower()

    available_tracks = _available_engineer_tracks_for_direction(team=team, direction=direction)
    if not available_tracks:
        return actions

    ranked_tracks = _rank_engineer_tracks_for_direction(
        team=team,
        direction=direction,
        available_tracks=available_tracks,
        priority_systems=priority_systems,
        preferred_track=None,
    )
    if not ranked_tracks:
        return actions
    best_track = ranked_tracks[0]
    if best_track == current_track:
        return actions

    candidate = list(actions)
    candidate[engineer_index] = ActionSpec(
        role=Role.ENGINEER,
        action_type=ActionType.MARK_BREAKDOWN,
        payload={"track": best_track},
    )
    if _is_valid_action_set(game_state, team_id, candidate):
        return candidate
    return actions


def _simulate_engineer_mark_result(
    *,
    team: Any,
    direction: str,
    track: str,
) -> tuple[set[str], set[str]] | tuple[None, None]:
    """Handle simulate engineer mark result.
    
    Args:
        team: Team state object for the acting team.
        direction: Cardinal direction used for movement or panel selection.
        track: Track used by this routine.
    
    Returns:
        Tuple with structured values produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `get`, `next`, `add` to keep validation,
        transformation, and state updates aligned.
    """
    panel_marks = {
        candidate_direction: set(team.engineer_panels.get(candidate_direction, set()))
        for candidate_direction in ENGINEER_DIRECTIONS
    }
    track_nodes = ENGINEER_TRACK_NODE_IDS_BY_DIRECTION.get(direction, {}).get(track, ())
    node_id = next(
        (candidate for candidate in track_nodes if candidate not in panel_marks.get(direction, set())),
        None,
    )
    if node_id is None:
        return (None, None)
    panel_marks[direction].add(node_id)

    completed_groups: set[str] = set()
    while True:
        marked_nodes = {
            mark
            for marks in panel_marks.values()
            for mark in marks
        }
        repaired = False
        for group_name, group_nodes in ENGINEER_AUTO_REPAIR_GROUPS.items():
            if all(group_node in marked_nodes for group_node in group_nodes):
                for group_node in group_nodes:
                    group_direction = group_node.split(".", maxsplit=1)[0]
                    panel_marks[group_direction].discard(group_node)
                completed_groups.add(group_name)
                repaired = True
        if not repaired:
            break

    marked_nodes = {
        mark
        for marks in panel_marks.values()
        for mark in marks
    }
    blocked_systems: set[str] = set()
    for engineer_track, systems in ENGINEER_TRACK_TO_SYSTEMS.items():
        if not systems:
            continue
        total_nodes = ENGINEER_TRACK_TOTAL_NODE_COUNTS.get(engineer_track, 0)
        if total_nodes <= 0:
            continue
        marks = sum(1 for mark in marked_nodes if ENGINEER_NODE_TRACK.get(mark) == engineer_track)
        if marks >= min(ENGINEER_BLOCKED_THRESHOLD, total_nodes):
            blocked_systems.update(systems)

    return blocked_systems, completed_groups


def _captain_priority_systems_from_proposals(proposals: list[RoleProposal]) -> set[str]:
    """Handle captain priority systems from proposals.
    
    Args:
        proposals: Role proposals considered for arbitration.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `next`,
        `_extract_priority_systems_from_messages`, `set` to keep validation, transformation, and
        state updates aligned.
    """
    captain = next((proposal for proposal in proposals if proposal.role == Role.CAPTAIN), None)
    if captain is None:
        return set()
    systems = _extract_priority_systems_from_messages(captain.outgoing_messages)
    if captain.action.action_type == ActionType.USE_TORPEDO:
        systems.add("torpedo")
    if captain.action.action_type == ActionType.USE_MINE:
        systems.add("mine")
    if captain.action.action_type == ActionType.USE_SILENCE:
        systems.add("silence")
    return systems


def _extract_priority_systems_from_messages(messages: list[Message]) -> set[str]:
    """Extract priority systems from messages.
    
    Args:
        messages: Messages to route between role inboxes.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `set`, `lower`, `add` to keep validation,
        transformation, and state updates aligned.
    """
    systems: set[str] = set()
    keywords = ("torpedo", "mine", "silence", "sonar", "drone")
    for message in messages:
        blob = f"{message.kind} {message.content}".lower()
        for keyword in keywords:
            if keyword in blob:
                systems.add(keyword)
    return systems


def _promote_captain_activity(
    game_state: Any,
    team_id: str,
    actions: list[ActionSpec],
) -> list[ActionSpec]:
    """Handle promote captain activity.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Actions involved in this operation.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `list`, `_enemy_pursuit_corridor_scores`,
        `_captain_navigation` to keep validation, transformation, and state updates aligned.
    """
    promoted = list(actions)
    team = game_state.teams[team_id]
    enemy = game_state.teams[game_state.opposing_team_id(team_id)]
    game_map = game_state.game_map
    pursuit_corridor = _enemy_pursuit_corridor_scores(team=team, game_map=game_map)
    navigation = _captain_navigation(promoted)
    if navigation is None:
        return promoted
    surface_turn = navigation.action_type == ActionType.SURFACE

    has_trigger = any(
        action.role == Role.CAPTAIN and action.action_type == ActionType.TRIGGER_MINE
        for action in promoted
    )
    if not has_trigger and "mine" not in team.engineer_blocked_systems and team.mines:
        for target in _preferred_trigger_targets(team=team, pursuit_corridor=pursuit_corridor):
            if not _should_trigger_mine_now(
                target=target,
                team=team,
                enemy=enemy,
                pursuit_corridor=pursuit_corridor,
            ):
                continue
            candidate = [
                *promoted,
                ActionSpec(
                    role=Role.CAPTAIN,
                    action_type=ActionType.TRIGGER_MINE,
                    payload={"target_x": target.x, "target_y": target.y},
                ),
            ]
            if _is_valid_action_set(game_state, team_id, candidate):
                promoted = candidate
                break

    if surface_turn or _activation_slot_occupied(promoted):
        return promoted

    for special in _captain_activation_candidates(
        team=team,
        enemy=enemy,
        game_map=game_map,
        navigation=navigation,
        turn_index=int(getattr(game_state, "turn_index", 0)),
        actions=promoted,
        pursuit_corridor=pursuit_corridor,
    ):
        candidate = [*promoted, special]
        if _is_valid_action_set(game_state, team_id, candidate):
            return candidate

    return promoted


def _promote_first_mate_activity(
    game_state: Any,
    team_id: str,
    actions: list[ActionSpec],
) -> list[ActionSpec]:
    """Handle promote first mate activity.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Actions involved in this operation.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `list`, `_captain_navigation`, `next` to keep
        validation, transformation, and state updates aligned.
    """
    promoted = list(actions)
    team = game_state.teams[team_id]
    game_map = game_state.game_map
    navigation = _captain_navigation(promoted)
    surface_turn = navigation is not None and navigation.action_type == ActionType.SURFACE

    idx = next((i for i, action in enumerate(promoted) if action.role == Role.FIRST_MATE), None)
    current = (
        promoted[idx]
        if idx is not None
        else ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={})
    )
    external_activation = any(
        i != idx and action.action_type in SYSTEM_ACTIVATION_ACTIONS
        for i, action in enumerate(promoted)
    )
    replacement = _select_first_mate_action(
        team=team,
        game_map=game_map,
        turn_index=int(getattr(game_state, "turn_index", 0)),
        actions=promoted,
        current=current,
        surface_turn=surface_turn,
        activation_slot_taken=external_activation,
    )
    if (
        replacement.action_type == current.action_type
        and dict(replacement.payload) == dict(current.payload)
    ):
        return promoted

    candidate = list(promoted)
    if idx is None:
        candidate.append(replacement)
    else:
        candidate[idx] = replacement
    if _is_valid_action_set(game_state, team_id, candidate):
        return candidate
    return promoted


def _captain_navigation(actions: list[ActionSpec]) -> ActionSpec | None:
    """Handle captain navigation.
    
    Args:
        actions: Actions involved in this operation.
    
    Returns:
        Action specification data generated from the current inputs.
    """
    return next(
        (
            action
            for action in actions
            if action.role == Role.CAPTAIN
            and action.action_type in {ActionType.MOVE, ActionType.SURFACE}
        ),
        None,
    )


def _activation_slot_occupied(actions: list[ActionSpec]) -> bool:
    """Handle activation slot occupied.
    
    Args:
        actions: Actions involved in this operation.
    
    Returns:
        True when the condition holds; otherwise False.
    """
    return any(action.action_type in SYSTEM_ACTIVATION_ACTIONS for action in actions)


def _select_first_mate_action(
    *,
    team: Any,
    game_map: Any,
    turn_index: int,
    actions: list[ActionSpec],
    current: ActionSpec,
    surface_turn: bool,
    activation_slot_taken: bool,
) -> ActionSpec:
    """Handle select first mate action.
    
    Args:
        team: Team state object for the acting team.
        game_map: Map object used for bounds and terrain checks.
        turn_index: Current turn index used for temporal filtering.
        actions: Actions involved in this operation.
        current: Current value before applying the operation.
        surface_turn: Surface turn used by this routine.
        activation_slot_taken: Activation slot taken used by this routine.
    
    Returns:
        Action specification data generated from the current inputs.
    
    Notes:
        Important flow: this routine coordinates `_preferred_charge_action`,
        `_first_mate_activation_candidate`, `lower` to keep validation, transformation, and
        state updates aligned.
    """
    preferred_charge = _preferred_charge_action(
        team,
        game_map=game_map,
        turn_index=turn_index,
        actions=actions,
    )
    if surface_turn:
        return preferred_charge or current

    activation_candidate = (
        None
        if activation_slot_taken
        else _first_mate_activation_candidate(
            team=team,
            game_map=game_map,
            turn_index=turn_index,
        )
    )
    if current.action_type == ActionType.NOOP:
        return activation_candidate or preferred_charge or current
    if current.action_type == ActionType.CHARGE_SYSTEM:
        if activation_candidate is not None:
            return activation_candidate
        system = str(current.payload.get("system", "")).lower()
        threshold = SYSTEM_THRESHOLDS.get(system)
        if threshold is not None and int(team.systems.get(system, 0)) < threshold:
            return current
        return preferred_charge or ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.NOOP,
            payload={},
        )
    if current.action_type in {ActionType.USE_DRONE, ActionType.USE_SONAR}:
        return current
    return activation_candidate or preferred_charge or current


def _promote_radio_tracking(
    game_state: Any,
    team_id: str,
    actions: list[ActionSpec],
) -> list[ActionSpec]:
    """Handle promote radio tracking.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Actions involved in this operation.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `next`, `list`, `ActionSpec` to keep
        validation, transformation, and state updates aligned.
    """
    radio_index = next(
        (
            index
            for index, action in enumerate(actions)
            if action.role == Role.RADIO_OPERATOR
        ),
        None,
    )
    if radio_index is None:
        return actions
    if actions[radio_index].action_type == ActionType.TRACK_ENEMY:
        return actions
    if not any(
        action.role == Role.FIRST_MATE and action.action_type in {ActionType.USE_SONAR, ActionType.USE_DRONE}
        for action in actions
    ):
        return actions

    team = game_state.teams[team_id]
    payload: dict[str, Any] = {}
    try:
        sector = int(getattr(team, "enemy_surface_sector", 0) or 0)
    except (TypeError, ValueError):
        sector = 0
    if sector in {1, 2, 3, 4}:
        payload["sector"] = sector

    candidate = list(actions)
    candidate[radio_index] = ActionSpec(
        role=Role.RADIO_OPERATOR,
        action_type=ActionType.TRACK_ENEMY,
        payload=payload,
    )
    if _is_valid_action_set(game_state, team_id, candidate):
        return candidate
    if payload:
        candidate[radio_index] = ActionSpec(
            role=Role.RADIO_OPERATOR,
            action_type=ActionType.TRACK_ENEMY,
            payload={},
        )
        if _is_valid_action_set(game_state, team_id, candidate):
            return candidate
    return actions


def _preferred_charge_action(
    team: Any,
    *,
    game_map: Any,
    turn_index: int,
    actions: list[ActionSpec],
) -> ActionSpec | None:
    """Handle preferred charge action.
    
    Args:
        team: Team state object for the acting team.
        game_map: Map object used for bounds and terrain checks.
        turn_index: Current turn index used for temporal filtering.
        actions: Actions involved in this operation.
    
    Returns:
        Action specification data generated from the current inputs.
    
    Notes:
        Important flow: this routine coordinates `_strategic_charge_priority`, `set`, `get` to
        keep validation, transformation, and state updates aligned.
    """
    priority = _strategic_charge_priority(
        team=team,
        game_map=game_map,
        turn_index=turn_index,
        actions=actions,
    )
    blocked = set(team.engineer_blocked_systems)
    for system in priority:
        if system in blocked:
            continue
        if team.systems.get(system, 0) < SYSTEM_THRESHOLDS[system]:
            return ActionSpec(
                role=Role.FIRST_MATE,
                action_type=ActionType.CHARGE_SYSTEM,
                payload={"system": system},
            )
    for system in priority:
        if team.systems.get(system, 0) < SYSTEM_THRESHOLDS[system]:
            return ActionSpec(
                role=Role.FIRST_MATE,
                action_type=ActionType.CHARGE_SYSTEM,
                payload={"system": system},
            )
    return None


def _strategic_charge_priority(
    *,
    team: Any,
    game_map: Any,
    turn_index: int,
    actions: list[ActionSpec],
) -> tuple[str, ...]:
    # Explicit "need soon" scoring for next ~2-3 turns.
    """Handle strategic charge priority.
    
    Args:
        team: Team state object for the acting team.
        game_map: Map object used for bounds and terrain checks.
        turn_index: Current turn index used for temporal filtering.
        actions: Actions involved in this operation.
    
    Returns:
        Tuple with structured values produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `max`, `sum`, `_recent_intel_types` to keep
        validation, transformation, and state updates aligned.
    """
    hypotheses = max(1, len(team.enemy_hypotheses))
    max_panel_fill = max(
        (len(team.engineer_panels.get(direction, set())) for direction in ENGINEER_DIRECTIONS),
        default=0,
    )
    total_panel_marks = sum(
        len(team.engineer_panels.get(direction, set())) for direction in ENGINEER_DIRECTIONS
    )
    high_engineer_pressure = max_panel_fill >= 3 or total_panel_marks >= 10
    recent_types = _recent_intel_types(team=team, turn_index=turn_index, window=3)

    legal_moves = _count_legal_moves(team=team, game_map=game_map)
    torpedo_soon = hypotheses <= 8 or int(getattr(team, "health", 4)) <= 2
    mine_soon = len(team.mines) < 2 and 4 <= hypotheses <= 20
    intel_soon = hypotheses >= 9
    silence_soon = high_engineer_pressure or legal_moves <= 2

    need_soon: dict[str, float] = {
        "torpedo": 2.6 if torpedo_soon else 1.1,
        "mine": 3.0 if mine_soon else 1.3,
        "drone": 2.4 if intel_soon else 1.0,
        "sonar": 2.2 if intel_soon else 1.0,
        "silence": 2.3 if silence_soon else 0.9,
    }

    # If captain used/queued a system this turn, recharge pressure increases.
    if _captain_used_action(actions, ActionType.USE_TORPEDO):
        need_soon["torpedo"] += 1.6
    if _captain_used_action(actions, ActionType.USE_MINE):
        need_soon["mine"] += 1.4
    if _captain_used_action(actions, ActionType.USE_SILENCE):
        need_soon["silence"] += 1.8

    if team.enemy_surface_sector in {1, 2, 3, 4}:
        need_soon["drone"] += 0.8
    if "drone" in recent_types:
        need_soon["drone"] -= 0.3
    if "sonar" in recent_types:
        need_soon["sonar"] -= 0.2

    scores: list[tuple[float, str]] = []
    for system in SYSTEM_THRESHOLDS:
        remaining = max(0, SYSTEM_THRESHOLDS[system] - int(team.systems.get(system, 0)))
        if remaining == 0:
            score = -100.0
        else:
            score = need_soon.get(system, 1.0) / float(remaining)
        scores.append((score, system))

    scores.sort(key=lambda item: (item[0], _system_priority_tiebreak(item[1])), reverse=True)
    return tuple(system for _, system in scores)


def _system_priority_tiebreak(system: str) -> int:
    """Handle system priority tiebreak.
    
    Args:
        system: System used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    order = {"torpedo": 5, "mine": 4, "drone": 3, "sonar": 2, "silence": 1}
    return order.get(system, 0)


def _captain_used_action(actions: list[ActionSpec], action_type: ActionType) -> bool:
    """Handle captain used action.
    
    Args:
        actions: Actions involved in this operation.
        action_type: Action type used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    """
    return any(
        action.role == Role.CAPTAIN and action.action_type == action_type
        for action in actions
    )


def _effective_system_charge(
    *,
    team: Any,
    actions: list[ActionSpec],
    system: str,
) -> int:
    """Return effective same-turn system charge for captain planning.

    Args:
        team: Team state object for the acting team.
        actions: Actions involved in this operation.
        system: System name to evaluate.

    Returns:
        Effective system charge after accounting for a same-turn charge action.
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


def _count_legal_moves(*, team: Any, game_map: Any) -> int:
    """Handle count legal moves.
    
    Args:
        team: Team state object for the acting team.
        game_map: Map object used for bounds and terrain checks.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `compute_next_position`, `in_bounds`, `blocked`
        to keep validation, transformation, and state updates aligned.
    """
    legal = 0
    for direction in DIRECTION_DELTAS:
        candidate = compute_next_position(team.position, direction)
        if (
            game_map.in_bounds(candidate)
            and not game_map.blocked(candidate)
            and candidate not in team.trail
            and candidate not in team.mines
        ):
            legal += 1
    return legal


def _recent_intel_types(*, team: Any, turn_index: int, window: int) -> set[str]:
    """Handle recent intel types.
    
    Args:
        team: Team state object for the acting team.
        turn_index: Current turn index used for temporal filtering.
        window: Window used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `max`, `set`, `lower` to keep validation,
        transformation, and state updates aligned.
    """
    min_turn = max(0, turn_index - window)
    types: set[str] = set()
    for intel in team.intel:
        try:
            intel_turn = int(intel.get("turn", -1))
        except (TypeError, ValueError):
            continue
        if intel_turn < min_turn:
            continue
        intel_type = str(intel.get("type", "")).lower()
        if intel_type:
            types.add(intel_type)
    return types


def _first_mate_activation_candidate(
    *,
    team: Any,
    game_map: Any,
    turn_index: int,
) -> ActionSpec | None:
    """Handle first mate activation candidate.
    
    Args:
        team: Team state object for the acting team.
        game_map: Map object used for bounds and terrain checks.
        turn_index: Current turn index used for temporal filtering.
    
    Returns:
        Action specification data generated from the current inputs.
    
    Notes:
        Important flow: this routine coordinates `set`, `max`, `_recent_intel_types` to keep
        validation, transformation, and state updates aligned.
    """
    blocked = set(team.engineer_blocked_systems)
    hypotheses = max(1, len(team.enemy_hypotheses))
    recent_types = _recent_intel_types(team=team, turn_index=turn_index, window=2)
    drone_staleness = _turns_since_intel_type(
        team=team,
        intel_type="drone",
        turn_index=turn_index,
    )
    sonar_staleness = _turns_since_intel_type(
        team=team,
        intel_type="sonar",
        turn_index=turn_index,
    )

    prefer_drone = team.enemy_surface_sector in {1, 2, 3, 4} or hypotheses >= 10
    prefer_sonar = hypotheses < 10 and "sonar" not in recent_types
    torpedo_nearly_ready = int(team.systems.get("torpedo", 0)) >= (SYSTEM_THRESHOLDS["torpedo"] - 1)
    tight_tracking = hypotheses <= 5
    intel_can_wait = drone_staleness < 4 and sonar_staleness < 4
    if torpedo_nearly_ready and tight_tracking and intel_can_wait:
        # Hold drone/sonar briefly to finish strike preparation and use intel later from a better position.
        return None

    if (
        prefer_drone
        and "drone" not in blocked
        and team.systems.get("drone", 0) >= SYSTEM_THRESHOLDS["drone"]
    ):
        sector = _preferred_drone_sector(team=team, game_map=game_map)
        return ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.USE_DRONE,
            payload={"sector": sector},
        )
    if (
        prefer_sonar
        and "sonar" not in blocked
        and team.systems.get("sonar", 0) >= SYSTEM_THRESHOLDS["sonar"]
    ):
        return ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.USE_SONAR,
            payload={},
        )
    if (
        "drone" not in blocked
        and team.systems.get("drone", 0) >= SYSTEM_THRESHOLDS["drone"]
    ):
        sector = _preferred_drone_sector(team=team, game_map=game_map)
        return ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.USE_DRONE,
            payload={"sector": sector},
        )
    if (
        "sonar" not in blocked
        and team.systems.get("sonar", 0) >= SYSTEM_THRESHOLDS["sonar"]
    ):
        return ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.USE_SONAR,
            payload={},
        )
    return None


def _preferred_drone_sector(*, team: Any, game_map: Any) -> int:
    """Handle preferred drone sector.
    
    Args:
        team: Team state object for the acting team.
        game_map: Map object used for bounds and terrain checks.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `int`, `_sector_for_position` to keep
        validation, transformation, and state updates aligned.
    """
    surface_sector = team.enemy_surface_sector
    if surface_sector in {1, 2, 3, 4}:
        return int(surface_sector)

    counts = {1: 0, 2: 0, 3: 0, 4: 0}
    for hypothesis in team.enemy_hypotheses:
        counts[_sector_for_position(hypothesis, game_map)] += 1
    best_sector, best_count = 1, -1
    for sector in (1, 2, 3, 4):
        if counts[sector] > best_count:
            best_sector = sector
            best_count = counts[sector]
    return best_sector


def _captain_activation_candidates(
    *,
    team: Any,
    enemy: Any,
    game_map: Any,
    navigation: ActionSpec,
    turn_index: int,
    actions: list[ActionSpec],
    pursuit_corridor: dict[Position, float],
) -> list[ActionSpec]:
    """Handle captain activation candidates.
    
    Args:
        team: Team state object for the acting team.
        enemy: Enemy used by this routine.
        game_map: Map object used for bounds and terrain checks.
        navigation: Navigation used by this routine.
        turn_index: Current turn index used for temporal filtering.
        pursuit_corridor: Mapping that provides pursuit corridor data.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `set`, `len`, `sorted` to keep validation,
        transformation, and state updates aligned.
    """
    candidates: list[ActionSpec] = []
    blocked = set(team.engineer_blocked_systems)

    hypotheses = len(team.enemy_hypotheses)
    if (
        _should_fire_torpedo(
            team=team,
            enemy=enemy,
            hypothesis_count=hypotheses,
            turn_index=turn_index,
            pursuit_corridor=pursuit_corridor,
        )
        and "torpedo" not in blocked
        and _effective_system_charge(team=team, actions=actions, system="torpedo")
        >= SYSTEM_THRESHOLDS["torpedo"]
    ):
        for target in _preferred_torpedo_targets(team=team, game_map=game_map)[:12]:
            candidates.append(
                ActionSpec(
                    role=Role.CAPTAIN,
                    action_type=ActionType.USE_TORPEDO,
                    payload={"target_x": target.x, "target_y": target.y},
                )
            )

    if (
        "mine" not in blocked
        and _effective_system_charge(team=team, actions=actions, system="mine")
        >= SYSTEM_THRESHOLDS["mine"]
    ):
        for target in _mine_targets_valid_before_and_after_move(
            team=team,
            game_map=game_map,
            navigation=navigation,
        ):
            candidates.append(
                ActionSpec(
                    role=Role.CAPTAIN,
                    action_type=ActionType.USE_MINE,
                    payload={"target_x": target.x, "target_y": target.y},
                )
            )
            break

    if (
        "silence" not in blocked
        and _effective_system_charge(team=team, actions=actions, system="silence")
        >= SYSTEM_THRESHOLDS["silence"]
    ):
        candidates.extend(
            _silence_actions_after_move(
                team=team,
                game_map=game_map,
                navigation=navigation,
            )
        )

    return sorted(
        candidates,
        key=lambda candidate: _captain_activation_score(
            action=candidate,
            team=team,
            enemy=enemy,
            game_map=game_map,
            turn_index=turn_index,
            pursuit_corridor=pursuit_corridor,
        ),
        reverse=True,
    )


def _should_fire_torpedo(
    *,
    team: Any,
    enemy: Any,
    hypothesis_count: int,
    turn_index: int,
    pursuit_corridor: dict[Position, float] | None = None,
) -> bool:
    # Torpedo can be held for better positioning, but not indefinitely.
    # The longer we hold and the narrower uncertainty gets, the stronger the push to fire.
    """Return whether fire torpedo.
    
    Args:
        team: Team state object for the acting team.
        enemy: Enemy used by this routine.
        hypothesis_count: Hypothesis count used by this routine.
        turn_index: Current turn index used for temporal filtering.
        pursuit_corridor: Mapping that provides pursuit corridor data.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `_turns_since_intel_type`,
        `_minefield_ambush_signal`, `int` to keep validation, transformation, and state updates
        aligned.
    """
    turns_since_torpedo = _turns_since_intel_type(
        team=team,
        intel_type="torpedo",
        turn_index=turn_index,
    )
    if int(getattr(enemy, "health", 4)) <= 2 and hypothesis_count <= 16:
        return True
    if hypothesis_count <= 4:
        return True
    if hypothesis_count <= 8:
        # High-confidence lock: do not over-hold torpedo.
        return True
    if hypothesis_count <= 10:
        return True
    if hypothesis_count <= 12 and turns_since_torpedo >= 1:
        return True
    if hypothesis_count <= 15 and turns_since_torpedo >= 2:
        return True
    if team.enemy_surface_sector in {1, 2, 3, 4} and hypothesis_count <= 18 and turns_since_torpedo >= 1:
        return True
    best_ambush, total_ambush = _minefield_ambush_signal(
        team=team,
        pursuit_corridor=pursuit_corridor or {},
    )
    if hypothesis_count <= 12 and best_ambush >= 0.32:
        return True
    if hypothesis_count <= 10 and total_ambush >= 0.85:
        return True
    return False


def _captain_activation_score(
    *,
    action: ActionSpec,
    team: Any,
    enemy: Any,
    game_map: Any,
    turn_index: int,
    pursuit_corridor: dict[Position, float],
) -> float:
    """Handle captain activation score.
    
    Args:
        action: Action payload for the current operation.
        team: Team state object for the acting team.
        enemy: Enemy used by this routine.
        game_map: Map object used for bounds and terrain checks.
        turn_index: Current turn index used for temporal filtering.
        pursuit_corridor: Mapping that provides pursuit corridor data.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `set`, `Position`, `max` to keep validation,
        transformation, and state updates aligned.
    """
    hypotheses = set(team.enemy_hypotheses)
    if action.action_type == ActionType.USE_TORPEDO:
        target = Position(
            x=int(action.payload.get("target_x", -999)),
            y=int(action.payload.get("target_y", -999)),
        )
        total_hyp = max(1, len(hypotheses))
        direct_hits = sum(
            1 for hyp in hypotheses if _mine_explosion_damage(target=target, position=hyp) >= 2
        )
        adjacent_hits = sum(
            1 for hyp in hypotheses if _mine_explosion_damage(target=target, position=hyp) == 1
        )
        blast_hits = direct_hits + adjacent_hits
        expected_blast_damage = _expected_hypothesis_blast_damage(
            target=target,
            hypotheses=hypotheses,
        )
        damage_confidence = min(1.0, expected_blast_damage / 2.0)
        blast_coverage = float(blast_hits) / float(total_hyp)
        local_density = sum(1 for hyp in hypotheses if _manhattan(hyp, target) <= 1)
        near_density = sum(1 for hyp in hypotheses if _manhattan(hyp, target) <= 2)

        open_cells = sum(
            1
            for y in range(game_map.height)
            for x in range(game_map.width)
            if not game_map.blocked(Position(x=x, y=y))
        )
        reveal_cells = sum(
            1
            for y in range(game_map.height)
            for x in range(game_map.width)
            if (
                not game_map.blocked(Position(x=x, y=y))
                and _manhattan(Position(x=x, y=y), target) <= 4
            )
        )
        reveal_specificity = 1.0 - (float(reveal_cells) / float(max(1, open_cells)))
        best_ambush, total_ambush = _minefield_ambush_signal(
            team=team,
            pursuit_corridor=pursuit_corridor,
        )
        lure_bonus = min(22.0, best_ambush * 24.0 + total_ambush * 4.0)
        reveal_penalty = reveal_specificity * max(3.0, 12.0 - min(8.0, lure_bonus * 0.5))
        turns_since_torpedo = _turns_since_intel_type(
            team=team,
            intel_type="torpedo",
            turn_index=turn_index,
        )
        urgency_bonus = min(20.0, float(turns_since_torpedo) * 2.8)
        finisher_bonus = (
            35.0 if int(getattr(enemy, "health", 4)) <= 2 and expected_blast_damage >= 0.75 else 0.0
        )
        minefield_setup_penalty = 0.0
        if int(len(team.mines)) == 0 and total_hyp >= 10 and damage_confidence < 0.45:
            minefield_setup_penalty = 8.0 - damage_confidence * 6.0

        return (
            46.0
            + damage_confidence * 56.0
            + blast_coverage * 24.0
            + (float(near_density) / float(total_hyp)) * 16.0
            + (float(local_density) / float(total_hyp)) * 6.0
            + urgency_bonus
            + finisher_bonus
            + lure_bonus
            - reveal_penalty
            - minefield_setup_penalty
        )

    if action.action_type == ActionType.USE_MINE:
        target = Position(
            x=int(action.payload.get("target_x", -999)),
            y=int(action.payload.get("target_y", -999)),
        )
        hypothesis_count = max(1, len(hypotheses))
        splash_coverage = sum(
            1 for hyp in hypotheses if _mine_explosion_damage(target=target, position=hyp) > 0
        )
        expected_blast_damage = _expected_hypothesis_blast_damage(
            target=target,
            hypotheses=hypotheses,
        )
        nearby_density = sum(1 for hyp in hypotheses if _manhattan(hyp, target) <= 2)
        corridor_density = _mine_corridor_coverage(
            target=target,
            pursuit_corridor=pursuit_corridor,
        )
        mine_count = int(len(team.mines))
        deployment_bonus = (
            16.0
            if mine_count == 0
            else 10.0
            if mine_count == 1
            else 5.0
            if mine_count == 2
            else 1.0
        )
        medium_uncertainty_bonus = 12.0 if 4 <= hypothesis_count <= 20 else 0.0
        existing_mine_penalty = float(mine_count) * 0.35
        return (
            42.0
            + expected_blast_damage * 14.0
            + (float(splash_coverage) / float(hypothesis_count)) * 14.0
            + float(nearby_density) * 1.4
            + corridor_density * 18.0
            + deployment_bonus
            + medium_uncertainty_bonus
            - existing_mine_penalty
        )

    if action.action_type == ActionType.USE_SILENCE:
        distance = int(action.payload.get("distance", 0))
        direction = str(action.payload.get("direction", "")).upper()
        projected = team.position
        for _ in range(distance):
            projected = compute_next_position(projected, direction)
        options = sum(
            1
            for d in DIRECTION_DELTAS
            if (
                game_map.in_bounds(compute_next_position(projected, d))
                and not game_map.blocked(compute_next_position(projected, d))
                )
        )
        mobility_gain = float(options)
        return 36.0 + float(distance) * 2.2 + mobility_gain * 1.5

    return 0.0


def _turns_since_intel_type(
    *,
    team: Any,
    intel_type: str,
    turn_index: int,
) -> int:
    """Handle turns since intel type.
    
    Args:
        team: Team state object for the acting team.
        intel_type: Intel type used by this routine.
        turn_index: Current turn index used for temporal filtering.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `max`, `lower`, `int` to keep validation,
        transformation, and state updates aligned.
    """
    last_turn: int | None = None
    for intel in team.intel:
        if str(intel.get("type", "")).lower() != intel_type:
            continue
        try:
            intel_turn = int(intel.get("turn", -1))
        except (TypeError, ValueError):
            continue
        if intel_turn > turn_index:
            continue
        if last_turn is None or intel_turn > last_turn:
            last_turn = intel_turn
    if last_turn is None:
        return turn_index + 1
    return max(0, turn_index - last_turn)


def _preferred_torpedo_targets(*, team: Any, game_map: Any) -> list[Position]:
    """Handle preferred torpedo targets.
    
    Args:
        team: Team state object for the acting team.
        game_map: Map object used for bounds and terrain checks.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `range`, `set`, `sorted` to keep validation,
        transformation, and state updates aligned.
    """
    origin = team.position
    candidates: list[Position] = []
    for y in range(game_map.height):
        for x in range(game_map.width):
            point = Position(x=x, y=y)
            if game_map.blocked(point):
                continue
            if abs(origin.x - x) + abs(origin.y - y) <= 4:
                candidates.append(point)

    hypotheses = set(team.enemy_hypotheses)
    if hypotheses:
        return sorted(
            candidates,
            key=lambda point: (
                -_expected_hypothesis_blast_damage(
                    target=point,
                    hypotheses=hypotheses,
                ),
                -sum(
                    1
                    for hyp in hypotheses
                    if _mine_explosion_damage(target=point, position=hyp) > 0
                ),
                -sum(
                    1
                    for hyp in hypotheses
                    if _mine_explosion_damage(target=point, position=hyp) >= 2
                ),
                _manhattan(point, origin),
                point.y,
                point.x,
            ),
        )

    if team.enemy_surface_sector in {1, 2, 3, 4}:
        sector = int(team.enemy_surface_sector)
        return sorted(
            [point for point in candidates if _sector_for_position(point, game_map) == sector],
            key=lambda point: (_manhattan(point, origin), point.y, point.x),
        )

    return []


def _mine_targets_valid_before_and_after_move(
    *,
    team: Any,
    game_map: Any,
    navigation: ActionSpec,
) -> list[Position]:
    """Handle mine targets valid before and after move.
    
    Args:
        team: Team state object for the acting team.
        game_map: Map object used for bounds and terrain checks.
        navigation: Navigation used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `upper`, `compute_next_position`, `set` to keep
        validation, transformation, and state updates aligned.
    """
    if navigation.action_type != ActionType.MOVE:
        return []
    move_direction = str(navigation.payload.get("direction", "")).upper()
    if move_direction not in DIRECTION_DELTAS:
        return []

    origin = team.position
    destination = compute_next_position(origin, move_direction)
    if not game_map.in_bounds(destination) or game_map.blocked(destination):
        return []

    hypotheses = set(team.enemy_hypotheses)
    trail_after_move = set(team.trail)
    trail_after_move.add(destination)
    result: list[Position] = []
    for direction in DIRECTION_DELTAS:
        target = compute_next_position(destination, direction)
        if not game_map.in_bounds(target) or game_map.blocked(target):
            continue
        if target in team.trail or target in team.mines:
            continue
        if target in trail_after_move:
            continue
        result.append(target)

    return sorted(
        result,
        key=lambda point: (
            -_expected_hypothesis_blast_damage(
                target=point,
                hypotheses=hypotheses,
            ),
            -sum(
                1
                for hyp in hypotheses
                if _mine_explosion_damage(target=point, position=hyp) > 0
            ),
            min((_manhattan(point, hyp) for hyp in hypotheses), default=99),
            _manhattan(point, origin),
            point.y,
            point.x,
        ),
    )


def _silence_actions_after_move(
    *,
    team: Any,
    game_map: Any,
    navigation: ActionSpec,
) -> list[ActionSpec]:
    """Handle silence actions after move.
    
    Args:
        team: Team state object for the acting team.
        game_map: Map object used for bounds and terrain checks.
        navigation: Navigation used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `upper`, `compute_next_position`, `list` to
        keep validation, transformation, and state updates aligned.
    """
    if navigation.action_type != ActionType.MOVE:
        return []
    move_direction = str(navigation.payload.get("direction", "")).upper()
    if move_direction not in DIRECTION_DELTAS:
        return []
    start = compute_next_position(team.position, move_direction)
    if not game_map.in_bounds(start) or game_map.blocked(start):
        return []

    projected_trail = list(team.trail)
    projected_trail.append(start)
    direction_order = [move_direction, *[d for d in DIRECTION_DELTAS if d != move_direction]]
    candidates: list[ActionSpec] = []
    for distance in (4, 3, 2, 1):
        for direction in direction_order:
            if _silence_path_is_clear(
                start=start,
                direction=direction,
                distance=distance,
                game_map=game_map,
                trail=projected_trail,
                mines=team.mines,
            ):
                candidates.append(
                    ActionSpec(
                        role=Role.CAPTAIN,
                        action_type=ActionType.USE_SILENCE,
                        payload={"direction": direction, "distance": distance},
                    )
                )
    return candidates


def _silence_path_is_clear(
    *,
    start: Position,
    direction: str,
    distance: int,
    game_map: Any,
    trail: list[Position],
    mines: set[Position],
) -> bool:
    """Handle silence path is clear.
    
    Args:
        start: Start used by this routine.
        direction: Cardinal direction used for movement or panel selection.
        distance: Distance parameter for movement, sonar, or silence behavior.
        game_map: Map object used for bounds and terrain checks.
        trail: Collection of trail values.
        mines: Mines used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `set`, `range`, `compute_next_position` to keep
        validation, transformation, and state updates aligned.
    """
    point = start
    visited = set(trail)
    for _ in range(distance):
        point = compute_next_position(point, direction)
        if not game_map.in_bounds(point) or game_map.blocked(point):
            return False
        if point in visited or point in mines:
            return False
        visited.add(point)
    return True


def _preferred_trigger_targets_with_corridor(
    *,
    team: Any,
    hypotheses: set[Position],
    pursuit_corridor: dict[Position, float],
) -> list[Position]:
    """Handle preferred trigger targets with corridor.
    
    Args:
        team: Team state object for the acting team.
        hypotheses: Hypotheses used by this routine.
        pursuit_corridor: Mapping that provides pursuit corridor data.
    
    Returns:
        Ordered collection produced by this routine.
    """
    return sorted(
        team.mines,
        key=lambda mine: (
            -sum(
                _mine_explosion_damage(target=mine, position=hyp)
                for hyp in hypotheses
            ),
            -_mine_corridor_coverage(target=mine, pursuit_corridor=pursuit_corridor),
            mine.y,
            mine.x,
        ),
    )


def _preferred_trigger_targets(
    *,
    team: Any,
    pursuit_corridor: dict[Position, float] | None = None,
) -> list[Position]:
    """Handle preferred trigger targets.
    
    Args:
        team: Team state object for the acting team.
        pursuit_corridor: Mapping that provides pursuit corridor data.
    
    Returns:
        Ordered collection produced by this routine.
    """
    hypotheses = set(team.enemy_hypotheses)
    return _preferred_trigger_targets_with_corridor(
        team=team,
        hypotheses=hypotheses,
        pursuit_corridor=pursuit_corridor or {},
    )


def _should_trigger_mine_now(
    *,
    target: Position,
    team: Any,
    enemy: Any,
    pursuit_corridor: dict[Position, float],
) -> bool:
    """Return whether trigger mine now.
    
    Args:
        target: Target value or entity for the operation.
        team: Team state object for the acting team.
        enemy: Enemy used by this routine.
        pursuit_corridor: Mapping that provides pursuit corridor data.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `set`, `_expected_hypothesis_blast_damage`,
        `sum` to keep validation, transformation, and state updates aligned.
    """
    hypotheses = set(team.enemy_hypotheses)
    if not hypotheses:
        return False
    expected_damage = _expected_hypothesis_blast_damage(
        target=target,
        hypotheses=hypotheses,
    )
    if expected_damage >= 1.0:
        return True
    if int(getattr(enemy, "health", 4)) <= 2 and expected_damage >= 0.55:
        return True
    direct_hits = sum(
        1 for hyp in hypotheses if _mine_explosion_damage(target=target, position=hyp) >= 2
    )
    adjacent_hits = sum(
        1 for hyp in hypotheses if _mine_explosion_damage(target=target, position=hyp) == 1
    )
    if direct_hits >= 1:
        return True
    if adjacent_hits >= 1:
        return True
    if int(getattr(enemy, "health", 4)) <= 2 and adjacent_hits >= 1:
        return True
    corridor_score = _mine_corridor_coverage(target=target, pursuit_corridor=pursuit_corridor)
    return len(hypotheses) <= 12 and corridor_score >= 0.65


def _enemy_pursuit_corridor_scores(
    *,
    team: Any,
    game_map: Any,
    horizon: int = 4,
) -> dict[Position, float]:
    """Handle enemy pursuit corridor scores.
    
    Args:
        team: Team state object for the acting team.
        game_map: Map object used for bounds and terrain checks.
        horizon: Horizon used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `set`, `float`, `range` to keep validation,
        transformation, and state updates aligned.
    """
    hypotheses = set(team.enemy_hypotheses)
    if not hypotheses:
        return {}
    target = team.position
    weight_per_hypothesis = 1.0 / float(len(hypotheses))
    decay = 0.72
    scores: dict[Position, float] = {}
    for hypothesis in hypotheses:
        frontier: dict[Position, float] = {hypothesis: weight_per_hypothesis}
        for step in range(1, horizon + 1):
            next_frontier: dict[Position, float] = {}
            for origin, mass in frontier.items():
                options = _pursuit_step_options(point=origin, target=target, game_map=game_map)
                if not options:
                    continue
                split_mass = mass / float(len(options))
                weighted_mass = split_mass * (decay ** float(step - 1))
                for option in options:
                    scores[option] = scores.get(option, 0.0) + weighted_mass
                    next_frontier[option] = next_frontier.get(option, 0.0) + split_mass
            if not next_frontier:
                break
            frontier = next_frontier
    return scores


def _pursuit_step_options(
    *,
    point: Position,
    target: Position,
    game_map: Any,
) -> list[Position]:
    """Handle pursuit step options.
    
    Args:
        point: Point used by this routine.
        target: Target value or entity for the operation.
        game_map: Map object used for bounds and terrain checks.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `compute_next_position`, `_manhattan`,
        `blocked` to keep validation, transformation, and state updates aligned.
    """
    best_distance: int | None = None
    options: list[Position] = []
    for direction in DIRECTION_DELTAS:
        candidate = compute_next_position(point, direction)
        if not game_map.in_bounds(candidate) or game_map.blocked(candidate):
            continue
        distance = _manhattan(candidate, target)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            options = [candidate]
        elif distance == best_distance:
            options.append(candidate)
    return options


def _mine_corridor_coverage(
    *,
    target: Position,
    pursuit_corridor: dict[Position, float],
) -> float:
    """Handle mine corridor coverage.
    
    Args:
        target: Target value or entity for the operation.
        pursuit_corridor: Mapping that provides pursuit corridor data.
    
    Returns:
        Computed value produced by the routine.
    """
    return sum(
        score
        for point, score in pursuit_corridor.items()
        if _mine_explosion_damage(target=target, position=point) > 0
    )


def _minefield_ambush_signal(
    *,
    team: Any,
    pursuit_corridor: dict[Position, float],
) -> tuple[float, float]:
    """Handle minefield ambush signal.
    
    Args:
        team: Team state object for the acting team.
        pursuit_corridor: Mapping that provides pursuit corridor data.
    
    Returns:
        Tuple with structured values produced by this routine.
    """
    if not team.mines or not pursuit_corridor:
        return 0.0, 0.0
    coverage = [
        _mine_corridor_coverage(target=mine, pursuit_corridor=pursuit_corridor)
        for mine in team.mines
    ]
    return max(coverage, default=0.0), sum(coverage)


def _sector_for_position(position: Position, game_map: Any) -> int:
    """Handle sector for position.
    
    Args:
        position: Board position represented by row and column coordinates.
        game_map: Map object used for bounds and terrain checks.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine performs a multi-step state and validation sequence.
    """
    half_w = game_map.width // 2
    half_h = game_map.height // 2
    is_east = position.x >= half_w
    is_south = position.y >= half_h
    if not is_east and not is_south:
        return 1
    if is_east and not is_south:
        return 2
    if not is_east and is_south:
        return 3
    return 4


def _manhattan(a: Position, b: Position) -> int:
    """Handle manhattan.
    
    Args:
        a: A used by this routine.
        b: B used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    return abs(a.x - b.x) + abs(a.y - b.y)


def _is_valid_action_set(game_state: Any, team_id: str, actions: list[ActionSpec]) -> bool:
    """Return whether valid action set.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        actions: Actions involved in this operation.
    
    Returns:
        True when the condition holds; otherwise False.
    """
    return validate_turn_actions(game_state, team_id, actions).valid


def _snapshot_for_tiebreak(game_state: Any, team_id: str) -> dict[str, Any]:
    """Snapshot for tiebreak.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    team = game_state.teams[team_id]
    enemy = game_state.teams[game_state.opposing_team_id(team_id)]
    return {
        "turn_index": game_state.turn_index,
        "team": {
            "position": {"x": team.position.x, "y": team.position.y},
            "trail_length": len(team.trail),
            "health": team.health,
            "systems": dict(team.systems),
            "intel": list(team.intel[-8:]),
            "engineer_panels": {
                direction: sorted(list(team.engineer_panels.get(direction, set())))
                for direction in ENGINEER_DIRECTIONS
            },
            "engineer_blocked_systems": sorted(list(team.engineer_blocked_systems)),
        },
        "enemy_public": {
            "health": enemy.health,
            "surfaced_last_turn": enemy.surfaced_last_turn,
        },
    }

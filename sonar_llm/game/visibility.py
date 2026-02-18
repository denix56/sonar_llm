"""Application logic for sonar_llm.game.visibility.
"""

from __future__ import annotations

from typing import Any

from sonar_llm.game.rules import legal_hints_for_team
from sonar_llm.game.state import ENGINEER_DIRECTIONS
from sonar_llm.types import Role, RoleObservation


def build_role_observation(
    game_state: Any,
    team_id: str,
    role: Role,
    message_inbox: list[dict[str, Any]],
) -> RoleObservation:
    """Build role observation.
    
    Args:
        game_state: Mutable game state snapshot for the current match.
        team_id: Identifier of the team this operation targets.
        role: Role identifier used to select prompts or routing behavior.
        message_inbox: Collection of message inbox values.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    
    Notes:
        Important flow: this routine coordinates `RoleObservation`, `opposing_team_id`,
        `legal_hints_for_team` to keep validation, transformation, and state updates aligned.
    """
    team = game_state.teams[team_id]
    enemy = game_state.teams[game_state.opposing_team_id(team_id)]

    base = {
        "turn_index": game_state.turn_index,
        "team_id": team_id,
        "enemy_public": {
            "health": enemy.health,
            "surfaced_last_turn": enemy.surfaced_last_turn,
        },
    }

    if role == Role.CAPTAIN:
        visible_state = {
            **base,
            "team": {
                "position": {"x": team.position.x, "y": team.position.y},
                "trail": [{"x": p.x, "y": p.y} for p in team.trail],
                "health": team.health,
                "systems": dict(team.systems),
                "mines": [{"x": pos.x, "y": pos.y} for pos in sorted(team.mines, key=lambda p: (p.y, p.x))],
                "intel": list(team.intel),
                "move_history": list(team.move_history),
                "engineer_panels": {
                    direction: sorted(list(team.engineer_panels.get(direction, set())))
                    for direction in ENGINEER_DIRECTIONS
                },
                "engineer_blocked_systems": sorted(list(team.engineer_blocked_systems)),
            },
        }
    elif role == Role.FIRST_MATE:
        visible_state = {
            **base,
            "team": {
                "position": {"x": team.position.x, "y": team.position.y},
                "health": team.health,
                "systems": dict(team.systems),
                "intel": list(team.intel[-8:]),
                "engineer_blocked_systems": sorted(list(team.engineer_blocked_systems)),
            },
        }
    elif role == Role.ENGINEER:
        visible_state = {
            **base,
            "team": {
                "health": team.health,
                "systems": dict(team.systems),
                "surfaced_last_turn": team.surfaced_last_turn,
                "engineer_panels": {
                    direction: sorted(list(team.engineer_panels.get(direction, set())))
                    for direction in ENGINEER_DIRECTIONS
                },
                "engineer_blocked_systems": sorted(list(team.engineer_blocked_systems)),
            },
        }
    elif role == Role.RADIO_OPERATOR:
        visible_state = {
            **base,
            "team": {
                "move_history": list(team.move_history),
                "trail_length": len(team.trail),
                "intel": list(team.intel[-12:]),
                "enemy_hypothesis_count": len(team.enemy_hypotheses),
                "enemy_hypotheses": [
                    {"x": pos.x, "y": pos.y}
                    for pos in sorted(team.enemy_hypotheses, key=lambda p: (p.y, p.x))
                ],
                "enemy_surface_sector": team.enemy_surface_sector,
            },
        }
    else:
        raise ValueError(f"Unsupported role '{role.value}'.")

    return RoleObservation(
        team_id=team_id,
        role=role,
        turn=game_state.turn_index,
        visible_state=visible_state,
        message_inbox=message_inbox,
        legal_hints=legal_hints_for_team(game_state, team_id),
    )

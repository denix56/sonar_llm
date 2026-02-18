"""Application logic for sonar_llm.game.engine.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from sonar_llm.game.map import GameMap
from sonar_llm.game.rules import compute_next_position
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
    SYSTEM_THRESHOLDS,
    GameState,
    TeamState,
)
from sonar_llm.types import ActionSpec, ActionType, Position, Role


TEAM_IDS = ("blue", "red")
ROLES = (Role.CAPTAIN, Role.FIRST_MATE, Role.ENGINEER, Role.RADIO_OPERATOR)
SILENCE_MAX_DISTANCE = 4
TORPEDO_MAX_DISTANCE = 4


def _engineer_nodes_for_direction(direction: str) -> tuple[str, ...]:
    """Handle engineer nodes for direction.
    
    Args:
        direction: Cardinal direction used for movement or panel selection.
    
    Returns:
        Tuple with structured values produced by this routine.
    """
    return ENGINEER_PANEL_NODES_BY_DIRECTION.get(direction, ())


def _engineer_node_ids_for_direction_track(direction: str, track: str) -> tuple[str, ...]:
    """Handle engineer node identifiers for direction track.
    
    Args:
        direction: Cardinal direction used for movement or panel selection.
        track: Track used by this routine.
    
    Returns:
        Tuple with structured values produced by this routine.
    """
    return ENGINEER_TRACK_NODE_IDS_BY_DIRECTION.get(direction, {}).get(track, ())


def _engineer_marked_node_ids(team: TeamState) -> set[str]:
    """Handle engineer marked node identifiers.
    
    Args:
        team: Team state object for the acting team.
    
    Returns:
        Computed value produced by the routine.
    """
    return {
        node_id
        for direction in ENGINEER_DIRECTIONS
        for node_id in team.engineer_panels.get(direction, set())
    }


@dataclass
class StepOutcome:
    """Represent step outcome.
    
    Attributes:
        team_id: Identifier of the team this operation targets.
        applied_actions: Collection of applied actions values.
        events: Event stream emitted during turn or episode progression.
        winner: Winning team identifier, or None for a draw.
    """
    team_id: str
    applied_actions: list[dict[str, Any]]
    events: list[dict[str, Any]]
    winner: str | None


class GameEngine:
    """Apply validated actions and mutate the canonical game state.

    The engine is the single source of truth for movement, system charge/use,
    mine resolution, damage, and radio-operator uncertainty updates.
    """
    def __init__(
        self,
        game_map: GameMap,
        seed: int = 0,
        team_ids: tuple[str, str] = TEAM_IDS,
        starting_positions: dict[str, Position] | None = None,
    ) -> None:
        """Initialize a GameEngine instance.
        
        Args:
            game_map: Map object used for bounds and terrain checks.
            seed: Seed value used for deterministic randomization.
            team_ids: Identifiers for team values.
            starting_positions: Mapping that provides starting positions data.
        """
        self._random = random.Random(seed)
        self.state = GameState(
            game_map=game_map,
            teams=self._initialize_teams(game_map, team_ids, starting_positions),
            team_order=list(team_ids),
            active_team_id=team_ids[0],
        )
        self._initialize_radio_hypotheses()

    def _initialize_teams(
        self,
        game_map: GameMap,
        team_ids: tuple[str, str],
        starting_positions: dict[str, Position] | None,
    ) -> dict[str, TeamState]:
        """Handle initialize teams.
        
        Args:
            game_map: Map object used for bounds and terrain checks.
            team_ids: Identifiers for team values.
            starting_positions: Mapping that provides starting positions data.
        
        Returns:
            Mapping that contains the computed result payload.
        
        Raises:
            ValueError: If provided values are malformed or out of the accepted range.
        
        Notes:
            Important flow: this routine coordinates `sample`, `set`, `Position` to keep
            validation, transformation, and state updates aligned.
        """
        if starting_positions is not None:
            missing = [team_id for team_id in team_ids if team_id not in starting_positions]
            if missing:
                missing_blob = ", ".join(missing)
                raise ValueError(f"Missing starting positions for teams: {missing_blob}.")

            used_positions: set[Position] = set()
            teams: dict[str, TeamState] = {}
            for team_id in team_ids:
                position = starting_positions[team_id]
                if not game_map.in_bounds(position):
                    raise ValueError(f"Starting position for team '{team_id}' is out of bounds: {position}.")
                if game_map.blocked(position):
                    raise ValueError(f"Starting position for team '{team_id}' is on an island: {position}.")
                if position in used_positions:
                    raise ValueError(f"Duplicate starting position detected: {position}.")
                used_positions.add(position)
                teams[team_id] = TeamState(
                    team_id=team_id,
                    position=position,
                    trail=[position],
                )
            return teams

        open_positions = [
            Position(x=x, y=y)
            for y in range(game_map.height)
            for x in range(game_map.width)
            if not game_map.blocked(Position(x=x, y=y))
        ]
        if len(open_positions) < len(team_ids):
            raise ValueError("Map does not have enough non-island starting positions.")

        selected = self._random.sample(open_positions, k=len(team_ids))
        return {
            team_id: TeamState(
                team_id=team_id,
                position=selected[idx],
                trail=[selected[idx]],
            )
            for idx, team_id in enumerate(team_ids)
        }

    @property
    def active_team_id(self) -> str:
        """Handle active team identifier.
        
        Returns:
            Computed value produced by the routine.
        """
        return self.state.active_team_id

    def apply_team_turn(self, team_id: str, actions: list[ActionSpec]) -> StepOutcome:
        """Apply one validated turn and advance match state.

        Args:
            team_id: Identifier of the team this operation targets.
            actions: Validated role actions for the current turn.

        Returns:
            StepOutcome containing applied actions, emitted events, and winner.

        Raises:
            RuntimeError: If a turn is applied after the game is already terminal.
            ValueError: If the active team or required navigation payload is invalid.

        Notes:
            Important flow: apply navigation first, then captain/first-mate/radio
            tactical effects, resolve terminal win conditions, and finally rotate
            turn order and increment the global turn counter.
        """
        if self.state.winner:
            raise RuntimeError("Cannot apply turns after terminal state.")
        if team_id != self.active_team_id:
            raise ValueError(f"Team '{team_id}' is not active (active: '{self.active_team_id}').")

        events: list[dict[str, Any]] = []
        team = self.state.teams[team_id]
        enemy = self.state.teams[self.state.opposing_team_id(team_id)]

        navigation = next(
            (a for a in actions if a.role == Role.CAPTAIN and a.action_type in {ActionType.MOVE, ActionType.SURFACE}),
            None,
        )
        if navigation is None:
            raise ValueError("No captain navigation action provided.")
        surface_turn = navigation.action_type == ActionType.SURFACE

        engineer_breakdowns = [
            action
            for action in actions
            if action.role == Role.ENGINEER and action.action_type == ActionType.MARK_BREAKDOWN
        ]
        engineer_breakdown = engineer_breakdowns[0] if engineer_breakdowns else None
        silence_distance: int | None = None
        for action in actions:
            if action.role == Role.CAPTAIN and action.action_type == ActionType.USE_SILENCE:
                try:
                    silence_distance = int(action.payload.get("distance"))
                except (TypeError, ValueError):
                    silence_distance = None
                break

        if navigation.action_type == ActionType.MOVE:
            if silence_distance == 0:
                if engineer_breakdowns:
                    raise ValueError("Engineer cannot issue MARK_BREAKDOWN when USE_SILENCE distance is 0.")
            elif len(engineer_breakdowns) != 1:
                raise ValueError("Engineer must provide exactly one MARK_BREAKDOWN when captain moves.")
            direction = str(navigation.payload["direction"]).upper()
            if direction not in {"N", "S", "E", "W"}:
                raise ValueError("MOVE requires direction in {N,S,E,W}.")
            candidate = compute_next_position(team.position, direction)
            if not self.state.game_map.in_bounds(candidate):
                raise ValueError("Illegal MOVE: out of bounds.")
            if self.state.game_map.blocked(candidate):
                raise ValueError("Illegal MOVE: island collision.")
            if candidate in team.trail:
                raise ValueError("Illegal MOVE: revisits trail position.")
            if candidate in team.mines:
                raise ValueError("MOVE cannot enter a cell containing your own mine.")
            panel_marks = team.engineer_panels.get(direction, set())
            if len(panel_marks) >= len(_engineer_nodes_for_direction(direction)):
                raise ValueError(f"Illegal MOVE: engineer panel '{direction}' is full.")
            team.position = candidate
            team.trail.append(team.position)
            team.move_history.append(direction)
            team.surfaced_last_turn = False
            events.append({"type": "move", "team_id": team_id, "direction": direction, "position": _pos(team.position)})
            self._update_enemy_tracker_on_move(observer=enemy, direction=direction)
            if silence_distance != 0:
                if engineer_breakdown is None:
                    raise ValueError("Engineer must provide MARK_BREAKDOWN when captain moves.")
                self._apply_engineer_breakdown(
                    team=team,
                    direction=direction,
                    track=str(engineer_breakdown.payload["track"]).lower(),
                    events=events,
                )
        else:
            if engineer_breakdowns:
                raise ValueError("Engineer cannot issue MARK_BREAKDOWN on SURFACE.")
            team.trail.clear()
            team.trail.append(team.position)
            team.surfaced_last_turn = True
            surfaced_sector = self._sector_for_position(team.position)
            events.append({"type": "surface", "team_id": team_id, "sector": surfaced_sector})
            self._update_enemy_tracker_on_surface(observer=enemy, sector=surfaced_sector)
            self._clear_engineer_breakdowns(
                team=team,
                events=events,
                reason="surface",
            )

        if self.state.winner is None and team.health > 0:
            charge_actions = [a for a in actions if a.action_type == ActionType.CHARGE_SYSTEM]
            for action in charge_actions:
                self._apply_tactical_action(
                    team=team,
                    enemy=enemy,
                    action=action,
                    events=events,
                    surface_turn=surface_turn,
                )

        captain_special_actions = [
            action
            for action in actions
            if action.role == Role.CAPTAIN
            and action.action_type in {ActionType.USE_MINE, ActionType.TRIGGER_MINE, ActionType.USE_SILENCE}
        ]
        for action in captain_special_actions:
            self._apply_captain_special_action(
                team=team,
                enemy=enemy,
                action=action,
                events=events,
                surface_turn=surface_turn,
            )
            if self.state.winner is not None:
                break

        if self.state.winner is None and team.health > 0:
            tactical_actions = [
                a
                for a in actions
                if a.action_type
                in {
                    ActionType.USE_TORPEDO,
                    ActionType.USE_SONAR,
                    ActionType.USE_DRONE,
                }
            ]
            for action in tactical_actions:
                self._apply_tactical_action(
                    team=team,
                    enemy=enemy,
                    action=action,
                    events=events,
                    surface_turn=surface_turn,
                )
                if self.state.winner is not None:
                    break

            if self.state.winner is None:
                radio_actions = [a for a in actions if a.action_type == ActionType.TRACK_ENEMY]
                for action in radio_actions:
                    self._apply_radio_action(team=team, action=action, events=events)

        if self.state.winner is None:
            if team.health <= 0 and enemy.health <= 0:
                self.state.winner = None
                self.state.terminal_reason = "mutual_destruction"
            elif team.health <= 0:
                self.state.winner = enemy.team_id
                self.state.terminal_reason = "team_health_depleted"
            elif enemy.health <= 0:
                self.state.winner = team_id
                self.state.terminal_reason = "enemy_health_depleted"

        self._advance_turn_order(current_team_id=team_id, surfaced=surface_turn)
        self.state.turn_index += 1
        return StepOutcome(
            team_id=team_id,
            applied_actions=[_action_to_dict(a) for a in actions],
            events=events,
            winner=self.state.winner,
        )

    def _apply_captain_special_action(
        self,
        *,
        team: TeamState,
        enemy: TeamState,
        action: ActionSpec,
        events: list[dict[str, Any]],
        surface_turn: bool,
    ) -> None:
        """Apply captain special action.
        
        Args:
            team: Team state object for the acting team.
            enemy: Enemy used by this routine.
            action: Action payload for the current operation.
            events: Event stream emitted during turn or episode progression.
            surface_turn: Surface turn used by this routine.
        
        Raises:
            ValueError: If provided values are malformed or out of the accepted range.
        
        Notes:
            Important flow: this routine coordinates `Position`, `blocked`, `add` to keep
            validation, transformation, and state updates aligned.
        """
        if action.action_type == ActionType.USE_MINE:
            if surface_turn:
                raise ValueError(
                    "System activation is not allowed on a SURFACE turn "
                    "(use_torpedo/use_sonar/use_drone/use_mine/use_silence)."
                )
            if "mine" in team.engineer_blocked_systems:
                raise ValueError("USE_MINE blocked: mine system is broken by engineer panel.")
            if team.systems["mine"] < SYSTEM_THRESHOLDS["mine"]:
                raise ValueError("USE_MINE requires mine system to be fully charged.")
            target = Position(
                x=int(action.payload["target_x"]),
                y=int(action.payload["target_y"]),
            )
            if not self.state.game_map.in_bounds(target):
                raise ValueError("USE_MINE target out of bounds.")
            if self.state.game_map.blocked(target):
                raise ValueError("USE_MINE target collides with island.")
            distance = abs(target.x - team.position.x) + abs(target.y - team.position.y)
            if distance != 1:
                raise ValueError("USE_MINE target must be adjacent to current position.")
            if target in team.trail:
                raise ValueError("USE_MINE target cannot be on your trail.")
            if target in team.mines:
                raise ValueError("USE_MINE target already has a mine.")
            team.mines.add(target)
            team.systems["mine"] = 0
            events.append(
                {
                    "type": "mine_placed",
                    "team_id": team.team_id,
                    "position": _pos(target),
                    "mine_count": len(team.mines),
                }
            )
            return

        if action.action_type == ActionType.TRIGGER_MINE:
            if "mine" in team.engineer_blocked_systems:
                raise ValueError("TRIGGER_MINE blocked: mine system is broken by engineer panel.")
            target = Position(
                x=int(action.payload["target_x"]),
                y=int(action.payload["target_y"]),
            )
            if target not in team.mines:
                raise ValueError("TRIGGER_MINE target must match one of your mines.")

            team.mines.remove(target)
            self_damage = _mine_trigger_damage(target=target, position=team.position)
            enemy_damage = _mine_trigger_damage(target=target, position=enemy.position)
            if self_damage > 0:
                team.health -= self_damage
            if enemy_damage > 0:
                enemy.health -= enemy_damage

            events.append(
                {
                    "type": "mine_triggered",
                    "owner_team_id": team.team_id,
                    "target": _pos(target),
                    "owner_mine_count": len(team.mines),
                    "self_damage": self_damage,
                    "enemy_damage": enemy_damage,
                    "self_health": team.health,
                    "enemy_health": enemy.health,
                }
            )
            self._register_enemy_hit(team=team, enemy_damage=enemy_damage)
            return

        if action.action_type == ActionType.USE_SILENCE:
            if surface_turn:
                raise ValueError(
                    "System activation is not allowed on a SURFACE turn "
                    "(use_torpedo/use_sonar/use_drone/use_mine/use_silence)."
                )
            if "silence" in team.engineer_blocked_systems:
                raise ValueError("USE_SILENCE blocked: silence system is broken by engineer panel.")
            if team.systems["silence"] < SYSTEM_THRESHOLDS["silence"]:
                raise ValueError("USE_SILENCE requires silence system to be fully charged.")
            direction = str(action.payload["direction"]).upper()
            distance = int(action.payload["distance"])
            if direction not in {"N", "S", "E", "W"}:
                raise ValueError("USE_SILENCE requires direction in {N,S,E,W}.")
            if distance < 0 or distance > 4:
                raise ValueError("USE_SILENCE distance must be between 0 and 4.")
            start = team.position
            team.systems["silence"] = 0
            for _ in range(distance):
                candidate = compute_next_position(team.position, direction)
                if not self.state.game_map.in_bounds(candidate):
                    raise ValueError("USE_SILENCE path moves out of bounds.")
                if self.state.game_map.blocked(candidate):
                    raise ValueError("USE_SILENCE path collides with island.")
                if candidate in team.trail:
                    raise ValueError("USE_SILENCE path revisits trail position.")
                if candidate in team.mines:
                    raise ValueError("USE_SILENCE cannot cross your own mine.")
                team.position = candidate
                team.trail.append(team.position)
                team.move_history.append(direction)

            # Hidden info rule: enemy knows SILENCE was used, but not actual steps (0..4),
            # so uncertainty expands using the full SILENCE range.
            self._update_enemy_tracker_on_silence(
                observer=enemy,
                max_distance=SILENCE_MAX_DISTANCE,
            )
            events.append(
                {
                    "type": "silence",
                    "team_id": team.team_id,
                    "direction": direction,
                    "distance": distance,
                    "from": _pos(start),
                    "to": _pos(team.position),
                }
            )

    def _apply_engineer_breakdown(
        self,
        *,
        team: TeamState,
        direction: str,
        track: str,
        events: list[dict[str, Any]],
    ) -> None:
        """Apply engineer breakdown.
        
        Args:
            team: Team state object for the acting team.
            direction: Cardinal direction used for movement or panel selection.
            track: Track used by this routine.
            events: Event stream emitted during turn or episode progression.
        
        Raises:
            ValueError: If provided values are malformed or out of the accepted range.
        
        Notes:
            Important flow: this routine coordinates `_engineer_nodes_for_direction`,
            `_engineer_node_ids_for_direction_track`, `setdefault` to keep validation,
            transformation, and state updates aligned.
        """
        if direction not in ENGINEER_DIRECTIONS:
            raise ValueError("MARK_BREAKDOWN requires captain move direction in {N,S,E,W}.")
        if track not in ENGINEER_TRACKS:
            allowed_text = ",".join(ENGINEER_TRACKS)
            raise ValueError(
                f"MARK_BREAKDOWN requires track in {{{allowed_text}}}."
            )
        panel_nodes = _engineer_nodes_for_direction(direction)
        track_node_ids = _engineer_node_ids_for_direction_track(direction, track)
        if not track_node_ids:
            raise ValueError(
                f"MARK_BREAKDOWN track '{track}' is not on panel {direction}."
            )

        panel_marks = team.engineer_panels.setdefault(direction, set())
        if len(panel_marks) >= len(panel_nodes):
            raise ValueError(f"Engineer panel {direction} is full.")
        available_node_ids = [node_id for node_id in track_node_ids if node_id not in panel_marks]
        if not available_node_ids:
            raise ValueError(
                f"MARK_BREAKDOWN track '{track}' already fully marked in panel {direction}."
            )
        marked_node_id = available_node_ids[0]

        panel_marks.add(marked_node_id)
        events.append(
            {
                "type": "engineer_mark_breakdown",
                "team_id": team.team_id,
                "direction": direction,
                "track": track,
                "node_id": marked_node_id,
                "panel_fill": len(panel_marks),
                "panel_capacity": len(panel_nodes),
            }
        )

        repaired_groups: list[str] = []
        marked_nodes = _engineer_marked_node_ids(team)
        for group_name, group_nodes in ENGINEER_AUTO_REPAIR_GROUPS.items():
            if all(node_id in marked_nodes for node_id in group_nodes):
                for node_id in group_nodes:
                    node_direction = node_id.split(".", maxsplit=1)[0]
                    team.engineer_panels[node_direction].remove(node_id)
                repaired_groups.append(group_name)
                marked_nodes = _engineer_marked_node_ids(team)

        for repaired_group in repaired_groups:
            events.append(
                {
                    "type": "engineer_auto_repair",
                    "team_id": team.team_id,
                    "group": repaired_group,
                }
            )

        radiation_full = all(
            radiation_node in team.engineer_panels.get(
                radiation_node.split(".", maxsplit=1)[0], set()
            )
            for radiation_node in ENGINEER_RADIATION_NODE_IDS
        )
        if radiation_full:
            team.health -= 1
            events.append(
                {
                    "type": "engineer_damage",
                    "team_id": team.team_id,
                    "reason": "radiation_overload",
                    "health": team.health,
                }
            )
            self._clear_engineer_radiation_nodes(
                team=team,
                events=events,
                reason="radiation_overload",
            )
            return

        overloaded_panel_direction = next(
            (
                candidate
                for candidate in ENGINEER_DIRECTIONS
                if len(team.engineer_panels.get(candidate, set()))
                >= len(_engineer_nodes_for_direction(candidate))
            ),
            None,
        )
        if overloaded_panel_direction is not None:
            team.health -= 1
            events.append(
                {
                    "type": "engineer_damage",
                    "team_id": team.team_id,
                    "reason": "panel_overload",
                    "health": team.health,
                }
            )
            self._clear_engineer_panel(
                team=team,
                direction=overloaded_panel_direction,
                events=events,
                reason="panel_overload",
            )
            return

        self._refresh_engineer_blocked_systems(team)

    def _clear_engineer_breakdowns(
        self,
        *,
        team: TeamState,
        events: list[dict[str, Any]],
        reason: str,
    ) -> None:
        """Handle clear engineer breakdowns.
        
        Args:
            team: Team state object for the acting team.
            events: Event stream emitted during turn or episode progression.
            reason: Reason used by this routine.
        
        Notes:
            Important flow: this routine coordinates `any`, `clear`, `append` to keep
            validation, transformation, and state updates aligned.
        """
        had_marks = any(team.engineer_panels.get(direction, set()) for direction in ENGINEER_DIRECTIONS)
        for direction in ENGINEER_DIRECTIONS:
            team.engineer_panels.setdefault(direction, set()).clear()
        team.engineer_blocked_systems.clear()
        if had_marks:
            events.append(
                {
                    "type": "engineer_clear",
                    "team_id": team.team_id,
                    "reason": reason,
                    "scope": "all",
                }
            )

    def _clear_engineer_panel(
        self,
        *,
        team: TeamState,
        direction: str,
        events: list[dict[str, Any]],
        reason: str,
    ) -> None:
        """Handle clear engineer panel.
        
        Args:
            team: Team state object for the acting team.
            direction: Cardinal direction used for movement or panel selection.
            events: Event stream emitted during turn or episode progression.
            reason: Reason used by this routine.
        """
        panel_marks = team.engineer_panels.setdefault(direction, set())
        if not panel_marks:
            self._refresh_engineer_blocked_systems(team)
            return
        cleared_nodes = sorted(panel_marks)
        panel_marks.clear()
        self._refresh_engineer_blocked_systems(team)
        events.append(
            {
                "type": "engineer_clear",
                "team_id": team.team_id,
                "reason": reason,
                "scope": "panel",
                "direction": direction,
                "cleared_nodes": cleared_nodes,
            }
        )

    def _clear_engineer_radiation_nodes(
        self,
        *,
        team: TeamState,
        events: list[dict[str, Any]],
        reason: str,
    ) -> None:
        """Handle clear engineer radiation nodes.
        
        Args:
            team: Team state object for the acting team.
            events: Event stream emitted during turn or episode progression.
            reason: Reason used by this routine.
        
        Notes:
            Important flow: this routine coordinates `_refresh_engineer_blocked_systems`,
            `append`, `setdefault` to keep validation, transformation, and state updates
            aligned.
        """
        cleared_nodes: list[str] = []
        for node_id in ENGINEER_RADIATION_NODE_IDS:
            direction = node_id.split(".", maxsplit=1)[0]
            panel_marks = team.engineer_panels.setdefault(direction, set())
            if node_id in panel_marks:
                panel_marks.remove(node_id)
                cleared_nodes.append(node_id)
        self._refresh_engineer_blocked_systems(team)
        if not cleared_nodes:
            return
        events.append(
            {
                "type": "engineer_clear",
                "team_id": team.team_id,
                "reason": reason,
                "scope": "radiation",
                "cleared_nodes": sorted(cleared_nodes),
            }
        )

    def _refresh_engineer_blocked_systems(self, team: TeamState) -> None:
        """Refresh engineer blocked systems.
        
        Args:
            team: Team state object for the acting team.
        
        Notes:
            Important flow: this routine coordinates `_engineer_marked_node_ids`, `set`, `get`
            to keep validation, transformation, and state updates aligned.
        """
        marked_nodes = _engineer_marked_node_ids(team)
        blocked: set[str] = set()
        for track in ENGINEER_TRACKS:
            if track == ENGINEER_RADIATION_TRACK:
                continue
            total_track_nodes = ENGINEER_TRACK_TOTAL_NODE_COUNTS.get(track, 0)
            if total_track_nodes <= 0:
                continue
            marks = sum(1 for node_id in marked_nodes if ENGINEER_NODE_TRACK.get(node_id) == track)
            if marks >= min(ENGINEER_BLOCKED_THRESHOLD, total_track_nodes):
                blocked.update(ENGINEER_TRACK_TO_SYSTEMS.get(track, (track,)))
        team.engineer_blocked_systems = blocked

    def _apply_tactical_action(
        self,
        team: TeamState,
        enemy: TeamState,
        action: ActionSpec,
        events: list[dict[str, Any]],
        surface_turn: bool,
    ) -> None:
        """Apply tactical action.
        
        Args:
            team: Team state object for the acting team.
            enemy: Enemy used by this routine.
            action: Action payload for the current operation.
            events: Event stream emitted during turn or episode progression.
            surface_turn: Surface turn used by this routine.
        
        Raises:
            ValueError: If provided values are malformed or out of the accepted range.
        
        Notes:
            Important flow: this routine coordinates `lower`, `append`, `Position` to keep
            validation, transformation, and state updates aligned.
        """
        if action.action_type == ActionType.CHARGE_SYSTEM:
            system = str(action.payload["system"]).lower()
            team.systems[system] += 1
            events.append(
                {
                    "type": "charge",
                    "team_id": team.team_id,
                    "system": system,
                    "value": team.systems[system],
                }
            )
            return

        if action.action_type == ActionType.USE_TORPEDO:
            if action.role != Role.CAPTAIN:
                raise ValueError("USE_TORPEDO may only be executed for captain actions.")
            if surface_turn:
                raise ValueError(
                    "System activation is not allowed on a SURFACE turn "
                    "(use_torpedo/use_sonar/use_drone/use_mine/use_silence)."
                )
            if "torpedo" in team.engineer_blocked_systems:
                raise ValueError("USE_TORPEDO blocked: torpedo system is broken by engineer panel.")
            if team.systems["torpedo"] < SYSTEM_THRESHOLDS["torpedo"]:
                raise ValueError("USE_TORPEDO requires torpedo system to be fully charged.")
            target = Position(
                x=int(action.payload["target_x"]),
                y=int(action.payload["target_y"]),
            )
            self_damage = _mine_trigger_damage(target=target, position=team.position)
            enemy_damage = _mine_trigger_damage(target=target, position=enemy.position)
            if self_damage > 0:
                team.health -= self_damage
            if enemy_damage > 0:
                enemy.health -= enemy_damage
            team.systems["torpedo"] = 0
            event = {
                "type": "torpedo",
                "team_id": team.team_id,
                "turn": self.state.turn_index,
                "source_position": _pos(team.position),
                "target": _pos(target),
                "hit": enemy_damage > 0,
                "direct_hit": enemy_damage >= 2,
                "self_damage": self_damage,
                "enemy_damage": enemy_damage,
            }
            team.intel.append(event)
            events.append(event)
            self._update_enemy_tracker_on_torpedo(observer=enemy, target=target)
            self._register_enemy_hit(team=team, enemy_damage=enemy_damage)
            return

        if action.action_type == ActionType.USE_SONAR:
            if action.role != Role.FIRST_MATE:
                raise ValueError("USE_SONAR may only be executed for first_mate actions.")
            if surface_turn:
                raise ValueError(
                    "System activation is not allowed on a SURFACE turn "
                    "(use_torpedo/use_sonar/use_drone/use_mine/use_silence)."
                )
            if "sonar" in team.engineer_blocked_systems:
                raise ValueError("USE_SONAR blocked: sonar system is broken by engineer panel.")
            if team.systems["sonar"] < SYSTEM_THRESHOLDS["sonar"]:
                raise ValueError("USE_SONAR requires sonar system to be fully charged.")
            sonar_claims = self._build_sonar_claims(enemy_position=enemy.position)
            team.systems["sonar"] = 0
            event = {
                "type": "sonar",
                "team_id": team.team_id,
                "reported_by_team": enemy.team_id,
                "turn": self.state.turn_index,
                "source_position": _pos(team.position),
                "claims": sonar_claims,
                "exactly_one_true": True,
            }
            team.intel.append(event)
            events.append(event)
            if self.state.first_contact_turn is None:
                self.state.first_contact_turn = self.state.turn_index
            return

        if action.action_type == ActionType.USE_DRONE:
            if action.role != Role.FIRST_MATE:
                raise ValueError("USE_DRONE may only be executed for first_mate actions.")
            if surface_turn:
                raise ValueError(
                    "System activation is not allowed on a SURFACE turn "
                    "(use_torpedo/use_sonar/use_drone/use_mine/use_silence)."
                )
            if "drone" in team.engineer_blocked_systems:
                raise ValueError("USE_DRONE blocked: drone system is broken by engineer panel.")
            if team.systems["drone"] < SYSTEM_THRESHOLDS["drone"]:
                raise ValueError("USE_DRONE requires drone system to be fully charged.")
            try:
                requested_sector = int(action.payload["sector"])
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError("USE_DRONE requires integer payload.sector in {1,2,3,4}.") from exc
            if requested_sector not in {1, 2, 3, 4}:
                raise ValueError("USE_DRONE payload.sector must be in {1,2,3,4}.")

            enemy_sector = self._sector_for_position(enemy.position)
            team.systems["drone"] = 0
            event = {
                "type": "drone",
                "team_id": team.team_id,
                "reported_by_team": enemy.team_id,
                "turn": self.state.turn_index,
                "source_position": _pos(team.position),
                "sector": requested_sector,
                "in_sector": enemy_sector == requested_sector,
            }
            team.intel.append(event)
            events.append(event)
            if self.state.first_contact_turn is None:
                self.state.first_contact_turn = self.state.turn_index

    def _register_enemy_hit(self, *, team: TeamState, enemy_damage: int) -> None:
        """Register enemy hit.
        
        Args:
            team: Team state object for the acting team.
            enemy_damage: Enemy damage used by this routine.
        
        Notes:
            Important flow: this routine performs a multi-step state and validation sequence.
        """
        if enemy_damage <= 0:
            return
        if self.state.first_contact_turn is None:
            self.state.first_contact_turn = self.state.turn_index
        if self.state.winner is None:
            self.state.winner = team.team_id
            self.state.terminal_reason = "first_hit_enemy"

    def _apply_radio_action(
        self,
        *,
        team: TeamState,
        action: ActionSpec,
        events: list[dict[str, Any]],
    ) -> None:
        """Apply radio action.
        
        Args:
            team: Team state object for the acting team.
            action: Action payload for the current operation.
            events: Event stream emitted during turn or episode progression.
        
        Notes:
            Important flow: this routine coordinates `set`, `get`, `bool` to keep validation,
            transformation, and state updates aligned.
        """
        if action.action_type != ActionType.TRACK_ENEMY:
            return

        baseline = set(team.enemy_hypotheses or self._all_open_positions())
        hypotheses = set(baseline)
        intel_used: list[str] = []

        sector_blob = action.payload.get("sector")
        if sector_blob is not None:
            try:
                requested_sector = int(sector_blob)
            except (TypeError, ValueError):
                requested_sector = None
            if requested_sector in {1, 2, 3, 4}:
                hypotheses = {
                    pos for pos in hypotheses if self._sector_for_position(pos) == requested_sector
                }
                intel_used.append(f"sector_{requested_sector}")

        # Apply only same-turn tactical intel so constraints are temporally consistent.
        for intel in team.intel:
            if int(intel.get("turn", -1)) != self.state.turn_index:
                continue
            intel_type = str(intel.get("type", ""))

            if intel_type == "torpedo":
                target_blob = intel.get("target")
                if not isinstance(target_blob, dict):
                    continue
                try:
                    target = Position(x=int(target_blob["x"]), y=int(target_blob["y"]))
                except (TypeError, ValueError, KeyError):
                    continue
                torpedo_candidates = self._torpedo_launch_candidates(target=target)
                if torpedo_candidates:
                    hypotheses = {pos for pos in hypotheses if pos in torpedo_candidates}
                    intel_used.append("torpedo_line")
                continue

            source_blob = intel.get("source_position")
            if not isinstance(source_blob, dict):
                continue
            source = Position(x=int(source_blob["x"]), y=int(source_blob["y"]))

            if intel_type == "sonar":
                claims_blob = intel.get("claims")
                claims: list[tuple[str, Any]] = []
                if isinstance(claims_blob, list):
                    for claim_blob in claims_blob:
                        if not isinstance(claim_blob, dict):
                            continue
                        kind = str(claim_blob.get("kind", "")).lower()
                        if kind not in {"line", "column", "sector"}:
                            continue
                        claims.append((kind, claim_blob.get("value")))

                if len(claims) >= 2:
                    claim_a, claim_b = claims[0], claims[1]
                    hypotheses = {
                        pos
                        for pos in hypotheses
                        if (
                            self._matches_sonar_claim(position=pos, kind=claim_a[0], value=claim_a[1])
                            ^ self._matches_sonar_claim(position=pos, kind=claim_b[0], value=claim_b[1])
                        )
                    }
                    intel_used.append("sonar_pair")
                else:
                    # Backward compatibility with older sonar intel payloads.
                    band = str(intel.get("distance_band", "")).lower()
                    hypotheses = {
                        pos
                        for pos in hypotheses
                        if _matches_distance_band(origin=source, candidate=pos, band=band)
                    }
                    intel_used.append("sonar")
            elif intel_type in {"drone", "radar"}:
                if "sector" in intel and "in_sector" in intel:
                    try:
                        drone_sector = int(intel["sector"])
                    except (TypeError, ValueError):
                        drone_sector = None
                    if drone_sector in {1, 2, 3, 4}:
                        in_sector = bool(intel.get("in_sector"))
                        hypotheses = {
                            pos
                            for pos in hypotheses
                            if ((self._sector_for_position(pos) == drone_sector) == in_sector)
                        }
                        intel_used.append("drone_sector")
                else:
                    # Backward compatibility for old row/column drone/radar intel.
                    same_row = bool(intel.get("same_row", False))
                    same_col = bool(intel.get("same_col", False))
                    hypotheses = {
                        pos
                        for pos in hypotheses
                        if ((pos.y == source.y) == same_row) and ((pos.x == source.x) == same_col)
                    }
                    intel_used.append("drone")

        applied = bool(hypotheses)
        if applied:
            team.enemy_hypotheses = hypotheses

        event = {
            "type": "track_enemy",
            "team_id": team.team_id,
            "turn": self.state.turn_index,
            "before_count": len(baseline),
            "after_count": len(team.enemy_hypotheses),
            "intel_used": intel_used,
            "applied": applied,
        }
        if not applied:
            event["status"] = "no_candidates_after_filters"
        team.intel.append(event)
        events.append(event)

    def _initialize_radio_hypotheses(self) -> None:
        """Handle initialize radio hypotheses.
        """
        all_open = self._all_open_positions()
        for team in self.state.teams.values():
            team.enemy_hypotheses = set(all_open)
            team.enemy_surface_sector = None

    def _build_sonar_claims(self, *, enemy_position: Position) -> list[dict[str, Any]]:
        """Build sonar claims.
        
        Args:
            enemy_position: Enemy position used by this routine.
        
        Returns:
            Ordered collection produced by this routine.
        
        Notes:
            Important flow: this routine coordinates `list`, `choice`, `shuffle` to keep
            validation, transformation, and state updates aligned.
        """
        true_values: dict[str, Any] = {
            "line": enemy_position.y + 1,
            "column": _column_label(enemy_position.x),
            "sector": self._sector_for_position(enemy_position),
        }

        false_options: dict[str, list[Any]] = {
            "line": [
                row
                for row in range(1, self.state.game_map.height + 1)
                if row != true_values["line"]
            ],
            "column": [
                _column_label(x)
                for x in range(self.state.game_map.width)
                if _column_label(x) != true_values["column"]
            ],
            "sector": [sector for sector in (1, 2, 3, 4) if sector != true_values["sector"]],
        }

        selected_kinds = list(self._random.sample(("line", "column", "sector"), k=2))
        false_capable = [kind for kind in selected_kinds if false_options[kind]]
        if not false_capable:
            for candidate in ("line", "column", "sector"):
                if candidate not in selected_kinds and false_options[candidate]:
                    selected_kinds[1] = candidate
                    break
            false_capable = [kind for kind in selected_kinds if false_options[kind]]

        false_kind = self._random.choice(false_capable)
        claims: list[dict[str, Any]] = []
        for kind in selected_kinds:
            if kind == false_kind:
                value = self._random.choice(false_options[kind])
            else:
                value = true_values[kind]
            claims.append({"kind": kind, "value": value})

        self._random.shuffle(claims)
        return claims

    def _matches_sonar_claim(self, *, position: Position, kind: str, value: Any) -> bool:
        """Check whether sonar claim.
        
        Args:
            position: Board position represented by row and column coordinates.
            kind: Kind used by this routine.
            value: Input value to validate or transform.
        
        Returns:
            True when the condition holds; otherwise False.
        
        Notes:
            Important flow: this routine coordinates `_column_index`, `int`,
            `_sector_for_position` to keep validation, transformation, and state updates
            aligned.
        """
        if kind == "line":
            try:
                line = int(value)
            except (TypeError, ValueError):
                return False
            return position.y + 1 == line

        if kind == "column":
            index = _column_index(value)
            if index is None:
                return False
            return position.x == index

        if kind == "sector":
            try:
                sector = int(value)
            except (TypeError, ValueError):
                return False
            return self._sector_for_position(position) == sector

        return False

    def _advance_turn_order(self, *, current_team_id: str, surfaced: bool) -> None:
        """Advance turn order.
        
        Args:
            current_team_id: Identifier for the current team entity.
            surfaced: Surfaced used by this routine.
        
        Notes:
            Important flow: this routine coordinates `opposing_team_id` to keep validation,
            transformation, and state updates aligned.
        """
        opponent_id = self.state.opposing_team_id(current_team_id)
        if surfaced:
            # Rule variant: after SURFACE, the opposing team takes the next 3 turns consecutively.
            self.state.forced_turn_team_id = opponent_id
            self.state.forced_turns_remaining = 3

        if self.state.forced_turn_team_id is not None and self.state.forced_turns_remaining > 0:
            self.state.active_team_id = self.state.forced_turn_team_id
            self.state.forced_turns_remaining -= 1
            if self.state.forced_turns_remaining == 0:
                self.state.forced_turn_team_id = None
            return

        self.state.active_team_id = opponent_id

    def _all_open_positions(self) -> set[Position]:
        """Handle all open positions.
        
        Returns:
            Computed value produced by the routine.
        """
        game_map = self.state.game_map
        return {
            Position(x=x, y=y)
            for y in range(game_map.height)
            for x in range(game_map.width)
            if not game_map.blocked(Position(x=x, y=y))
        }

    def _torpedo_launch_candidates(self, *, target: Position) -> set[Position]:
        """Build candidate shooter cells implied by a torpedo launch target."""
        return {
            pos
            for pos in self._all_open_positions()
            if (
                (pos.x == target.x and abs(pos.y - target.y) <= TORPEDO_MAX_DISTANCE)
                or (pos.y == target.y and abs(pos.x - target.x) <= TORPEDO_MAX_DISTANCE)
            )
        }

    def _update_enemy_tracker_on_move(self, *, observer: TeamState, direction: str) -> None:
        """Update enemy tracker on move.
        
        Args:
            observer: Observer used by this routine.
            direction: Cardinal direction used for movement or panel selection.
        
        Notes:
            Important flow: this routine coordinates `set`, `_all_open_positions`,
            `compute_next_position` to keep validation, transformation, and state updates
            aligned.
        """
        game_map = self.state.game_map
        baseline = observer.enemy_hypotheses or self._all_open_positions()
        shifted: set[Position] = set()
        for pos in baseline:
            candidate = compute_next_position(pos, direction)
            if game_map.in_bounds(candidate) and not game_map.blocked(candidate):
                shifted.add(candidate)

        observer.enemy_hypotheses = shifted or set(self._all_open_positions())
        observer.enemy_surface_sector = None

    def _update_enemy_tracker_on_torpedo(self, *, observer: TeamState, target: Position) -> None:
        """Update enemy tracker when the enemy announces a torpedo target."""
        all_open = self._all_open_positions()
        torpedo_candidates = self._torpedo_launch_candidates(target=target)
        if not torpedo_candidates:
            observer.enemy_hypotheses = set(all_open)
            observer.enemy_surface_sector = None
            return

        baseline = observer.enemy_hypotheses or all_open
        intersected = {pos for pos in baseline if pos in torpedo_candidates}
        observer.enemy_hypotheses = intersected or set(torpedo_candidates)
        observer.enemy_surface_sector = None

    def _update_enemy_tracker_on_surface(self, *, observer: TeamState, sector: int) -> None:
        """Update enemy tracker on surface.
        
        Args:
            observer: Observer used by this routine.
            sector: Sector used by this routine.
        """
        all_open = self._all_open_positions()
        sector_positions = {pos for pos in all_open if self._sector_for_position(pos) == sector}
        if not sector_positions:
            observer.enemy_hypotheses = set(all_open)
            observer.enemy_surface_sector = sector
            return

        baseline = observer.enemy_hypotheses or all_open
        intersected = {pos for pos in baseline if pos in sector_positions}
        observer.enemy_hypotheses = intersected or sector_positions
        observer.enemy_surface_sector = sector

    def _update_enemy_tracker_on_silence(self, *, observer: TeamState, max_distance: int) -> None:
        """Update enemy tracker on silence.
        
        Args:
            observer: Observer used by this routine.
            max_distance: Max distance used by this routine.
        
        Notes:
            Important flow: this routine coordinates `set`, `_all_open_positions`, `add` to keep
            validation, transformation, and state updates aligned.
        """
        game_map = self.state.game_map
        baseline = observer.enemy_hypotheses or self._all_open_positions()
        expanded: set[Position] = set()
        for start in baseline:
            expanded.add(start)
            frontier = {start}
            for _ in range(max_distance):
                next_frontier: set[Position] = set()
                for point in frontier:
                    for direction in ("N", "S", "E", "W"):
                        candidate = compute_next_position(point, direction)
                        if game_map.in_bounds(candidate) and not game_map.blocked(candidate):
                            next_frontier.add(candidate)
                expanded.update(next_frontier)
                frontier = next_frontier

        observer.enemy_hypotheses = expanded or set(self._all_open_positions())
        observer.enemy_surface_sector = None

    def _sector_for_position(self, position: Position) -> int:
        """Handle sector for position.
        
        Args:
            position: Board position represented by row and column coordinates.
        
        Returns:
            Computed value produced by the routine.
        
        Notes:
            Important flow: this routine performs a multi-step state and validation sequence.
        """
        half_w = self.state.game_map.width // 2
        half_h = self.state.game_map.height // 2
        is_east = position.x >= half_w
        is_south = position.y >= half_h
        if not is_east and not is_south:
            return 1
        if is_east and not is_south:
            return 2
        if not is_east and is_south:
            return 3
        return 4

    def snapshot_for_team(self, team_id: str) -> dict[str, Any]:
        """Build a team-scoped state snapshot for prompting and UI.

        Args:
            team_id: Identifier of the team this operation targets.

        Returns:
            Dictionary containing turn metadata, public team state, and allowed
            enemy visibility fields for the requesting team.
        """
        team = self.state.teams[team_id]
        enemy = self.state.teams[self.state.opposing_team_id(team_id)]
        return {
            "turn": self.state.turn_index,
            "team_id": team_id,
            "active_team_id": self.state.active_team_id,
            "forced_turn_team_id": self.state.forced_turn_team_id,
            "forced_turns_remaining": self.state.forced_turns_remaining,
            "team": {
                "position": _pos(team.position),
                "trail": [_pos(p) for p in team.trail],
                **team.copy_public(),
            },
            "enemy": {
                "health": enemy.health,
                "surfaced_last_turn": enemy.surfaced_last_turn,
            },
        }


def _pos(position: Position) -> dict[str, int]:
    """Handle pos.
    
    Args:
        position: Board position represented by row and column coordinates.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    return {"x": position.x, "y": position.y}


def _action_to_dict(action: ActionSpec) -> dict[str, Any]:
    """Handle action to dict.
    
    Args:
        action: Action payload for the current operation.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    return {
        "role": action.role.value,
        "action_type": action.action_type.value,
        "payload": dict(action.payload),
    }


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


def _matches_distance_band(*, origin: Position, candidate: Position, band: str) -> bool:
    """Check whether distance band.
    
    Args:
        origin: Origin used by this routine.
        candidate: Candidate value being evaluated.
        band: Band used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `abs` to keep validation, transformation, and
        state updates aligned.
    """
    distance = abs(origin.x - candidate.x) + abs(origin.y - candidate.y)
    if band == "near":
        return distance <= 4
    if band == "medium":
        return 5 <= distance <= 8
    if band == "far":
        return distance >= 9
    return True


def _column_label(index: int) -> str:
    """Handle column label.
    
    Args:
        index: Zero-based index used for deterministic selection.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    
    Notes:
        Important flow: this routine coordinates `ValueError`, `divmod`, `chr` to keep
        validation, transformation, and state updates aligned.
    """
    if index < 0:
        raise ValueError("Column index must be non-negative.")

    label = ""
    value = index
    while True:
        value, remainder = divmod(value, 26)
        label = chr(ord("A") + remainder) + label
        if value == 0:
            break
        value -= 1
    return label


def _column_index(value: Any) -> int | None:
    """Handle column index.
    
    Args:
        value: Input value to validate or transform.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `isinstance`, `upper`, `isdigit` to keep
        validation, transformation, and state updates aligned.
    """
    if isinstance(value, int):
        return value - 1 if value > 0 else None

    if not isinstance(value, str):
        return None

    token = value.strip().upper()
    if not token:
        return None

    if token.isdigit():
        parsed = int(token)
        return parsed - 1 if parsed > 0 else None

    if not token.isalpha():
        return None

    result = 0
    for char in token:
        result = result * 26 + (ord(char) - ord("A") + 1)
    return result - 1

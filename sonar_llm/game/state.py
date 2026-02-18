"""Application logic for sonar_llm.game.state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sonar_llm.types import Position


SYSTEM_THRESHOLDS: dict[str, int] = {
    "torpedo": 3,
    "sonar": 2,
    "drone": 3,
    "mine": 2,
    "silence": 5,
}

# Engineer card model from Adobe Scan 16 Feb 2026.pdf page 1:
# - Top connected symbols (used by auto-repair central circuits).
# - Lower standalone symbols (not in auto-repair groups).
ENGINEER_PANEL_NODES_BY_DIRECTION: dict[str, tuple[str, ...]] = {
    "W": (
        "W.top_torpedo",
        "W.top_mine",
        "W.top_sonar",
        "W.lower_radiation_left",
        "W.lower_radiation_right",
    ),
    "N": (
        "N.top_mine",
        "N.top_torpedo",
        "N.top_sonar",
        "N.lower_mine",
        "N.lower_radiation",
    ),
    "S": (
        "S.top_sonar",
        "S.top_mine",
        "S.top_torpedo",
        "S.lower_torpedo",
        "S.lower_radiation",
    ),
    "E": (
        "E.top_sonar",
        "E.top_silence",
        "E.top_torpedo",
        "E.lower_radiation",
        "E.lower_sonar",
    ),
}

ENGINEER_NODE_TRACK: dict[str, str] = {
    "W.top_torpedo": "torpedo",
    "W.top_mine": "mine",
    "W.top_sonar": "sonar",
    "W.lower_radiation_left": "radiation",
    "W.lower_radiation_right": "radiation",
    "N.top_mine": "mine",
    "N.top_torpedo": "torpedo",
    "N.top_sonar": "sonar",
    "N.lower_mine": "mine",
    "N.lower_radiation": "radiation",
    "S.top_sonar": "sonar",
    "S.top_mine": "mine",
    "S.top_torpedo": "torpedo",
    "S.lower_torpedo": "torpedo",
    "S.lower_radiation": "radiation",
    "E.top_sonar": "sonar",
    "E.top_silence": "silence",
    "E.top_torpedo": "torpedo",
    "E.lower_radiation": "radiation",
    "E.lower_sonar": "sonar",
}

ENGINEER_DIRECTIONS: tuple[str, ...] = tuple(ENGINEER_PANEL_NODES_BY_DIRECTION.keys())
ENGINEER_TRACKS: tuple[str, ...] = tuple(sorted(set(ENGINEER_NODE_TRACK.values())))

ENGINEER_TRACKS_BY_DIRECTION: dict[str, tuple[str, ...]] = {
    direction: tuple(
        dict.fromkeys(ENGINEER_NODE_TRACK[node_id] for node_id in node_ids)
    )
    for direction, node_ids in ENGINEER_PANEL_NODES_BY_DIRECTION.items()
}

ENGINEER_TRACK_NODE_IDS_BY_DIRECTION: dict[str, dict[str, tuple[str, ...]]] = {
    direction: {
        track: tuple(
            node_id for node_id in node_ids if ENGINEER_NODE_TRACK[node_id] == track
        )
        for track in ENGINEER_TRACKS_BY_DIRECTION[direction]
    }
    for direction, node_ids in ENGINEER_PANEL_NODES_BY_DIRECTION.items()
}

ENGINEER_TRACK_TOTAL_NODE_COUNTS: dict[str, int] = {
    track: sum(1 for node_track in ENGINEER_NODE_TRACK.values() if node_track == track)
    for track in ENGINEER_TRACKS
}

ENGINEER_RADIATION_TRACK: str = "radiation"
ENGINEER_RADIATION_NODE_IDS: tuple[str, ...] = tuple(
    node_id
    for direction in ENGINEER_DIRECTIONS
    for node_id in ENGINEER_PANEL_NODES_BY_DIRECTION[direction]
    if ENGINEER_NODE_TRACK[node_id] == ENGINEER_RADIATION_TRACK
)

ENGINEER_AUTO_REPAIR_GROUPS: dict[str, tuple[str, ...]] = {
    # 1) Grey: all W top nodes + E top red node.
    "grey": (
        "W.top_torpedo",
        "W.top_mine",
        "W.top_sonar",
        "E.top_torpedo",
    ),
    # 2) Blue: all N top nodes + E top green node.
    "blue": (
        "N.top_mine",
        "N.top_torpedo",
        "N.top_sonar",
        "E.top_sonar",
    ),
    # 3) Light-blue: all S top nodes + E top yellow node.
    "light_blue": (
        "S.top_sonar",
        "S.top_mine",
        "S.top_torpedo",
        "E.top_silence",
    ),
}

ENGINEER_BLOCKED_THRESHOLD: int = 2
ENGINEER_TRACK_TO_SYSTEMS: dict[str, tuple[str, ...]] = {
    "torpedo": ("torpedo",),
    "mine": ("mine",),
    "sonar": ("sonar", "drone"),
    "silence": ("silence",),
    "radiation": (),
}


@dataclass
class TeamState:
    """Represent state for team.
    
    Attributes:
        team_id: Identifier of the team this operation targets.
        position: Board position represented by row and column coordinates.
        health: Health used by this routine.
        trail: Collection of trail values.
        systems: Mapping that provides systems data.
        intel: Collection of intel values.
        surfaced_last_turn: Surfaced last turn used by this routine.
        move_history: Collection of move history values.
        mines: Mines used by this routine.
        enemy_hypotheses: Enemy hypotheses used by this routine.
    """
    team_id: str
    position: Position
    health: int = 4
    trail: list[Position] = field(default_factory=list)
    systems: dict[str, int] = field(
        default_factory=lambda: {name: 0 for name in SYSTEM_THRESHOLDS}
    )
    intel: list[dict[str, Any]] = field(default_factory=list)
    surfaced_last_turn: bool = False
    move_history: list[str] = field(default_factory=list)
    mines: set[Position] = field(default_factory=set)
    enemy_hypotheses: set[Position] = field(default_factory=set)
    enemy_surface_sector: int | None = None
    engineer_panels: dict[str, set[str]] = field(
        default_factory=lambda: {direction: set() for direction in ENGINEER_DIRECTIONS}
    )
    engineer_blocked_systems: set[str] = field(default_factory=set)

    def copy_public(self) -> dict[str, Any]:
        """Handle copy public.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return {
            "health": self.health,
            "systems": dict(self.systems),
            "system_thresholds": dict(SYSTEM_THRESHOLDS),
            "trail_length": len(self.trail),
            "intel": list(self.intel),
            "surfaced_last_turn": self.surfaced_last_turn,
            "mine_count": len(self.mines),
            "enemy_hypothesis_count": len(self.enemy_hypotheses),
            "enemy_surface_sector": self.enemy_surface_sector,
            "engineer_panels": {
                direction: sorted(list(self.engineer_panels.get(direction, set())))
                for direction in ENGINEER_DIRECTIONS
            },
            "engineer_blocked_systems": sorted(list(self.engineer_blocked_systems)),
        }


@dataclass
class GameState:
    """Represent state for game.
    
    Attributes:
        game_map: Map object used for bounds and terrain checks.
        teams: Mapping that provides teams data.
        team_order: Collection of team order values.
        active_team_id: Identifier for the active team entity.
        turn_index: Current turn index used for temporal filtering.
        winner: Winning team identifier, or None for a draw.
        terminal_reason: Terminal reason used by this routine.
        first_contact_turn: First contact turn used by this routine.
        forced_turn_team_id: Identifier for the forced turn team entity.
        forced_turns_remaining: Forced turns remaining used by this routine.
    """
    game_map: Any
    teams: dict[str, TeamState]
    team_order: list[str]
    active_team_id: str
    turn_index: int = 0
    winner: str | None = None
    terminal_reason: str | None = None
    first_contact_turn: int | None = None
    forced_turn_team_id: str | None = None
    forced_turns_remaining: int = 0

    def opposing_team_id(self, team_id: str) -> str:
        """Handle opposing team identifier.
        
        Args:
            team_id: Identifier of the team this operation targets.
        
        Returns:
            Computed value produced by the routine.
        
        Raises:
            ValueError: If provided values are malformed or out of the accepted range.
        
        Notes:
            Important flow: this routine coordinates `ValueError` to keep validation,
            transformation, and state updates aligned.
        """
        for tid in self.team_order:
            if tid != team_id:
                return tid
        raise ValueError(f"No opposing team for '{team_id}'.")

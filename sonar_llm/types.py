"""Application logic for sonar_llm.types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    """Represent role.
    """
    CAPTAIN = "captain"
    FIRST_MATE = "first_mate"
    ENGINEER = "engineer"
    RADIO_OPERATOR = "radio_operator"


class ActionType(str, Enum):
    """Represent action type.
    """
    NOOP = "noop"
    MOVE = "move"
    SURFACE = "surface"
    MARK_BREAKDOWN = "mark_breakdown"
    USE_MINE = "use_mine"
    TRIGGER_MINE = "trigger_mine"
    USE_SILENCE = "use_silence"
    CHARGE_SYSTEM = "charge_system"
    USE_TORPEDO = "use_torpedo"
    USE_SONAR = "use_sonar"
    USE_DRONE = "use_drone"
    TRACK_ENEMY = "track_enemy"


class SystemName(str, Enum):
    """Represent system name.
    """
    TORPEDO = "torpedo"
    SONAR = "sonar"
    DRONE = "drone"
    MINE = "mine"
    SILENCE = "silence"


@dataclass(frozen=True)
class Position:
    """Represent position.
    
    Attributes:
        x: X used by this routine.
        y: Y used by this routine.
    """
    x: int
    y: int


@dataclass
class Message:
    """Represent message.
    
    Attributes:
        to_role: To role used by this routine.
        kind: Kind used by this routine.
        content: Content used by this routine.
    """
    to_role: Role
    kind: str
    content: str


@dataclass
class ActionSpec:
    """Represent action spec.
    
    Attributes:
        role: Role identifier used to select prompts or routing behavior.
        action_type: Action type used by this routine.
        payload: Structured payload consumed by this routine.
    """
    role: Role
    action_type: ActionType
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoleProposal:
    """Represent role proposal.
    
    Attributes:
        role: Role identifier used to select prompts or routing behavior.
        action: Action payload for the current operation.
        outgoing_messages: Collection of outgoing messages values.
        raw_text: Raw text to parse into structured values.
        parse_error: Parse error used by this routine.
    """
    role: Role
    action: ActionSpec
    outgoing_messages: list[Message] = field(default_factory=list)
    raw_text: str = ""
    parse_error: str | None = None


@dataclass
class ValidationResult:
    """Capture validation outcome data.
    
    Attributes:
        valid: Valid used by this routine.
        errors: Collection of errors values.
    """
    valid: bool
    errors: list[str] = field(default_factory=list)


@dataclass
class TeamPublicState:
    """Represent state for team public.
    
    Attributes:
        health: Health used by this routine.
        systems: Mapping that provides systems data.
        system_thresholds: Mapping that provides system thresholds data.
        trail_length: Trail length used by this routine.
        intel: Collection of intel values.
        surfaced_last_turn: Surfaced last turn used by this routine.
    """
    health: int
    systems: dict[str, int]
    system_thresholds: dict[str, int]
    trail_length: int
    intel: list[dict[str, Any]]
    surfaced_last_turn: bool


@dataclass
class RoleObservation:
    """Represent role observation.
    
    Attributes:
        team_id: Identifier of the team this operation targets.
        role: Role identifier used to select prompts or routing behavior.
        turn: Turn used by this routine.
        visible_state: Visible board state available to the current role.
        message_inbox: Collection of message inbox values.
        legal_hints: Precomputed legal-action hints for the acting team.
    """
    team_id: str
    role: Role
    turn: int
    visible_state: dict[str, Any]
    message_inbox: list[dict[str, Any]]
    legal_hints: dict[str, Any]

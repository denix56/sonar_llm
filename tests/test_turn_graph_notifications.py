"""Test coverage for turn graph notifications behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sonar_llm.comms import MessageBus
from sonar_llm.game.engine import ROLES, TEAM_IDS, GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.orchestrator.arbiter import ArbiterDecision
from sonar_llm.orchestrator.turn_graph import (
    TurnGraphExecutor,
    _append_turn_memory,
    _enemy_notifications,
)
from sonar_llm.types import ActionSpec, ActionType, Role, RoleObservation, RoleProposal


@dataclass
class _OutcomeStub:
    """Represent outcome stub.
    
    Attributes:
        events: Event stream emitted during turn or episode progression.
        winner: Winning team identifier, or None for a draw.
    """
    events: list[dict[str, Any]]
    winner: str | None = None


class _StateStub:
    """Represent state stub.
    """
    def opposing_team_id(self, team_id: str) -> str:
        """Validate that opposing team identifier.
        
        Args:
            team_id: Identifier of the team this operation targets.
        
        Returns:
            Computed value produced by the routine.
        """
        return "red" if team_id == "blue" else "blue"


class _EngineStub:
    """Represent engine stub.
    """
    def __init__(self, events: list[dict[str, Any]]) -> None:
        """Initialize a _EngineStub instance.
        
        Args:
            events: Event stream emitted during turn or episode progression.
        """
        self.state = _StateStub()
        self._events = events

    def apply_team_turn(self, team_id: str, actions: list[ActionSpec]) -> _OutcomeStub:
        """Validate that apply team turn.
        
        Args:
            team_id: Identifier of the team this operation targets.
            actions: Actions involved in this operation.
        
        Returns:
            Computed value produced by the routine.
        """
        return _OutcomeStub(events=list(self._events))


def test_enemy_notifications_for_mine_and_self_damage() -> None:
    """Validate that enemy notifications for mine and self damage.
    """
    notifications = _enemy_notifications(
        events=[
            {"type": "mine_placed", "position": {"x": 3, "y": 2}},
            {"type": "torpedo", "self_damage": 1},
            {"type": "mine_triggered", "self_damage": 2},
            {"type": "engineer_damage", "reason": "panel_overload"},
        ]
    )

    assert notifications == [
        {"kind": "enemy_mine_deployed", "content": "Enemy deployed a mine."},
        {
            "kind": "enemy_self_damage",
            "content": "Enemy suffered self-inflicted damage (-4 HP).",
        },
    ]


def test_apply_turn_broadcasts_enemy_notifications() -> None:
    """Validate that apply turn broadcasts enemy notifications.
    """
    bus = MessageBus()
    executor = TurnGraphExecutor(
        engine=_EngineStub(
            events=[
                {"type": "mine_placed", "position": {"x": 4, "y": 4}},
                {"type": "torpedo", "self_damage": 2},
            ]
        ),
        agents_by_team={},
        bus=bus,
        arbiter=None,  # type: ignore[arg-type]
    )

    executor._node_apply_turn(
        {
            "team_id": "blue",
            "proposals": [],
            "decision": ArbiterDecision(
                actions=[
                    ActionSpec(
                        role=Role.CAPTAIN,
                        action_type=ActionType.MOVE,
                        payload={"direction": "E"},
                    )
                ]
            ),
        }
    )

    for role in Role:
        inbox = bus.peek_inbox(team_id="red", role=role)
        kinds = [entry["kind"] for entry in inbox]
        contents = [entry["content"] for entry in inbox]
        assert kinds == ["enemy_mine_deployed", "enemy_self_damage"]
        assert contents == [
            "Enemy deployed a mine.",
            "Enemy suffered self-inflicted damage (-2 HP).",
        ]


def test_append_turn_memory_respects_limit() -> None:
    """Validate that append turn memory respects limit.
    """
    history = [{"turn": 1}, {"turn": 2}]
    updated = _append_turn_memory(
        prior=history,
        entry={"turn": 3},
        limit=2,
    )
    assert updated == [{"turn": 2}, {"turn": 3}]


@dataclass
class _CollectAgent:
    """Simple role agent used to validate proposal-collection sequencing.

    Attributes:
        role: Role identifier for action shaping.
        call_order: Shared mutable list of call-order markers.
        inbox_by_role: Mapping that stores observed inbox snapshots by role.
    """

    role: Role
    call_order: list[Role]
    inbox_by_role: dict[Role, list[dict[str, Any]]]

    def propose(self, observation: RoleObservation) -> RoleProposal:
        """Capture observation metadata and return a deterministic proposal.

        Args:
            observation: Role-specific observation payload for decision making.

        Returns:
            Proposal payload used by the turn graph.
        """
        self.call_order.append(self.role)
        self.inbox_by_role[self.role] = list(observation.message_inbox)
        if self.role == Role.CAPTAIN:
            return RoleProposal(
                role=self.role,
                action=ActionSpec(
                    role=self.role,
                    action_type=ActionType.MOVE,
                    payload={"direction": "E"},
                ),
                outgoing_messages=[],
                raw_text="{}",
            )
        return RoleProposal(
            role=self.role,
            action=ActionSpec(
                role=self.role,
                action_type=(
                    ActionType.MARK_BREAKDOWN
                    if self.role == Role.ENGINEER
                    else ActionType.NOOP
                ),
                payload={"track": "torpedo"} if self.role == Role.ENGINEER else {},
            ),
            outgoing_messages=[],
            raw_text="{}",
        )


def _collect_agent_team(
    *,
    call_order: list[Role],
    inbox_by_role: dict[Role, list[dict[str, Any]]],
) -> dict[Role, _CollectAgent]:
    """Build deterministic fake agents by role for collection tests.

    Args:
        call_order: Shared mutable list that records call order.
        inbox_by_role: Mapping used to store observed inbox snapshots.

    Returns:
        Role-indexed fake agent mapping.
    """
    return {
        role: _CollectAgent(
            role=role,
            call_order=call_order,
            inbox_by_role=inbox_by_role,
        )
        for role in ROLES
    }


def test_collect_proposals_uses_captain_then_engineer_then_parallel_teammates() -> None:
    """Validate captain/engineer sequencing before first_mate+radio parallel proposals."""
    engine = GameEngine(game_map=GameMap.from_config(8, 8, []), seed=7)
    call_order: list[Role] = []
    inbox_by_role: dict[Role, list[dict[str, Any]]] = {}
    agents_by_team = {
        team_id: _collect_agent_team(
            call_order=call_order,
            inbox_by_role=inbox_by_role,
        )
        for team_id in TEAM_IDS
    }
    executor = TurnGraphExecutor(
        engine=engine,
        agents_by_team=agents_by_team,  # type: ignore[arg-type]
        bus=MessageBus(),
        arbiter=None,  # type: ignore[arg-type]
    )

    result = executor._node_collect_proposals({})

    assert call_order
    assert call_order[0] == Role.CAPTAIN
    assert len(call_order) == len(ROLES)
    assert call_order[1] == Role.ENGINEER
    assert set(call_order[2:]) == {Role.FIRST_MATE, Role.RADIO_OPERATOR}
    assert result["team_id"] in TEAM_IDS
    proposals = result.get("proposals")
    assert isinstance(proposals, list)
    assert [proposal.role for proposal in proposals] == list(ROLES)

    engineer_inbox = inbox_by_role.get(Role.ENGINEER, [])
    assert any(
        str(entry.get("from_role", "")).lower() == Role.CAPTAIN.value
        and str(entry.get("kind", "")) == "captain_intent"
        for entry in engineer_inbox
    )

    for role in (Role.FIRST_MATE, Role.RADIO_OPERATOR):
        inbox = inbox_by_role.get(role, [])
        assert any(
            str(entry.get("from_role", "")).lower() == Role.CAPTAIN.value
            and str(entry.get("kind", "")) == "captain_intent"
            for entry in inbox
        )
        assert any(
            str(entry.get("from_role", "")).lower() == Role.ENGINEER.value
            and str(entry.get("kind", "")) == "engineer_intent"
            for entry in inbox
        )

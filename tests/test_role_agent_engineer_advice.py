"""Test coverage for role agent engineer advice behavior.
"""

from __future__ import annotations

from sonar_llm.agents.role_agent import RoleAgent
from sonar_llm.agents.vllm_client import SamplingParams
from sonar_llm.types import Role, RoleObservation


class _ClientStub:
    """Represent client stub.
    """
    def __init__(self, response: str) -> None:
        """Initialize a _ClientStub instance.
        
        Args:
            response: Model or service response payload.
        """
        self._response = response

    def chat(self, **_: object) -> str:
        """Validate that chat.
        
        Args:
            **_: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Computed value produced by the routine.
        """
        return self._response


def _engineer_observation(
    *,
    engineer_panels: dict[str, list[str]],
    available_tracks_by_direction: dict[str, list[str]],
    message_inbox: list[dict[str, str]] | None = None,
    blocked_systems: list[str] | None = None,
) -> RoleObservation:
    """Validate that engineer observation.
    
    Args:
        engineer_panels: Collection of engineer panels values.
        available_tracks_by_direction: Collection of available tracks by direction values.
        message_inbox: Collection of message inbox values.
        blocked_systems: Collection of blocked systems values.
    
    Returns:
        Computed value produced by the routine.
    """
    return RoleObservation(
        team_id="blue",
        role=Role.ENGINEER,
        turn=12,
        visible_state={
            "team": {
                "health": 4,
                "systems": {"torpedo": 1, "sonar": 1, "drone": 0, "mine": 0, "silence": 0},
                "surfaced_last_turn": False,
                "engineer_panels": engineer_panels,
                "engineer_blocked_systems": blocked_systems or [],
            }
        },
        message_inbox=message_inbox or [],
        legal_hints={
            "engineer": {
                "available_tracks_by_direction": available_tracks_by_direction,
            }
        },
    )


def test_engineer_adds_auto_repair_move_hint_to_captain() -> None:
    """Validate that engineer adds auto repair move hint to captain.
    """
    agent = RoleAgent(
        team_id="blue",
        role=Role.ENGINEER,
        model="stub-model",
        client=_ClientStub(
            '{"action":{"action_type":"mark_breakdown","payload":{"track":"sonar"}},"outgoing_messages":[]}'
        ),  # type: ignore[arg-type]
        sampling=SamplingParams(temperature=0.0, max_tokens=64, top_p=1.0, seed=1),
    )
    observation = _engineer_observation(
        engineer_panels={
            "W": [],
            "N": ["N.top_mine", "N.top_torpedo"],
            "S": [],
            "E": ["E.top_sonar"],
        },
        available_tracks_by_direction={
            "W": [],
            "N": ["sonar"],
            "S": ["torpedo"],
            "E": [],
        },
    )

    proposal = agent.propose(observation)
    captain_messages = [message for message in proposal.outgoing_messages if message.to_role == Role.CAPTAIN]
    assert captain_messages
    assert any(message.kind == "engineer_route_hint" for message in captain_messages)
    assert any("MOVE N" in message.content for message in captain_messages)
    assert any("Auto-repair opportunity" in message.content for message in captain_messages)


def test_engineer_suggests_surface_when_all_directions_saturated() -> None:
    """Validate that engineer suggests surface when all directions saturated.
    """
    agent = RoleAgent(
        team_id="blue",
        role=Role.ENGINEER,
        model="stub-model",
        client=_ClientStub(
            '{"action":{"action_type":"noop","payload":{}},"outgoing_messages":[]}'
        ),  # type: ignore[arg-type]
        sampling=SamplingParams(temperature=0.0, max_tokens=64, top_p=1.0, seed=2),
    )
    observation = _engineer_observation(
        engineer_panels={
            "W": ["W.top_torpedo", "W.top_mine", "W.top_sonar", "W.lower_radiation_left", "W.lower_radiation_right"],
            "N": ["N.top_mine", "N.top_torpedo", "N.top_sonar", "N.lower_mine", "N.lower_radiation"],
            "S": ["S.top_sonar", "S.top_mine", "S.top_torpedo", "S.lower_torpedo", "S.lower_radiation"],
            "E": ["E.top_sonar", "E.top_silence", "E.top_torpedo", "E.lower_radiation", "E.lower_sonar"],
        },
        available_tracks_by_direction={
            "W": [],
            "N": [],
            "S": [],
            "E": [],
        },
    )

    proposal = agent.propose(observation)
    captain_messages = [message for message in proposal.outgoing_messages if message.to_role == Role.CAPTAIN]
    assert captain_messages
    assert any(message.kind == "engineer_surface_hint" for message in captain_messages)
    assert any("SURFACE" in message.content for message in captain_messages)


def test_engineer_prioritizes_auto_repair_when_captain_priority_system_is_blocked() -> None:
    """Validate that engineer prioritizes auto repair when captain priority system is blocked.
    """
    agent = RoleAgent(
        team_id="blue",
        role=Role.ENGINEER,
        model="stub-model",
        client=_ClientStub(
            '{"action":{"action_type":"mark_breakdown","payload":{"track":"torpedo"}},"outgoing_messages":[]}'
        ),  # type: ignore[arg-type]
        sampling=SamplingParams(temperature=0.0, max_tokens=64, top_p=1.0, seed=3),
    )
    observation = _engineer_observation(
        engineer_panels={
            "W": ["W.top_torpedo", "W.top_mine", "W.top_sonar"],
            "N": [],
            "S": ["S.top_torpedo"],
            "E": [],
        },
        available_tracks_by_direction={
            "W": [],
            "N": ["mine", "torpedo"],
            "S": [],
            "E": ["torpedo", "sonar", "silence"],
        },
        blocked_systems=["torpedo"],
        message_inbox=[
            {
                "from_role": "captain",
                "to_role": "engineer",
                "kind": "priority_plan",
                "content": "Need torpedo soon, avoid breaking it.",
            }
        ],
    )

    proposal = agent.propose(observation)
    captain_messages = [message for message in proposal.outgoing_messages if message.to_role == Role.CAPTAIN]
    assert captain_messages
    assert any(message.kind == "engineer_priority_repair_hint" for message in captain_messages)
    assert any("Priority systems at risk" in message.content for message in captain_messages)
    assert any("MOVE" in message.content for message in captain_messages)

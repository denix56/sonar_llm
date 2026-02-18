"""Test coverage for message bus behavior.
"""

from __future__ import annotations

from sonar_llm.comms import MessageBus
from sonar_llm.types import Message, Role


def test_peek_inbox_does_not_drain_messages() -> None:
    """Validate that peek inbox does not drain messages.
    
    Notes:
        Important flow: this routine coordinates `MessageBus`, `stage_outgoing`,
        `advance_team_turn` to keep validation, transformation, and state updates aligned.
    """
    bus = MessageBus()
    bus.stage_outgoing(
        team_id="blue",
        from_role=Role.CAPTAIN,
        messages=[Message(to_role=Role.ENGINEER, kind="status", content="repair now")],
    )
    bus.advance_team_turn("blue")

    first_peek = bus.peek_inbox(team_id="blue", role=Role.ENGINEER)
    second_peek = bus.peek_inbox(team_id="blue", role=Role.ENGINEER)
    drained = bus.drain_inbox(team_id="blue", role=Role.ENGINEER)

    assert len(first_peek) == 1
    assert len(second_peek) == 1
    assert len(drained) == 1
    assert bus.peek_inbox(team_id="blue", role=Role.ENGINEER) == []


def test_broadcast_system_message_delivers_to_all_roles() -> None:
    """Validate that broadcast system message delivers to all roles.
    """
    bus = MessageBus()

    delivered = bus.broadcast_system_message(
        team_id="red",
        kind="enemy_mine_deployed",
        content="Enemy deployed a mine.",
    )

    assert delivered == len(tuple(Role))
    for role in Role:
        inbox = bus.peek_inbox(team_id="red", role=role)
        assert len(inbox) == 1
        assert inbox[0]["from_role"] == "system"
        assert inbox[0]["to_role"] == role.value
        assert inbox[0]["kind"] == "enemy_mine_deployed"
        assert inbox[0]["content"] == "Enemy deployed a mine."

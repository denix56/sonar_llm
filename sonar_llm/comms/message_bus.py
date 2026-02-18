"""Application logic for sonar_llm.comms.message_bus.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from sonar_llm.types import Message, Role


class MessageBus:
    """Team-scoped delayed delivery mailbox.

    Messages emitted during team turn T become visible to recipients on team turn T+1.
    """

    def __init__(self) -> None:
        """Initialize a MessageBus instance.
        """
        self._inbox: dict[tuple[str, Role], list[dict[str, Any]]] = defaultdict(list)
        self._staged: dict[tuple[str, Role], list[dict[str, Any]]] = defaultdict(list)

    def drain_inbox(self, team_id: str, role: Role) -> list[dict[str, Any]]:
        """Drain inbox.
        
        Args:
            team_id: Identifier of the team this operation targets.
            role: Role identifier used to select prompts or routing behavior.
        
        Returns:
            Ordered collection produced by this routine.
        """
        key = (team_id, role)
        messages = self._inbox.get(key, [])
        self._inbox[key] = []
        return list(messages)

    def peek_inbox(self, team_id: str, role: Role) -> list[dict[str, Any]]:
        """Peek inbox.
        
        Args:
            team_id: Identifier of the team this operation targets.
            role: Role identifier used to select prompts or routing behavior.
        
        Returns:
            Ordered collection produced by this routine.
        """
        key = (team_id, role)
        return list(self._inbox.get(key, []))

    def stage_outgoing(self, team_id: str, from_role: Role, messages: list[Message]) -> int:
        """Stage outgoing.
        
        Args:
            team_id: Identifier of the team this operation targets.
            from_role: Role producing outgoing messages.
            messages: Messages to route between role inboxes.
        
        Returns:
            Computed value produced by the routine.
        """
        sent = 0
        for message in messages:
            self._staged[(team_id, message.to_role)].append(
                {
                    "from_role": from_role.value,
                    "to_role": message.to_role.value,
                    "kind": message.kind,
                    "content": message.content,
                }
            )
            sent += 1
        return sent

    def advance_team_turn(self, team_id: str) -> None:
        """Advance team turn.
        
        Args:
            team_id: Identifier of the team this operation targets.
        """
        keys = [key for key in self._staged if key[0] == team_id]
        for key in keys:
            self._inbox[key].extend(self._staged[key])
            self._staged[key] = []

    def broadcast_system_message(
        self,
        *,
        team_id: str,
        kind: str,
        content: str,
        from_role: str = "system",
        roles: tuple[Role, ...] = tuple(Role),
    ) -> int:
        """Handle broadcast system message.
        
        Args:
            team_id: Identifier of the team this operation targets.
            kind: Kind used by this routine.
            content: Content used by this routine.
            from_role: Role producing outgoing messages.
            roles: Roles used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        delivered = 0
        for role in roles:
            self._inbox[(team_id, role)].append(
                {
                    "from_role": from_role,
                    "to_role": role.value,
                    "kind": kind,
                    "content": content,
                }
            )
            delivered += 1
        return delivered

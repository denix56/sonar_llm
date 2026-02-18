"""Application logic for sonar_llm.rl.prompts.
"""

from __future__ import annotations

import json
from typing import Any

from sonar_llm.agents.prompts import proposal_instructions, system_prompt_for_role
from sonar_llm.types import Role, RoleObservation


def build_training_messages(*, role: Role, observation: RoleObservation) -> list[dict[str, str]]:
    """Build training messages.
    
    Args:
        role: Role identifier used to select prompts or routing behavior.
        observation: Role-specific observation payload for decision making.
    
    Returns:
        Ordered collection produced by this routine.
    """
    user_payload = {
        "observation": {
            "team_id": observation.team_id,
            "role": observation.role.value,
            "turn": observation.turn,
            "visible_state": observation.visible_state,
            "message_inbox": observation.message_inbox,
            "legal_hints": observation.legal_hints.get(observation.role.value, {}),
        }
    }
    return [
        {"role": "system", "content": system_prompt_for_role(role)},
        {"role": "user", "content": proposal_instructions()},
        {"role": "user", "content": json.dumps(user_payload)},
    ]


def messages_to_text(messages: list[dict[str, str]]) -> str:
    """Handle messages to text.
    
    Args:
        messages: Messages to route between role inboxes.
    
    Returns:
        Computed value produced by the routine.
    """
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).upper()
        content = str(message.get("content", ""))
        parts.append(f"{role}:\n{content}")
    return "\n\n".join(parts).strip()


def action_completion_json(action_type: str, payload: dict[str, Any]) -> str:
    """Handle action completion json.
    
    Args:
        action_type: Action type used by this routine.
        payload: Structured payload consumed by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    return json.dumps(
        {
            "action": {
                "action_type": action_type,
                "payload": payload,
            },
            "outgoing_messages": [],
        },
        ensure_ascii=True,
    )


"""Application logic for sonar_llm.agents.parser.
"""

from __future__ import annotations

import json
import re
from typing import Any

from sonar_llm.types import ActionSpec, ActionType, Message, Role, RoleProposal


def parse_role_proposal(role: Role, raw_text: str) -> RoleProposal:
    """Parse role proposal.
    
    Args:
        role: Role identifier used to select prompts or routing behavior.
        raw_text: Raw text to parse into structured values.
    
    Returns:
        Computed value produced by the routine.
    """
    try:
        payload = _parse_json_payload(raw_text)
        action_blob = payload.get("action", {})
        action_type = _coerce_action_type(action_blob.get("action_type", "noop"))
        action_payload = _normalize_action_payload(
            role=role,
            action_type=action_type,
            payload=dict(action_blob.get("payload") or {}),
        )
        action = ActionSpec(
            role=role,
            action_type=action_type,
            payload=action_payload,
        )
        outgoing_messages = _parse_messages(payload.get("outgoing_messages") or [])
        return RoleProposal(role=role, action=action, outgoing_messages=outgoing_messages, raw_text=raw_text)
    except Exception as exc:  # pragma: no cover - defensive path
        fallback = ActionSpec(role=role, action_type=ActionType.NOOP, payload={})
        return RoleProposal(
            role=role,
            action=fallback,
            outgoing_messages=[],
            raw_text=raw_text,
            parse_error=str(exc),
        )


def parse_captain_resolution(raw_text: str) -> list[ActionSpec]:
    """Parse captain resolution.
    
    Args:
        raw_text: Raw text to parse into structured values.
    
    Returns:
        Ordered collection produced by this routine.
    """
    payload = _parse_json_payload(raw_text)
    actions: list[ActionSpec] = []
    for item in payload.get("actions", []):
        role = Role(str(item.get("role", Role.CAPTAIN.value)))
        action_type = _coerce_action_type(item.get("action_type", "noop"))
        action_payload = _normalize_action_payload(
            role=role,
            action_type=action_type,
            payload=dict(item.get("payload") or {}),
        )
        actions.append(ActionSpec(role=role, action_type=action_type, payload=action_payload))
    return actions


def _normalize_action_payload(
    *,
    role: Role,
    action_type: ActionType,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Normalize action payload.
    
    Args:
        role: Role identifier used to select prompts or routing behavior.
        action_type: Action type used by this routine.
        payload: Structured payload consumed by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `dict`, `_extract_direction`,
        `_normalize_engineer_track` to keep validation, transformation, and state updates
        aligned.
    """
    normalized = dict(payload)

    if action_type in {ActionType.MOVE, ActionType.USE_SILENCE}:
        direction = _extract_direction(normalized.get("direction"))
        if direction is not None:
            normalized["direction"] = direction

    if action_type == ActionType.MARK_BREAKDOWN and role == Role.ENGINEER:
        track = _normalize_engineer_track(normalized.get("track"))
        if track is not None:
            normalized["track"] = track

    if action_type == ActionType.USE_DRONE:
        sector = _coerce_int(normalized.get("sector"))
        if sector is not None:
            normalized["sector"] = sector

    if action_type == ActionType.USE_SILENCE:
        distance = _coerce_int(normalized.get("distance"))
        if distance is not None:
            normalized["distance"] = distance

    return normalized


def _extract_direction(value: Any) -> str | None:
    """Extract direction.
    
    Args:
        value: Input value to validate or transform.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `isinstance`, `upper`, `search` to keep
        validation, transformation, and state updates aligned.
    """
    if isinstance(value, str):
        token = value.strip().upper()
        if token in {"N", "S", "E", "W"}:
            return token
        match = re.search(r"\b([NSEW])\b", token)
        if match:
            return match.group(1)
        return None

    if isinstance(value, (list, tuple)):
        for item in value:
            direction = _extract_direction(item)
            if direction is not None:
                return direction
        return None

    return None


def _normalize_engineer_track(value: Any) -> str | None:
    """Normalize engineer track.
    
    Args:
        value: Input value to validate or transform.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `lower`, `split`, `strip` to keep validation,
        transformation, and state updates aligned.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    for token in re.split(r"[^a-z]+", text):
        if token in {"mine", "radiation", "silence", "sonar", "torpedo"}:
            return token
    return None


def _coerce_int(value: Any) -> int | None:
    """Coerce int.
    
    Args:
        value: Input value to validate or transform.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `isinstance`, `strip`, `isdigit` to keep
        validation, transformation, and state updates aligned.
    """
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        token = value.strip()
        if token.isdigit() or (token.startswith("-") and token[1:].isdigit()):
            return int(token)
    if isinstance(value, (list, tuple)):
        for item in value:
            parsed = _coerce_int(item)
            if parsed is not None:
                return parsed
    return None


def _parse_messages(items: list[Any]) -> list[Message]:
    """Parse messages.
    
    Args:
        items: Input items to parse or transform.
    
    Returns:
        Ordered collection produced by this routine.
    """
    messages: list[Message] = []
    for item in items:
        messages.append(
            Message(
                to_role=Role(str(item.get("to_role"))),
                kind=str(item.get("kind", "note")),
                content=str(item.get("content", "")),
            )
        )
    return messages


def _coerce_action_type(raw: Any) -> ActionType:
    """Coerce action type.
    
    Args:
        raw: Raw input value that must be normalized.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    """
    normalized = str(raw).strip().lower()
    for action_type in ActionType:
        if action_type.value == normalized:
            return action_type
    raise ValueError(f"Unknown action_type '{raw}'.")


def _parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse json payload.
    
    Args:
        raw_text: Raw text to parse into structured values.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    
    Notes:
        Important flow: this routine coordinates `strip`, `findall`, `extend` to keep
        validation, transformation, and state updates aligned.
    """
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty model response.")

    candidates = [text]

    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates.extend(fenced)

    if "{" in text and "}" in text:
        start = text.find("{")
        end = text.rfind("}")
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    raise ValueError("Could not parse JSON object from model response.")

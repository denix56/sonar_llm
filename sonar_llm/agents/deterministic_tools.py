"""Application logic for sonar_llm.agents.deterministic_tools.
"""

from __future__ import annotations

import copy
from typing import Any

from sonar_llm.types import Role

_DIRECTIONS = {"N", "S", "E", "W"}
_SECTORS = {1, 2, 3, 4}


def deterministic_action_from_hints(
    *,
    role: Role,
    role_hints: dict[str, Any],
    visible_state: dict[str, Any],
) -> dict[str, Any]:
    """Handle deterministic action from hints.
    
    Args:
        role: Role identifier used to select prompts or routing behavior.
        role_hints: Mapping that provides role hints data.
        visible_state: Visible board state available to the current role.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `_captain_action`, `_first_mate_action`,
        `_engineer_action` to keep validation, transformation, and state updates aligned.
    """
    actions = [item for item in role_hints.get("actions", []) if isinstance(item, dict)]
    if role == Role.CAPTAIN:
        return _captain_action(actions)
    if role == Role.FIRST_MATE:
        return _first_mate_action(actions)
    if role == Role.ENGINEER:
        return _engineer_action(role_hints=role_hints, actions=actions)
    if role == Role.RADIO_OPERATOR:
        return _radio_action(actions=actions, visible_state=visible_state)
    return {"action_type": "noop", "payload": {}}


def action_candidate_is_legal(
    *,
    action_type: str,
    payload: dict[str, Any],
    role_hints: dict[str, Any],
) -> bool:
    """Handle action candidate is legal.
    
    Args:
        action_type: Action type used by this routine.
        payload: Structured payload consumed by this routine.
        role_hints: Mapping that provides role hints data.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `lower`, `get`, `_payload_matches` to keep
        validation, transformation, and state updates aligned.
    """
    normalized_type = str(action_type).strip().lower()
    candidates = [item for item in role_hints.get("actions", []) if isinstance(item, dict)]
    for candidate in candidates:
        if str(candidate.get("action_type", "")).strip().lower() != normalized_type:
            continue
        expected_payload = candidate.get("payload")
        if not isinstance(expected_payload, dict):
            return True
        if _payload_matches(candidate_payload=payload, expected_payload=expected_payload, candidate=candidate):
            return True
    return False


def build_role_tools(
    *,
    role: Role,
    observation: Any,
) -> list[Any]:
    """Build role tools.
    
    Args:
        role: Role identifier used to select prompts or routing behavior.
        observation: Role-specific observation payload for decision making.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `deepcopy`, `get`,
        `deterministic_action_from_hints` to keep validation, transformation, and state updates
        aligned.
    """
    try:
        from langchain_core.tools import StructuredTool
    except Exception:
        return []

    role_hints = copy.deepcopy(observation.legal_hints.get(role.value, {}))
    visible_state = copy.deepcopy(observation.visible_state)

    def get_legal_actions() -> dict[str, Any]:
        """Handle get legal actions.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return {
            "role": role.value,
            "legal_hints": role_hints,
        }

    def choose_deterministic_action() -> dict[str, Any]:
        """Handle choose deterministic action.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        action = deterministic_action_from_hints(
            role=role,
            role_hints=role_hints,
            visible_state=visible_state,
        )
        return {
            "role": role.value,
            "action": action,
            "note": "Deterministic legality-first baseline from legal_hints.",
        }

    def score_action_candidate(
        action_type: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Score action candidate.
        
        Args:
            action_type: Action type used by this routine.
            payload: Structured payload consumed by this routine.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        payload_blob = payload if isinstance(payload, dict) else {}
        legal = action_candidate_is_legal(
            action_type=action_type,
            payload=payload_blob,
            role_hints=role_hints,
        )
        return {
            "role": role.value,
            "action_type": str(action_type).strip().lower(),
            "payload": payload_blob,
            "legal_by_hints": legal,
        }

    return [
        StructuredTool.from_function(
            func=get_legal_actions,
            name="get_legal_actions",
            description=(
                "Return machine-readable legal_hints for the current role. "
                "Use before choosing an action."
            ),
        ),
        StructuredTool.from_function(
            func=choose_deterministic_action,
            name="choose_deterministic_action",
            description=(
                "Return a deterministic, legality-first action baseline for the current role."
            ),
        ),
        StructuredTool.from_function(
            func=score_action_candidate,
            name="score_action_candidate",
            description=(
                "Validate whether a proposed action_type/payload is legal under current legal_hints."
            ),
        ),
    ]


def _captain_action(actions: list[dict[str, Any]]) -> dict[str, Any]:
    """Handle captain action.
    
    Args:
        actions: Actions involved in this operation.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `any`, `get`, `_first_direction` to keep
        validation, transformation, and state updates aligned.
    """
    for action in actions:
        if str(action.get("action_type", "")).lower() != "move":
            continue
        payload = action.get("payload", {})
        if not isinstance(payload, dict):
            continue
        direction = _first_direction(payload.get("direction"))
        if direction is not None:
            return {"action_type": "move", "payload": {"direction": direction}}
    if any(str(action.get("action_type", "")).lower() == "surface" for action in actions):
        return {"action_type": "surface", "payload": {}}
    return {"action_type": "noop", "payload": {}}


def _first_mate_action(actions: list[dict[str, Any]]) -> dict[str, Any]:
    """Handle first mate action.
    
    Args:
        actions: Actions involved in this operation.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `lower`, `get`, `isinstance` to keep
        validation, transformation, and state updates aligned.
    """
    for action in actions:
        if str(action.get("action_type", "")).lower() == "charge_system":
            payload = action.get("payload", {})
            if isinstance(payload, dict):
                system = str(payload.get("system", "")).strip().lower()
                if system:
                    return {"action_type": "charge_system", "payload": {"system": system}}
    for preferred in ("use_drone", "use_sonar"):
        for action in actions:
            if str(action.get("action_type", "")).lower() != preferred:
                continue
            payload = action.get("payload", {})
            if isinstance(payload, dict) and payload:
                sector = payload.get("sector")
                if isinstance(sector, int) and sector in _SECTORS:
                    return {"action_type": preferred, "payload": {"sector": sector}}
            return {"action_type": preferred, "payload": {}}
    return {"action_type": "noop", "payload": {}}


def _engineer_action(
    *,
    role_hints: dict[str, Any],
    actions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Handle engineer action.
    
    Args:
        role_hints: Mapping that provides role hints data.
        actions: Actions involved in this operation.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `get`, `isinstance`, `lower` to keep
        validation, transformation, and state updates aligned.
    """
    by_direction = role_hints.get("available_tracks_by_direction", {})
    if isinstance(by_direction, dict):
        for direction in ("N", "E", "S", "W"):
            tracks = by_direction.get(direction)
            if not isinstance(tracks, list):
                continue
            for track in tracks:
                token = str(track).strip().lower()
                if token:
                    return {"action_type": "mark_breakdown", "payload": {"track": token}}
    for action in actions:
        if str(action.get("action_type", "")).lower() == "mark_breakdown":
            payload = action.get("payload", {})
            if isinstance(payload, dict):
                track = str(payload.get("track", "")).strip().lower()
                if track:
                    return {"action_type": "mark_breakdown", "payload": {"track": track}}
    return {"action_type": "noop", "payload": {}}


def _radio_action(
    *,
    actions: list[dict[str, Any]],
    visible_state: dict[str, Any],
) -> dict[str, Any]:
    """Handle radio action.
    
    Args:
        actions: Actions involved in this operation.
        visible_state: Visible board state available to the current role.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `_preferred_sector_from_visible`, `get`,
        `lower` to keep validation, transformation, and state updates aligned.
    """
    preferred_sector = _preferred_sector_from_visible(visible_state)
    for action in actions:
        if str(action.get("action_type", "")).lower() != "track_enemy":
            continue
        payload = action.get("payload", {})
        if not isinstance(payload, dict):
            return {"action_type": "track_enemy", "payload": {}}
        if preferred_sector in _SECTORS:
            return {"action_type": "track_enemy", "payload": {"sector": preferred_sector}}
        sector = payload.get("sector")
        if isinstance(sector, int) and sector in _SECTORS:
            return {"action_type": "track_enemy", "payload": {"sector": sector}}
        return {"action_type": "track_enemy", "payload": {}}
    return {"action_type": "noop", "payload": {}}


def _preferred_sector_from_visible(visible_state: dict[str, Any]) -> int | None:
    """Handle preferred sector from visible.
    
    Args:
        visible_state: Visible board state available to the current role.
    
    Returns:
        Computed value produced by the routine.
    """
    team_blob = visible_state.get("team", {})
    if not isinstance(team_blob, dict):
        return None
    sector = team_blob.get("enemy_surface_sector")
    try:
        normalized = int(sector)
    except (TypeError, ValueError):
        return None
    return normalized if normalized in _SECTORS else None


def _first_direction(raw: Any) -> str | None:
    """Handle first direction.
    
    Args:
        raw: Raw input value that must be normalized.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `isinstance`, `upper`, `_first_direction` to
        keep validation, transformation, and state updates aligned.
    """
    if isinstance(raw, str):
        token = raw.strip().upper()
        return token if token in _DIRECTIONS else None
    if isinstance(raw, list):
        for item in raw:
            token = _first_direction(item)
            if token is not None:
                return token
    return None


def _payload_matches(
    *,
    candidate_payload: dict[str, Any],
    expected_payload: dict[str, Any],
    candidate: dict[str, Any],
) -> bool:
    """Handle payload matches.
    
    Args:
        candidate_payload: Mapping that provides candidate payload data.
        expected_payload: Mapping that provides expected payload data.
        candidate: Candidate value being evaluated.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `items`, `get`, `isinstance` to keep
        validation, transformation, and state updates aligned.
    """
    for key, expected_value in expected_payload.items():
        actual_value = candidate_payload.get(key)
        if isinstance(expected_value, list):
            options = {_normalize_scalar(item) for item in expected_value}
            if _normalize_scalar(actual_value) not in options:
                return False
            continue
        if isinstance(expected_value, str) and expected_value.startswith("<") and expected_value.endswith(">"):
            if expected_value == "<int>" and not isinstance(actual_value, int):
                return False
            continue
        if _normalize_scalar(actual_value) != _normalize_scalar(expected_value):
            return False

    available_targets = candidate.get("available_targets")
    if isinstance(available_targets, list):
        target_x = candidate_payload.get("target_x")
        target_y = candidate_payload.get("target_y")
        if not (isinstance(target_x, int) and isinstance(target_y, int)):
            return False
        if not any(
            isinstance(item, dict)
            and int(item.get("x", -999)) == target_x
            and int(item.get("y", -999)) == target_y
            for item in available_targets
        ):
            return False
    return True


def _normalize_scalar(value: Any) -> Any:
    """Normalize scalar.
    
    Args:
        value: Input value to validate or transform.
    
    Returns:
        Computed value produced by the routine.
    """
    if isinstance(value, str):
        return value.strip().lower()
    return value

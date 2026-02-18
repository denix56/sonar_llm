"""Application logic for sonar_llm.agents.role_agent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from sonar_llm.agents.deterministic_tools import build_role_tools
from sonar_llm.agents.parser import parse_captain_resolution, parse_role_proposal
from sonar_llm.agents.prompts import (
    captain_tiebreak_instructions,
    proposal_instructions,
    system_prompt_for_role,
)
from sonar_llm.agents.schemas import CaptainResolutionSchema, RoleProposalSchema
from sonar_llm.game.state import (
    ENGINEER_AUTO_REPAIR_GROUPS,
    ENGINEER_DIRECTIONS,
    ENGINEER_NODE_TRACK,
    ENGINEER_TRACK_NODE_IDS_BY_DIRECTION,
    ENGINEER_TRACK_TO_SYSTEMS,
)
from sonar_llm.agents.vllm_client import SamplingParams, VLLMClient
from sonar_llm.types import ActionSpec, ActionType, Message, Role, RoleObservation, RoleProposal


@dataclass
class RoleAgent:
    """Represent role agent.
    
    Attributes:
        team_id: Identifier of the team this operation targets.
        role: Role identifier used to select prompts or routing behavior.
        model: Model identifier to use for inference.
        client: Client used by this routine.
        sampling: Sampling used by this routine.
    """
    team_id: str
    role: Role
    model: str
    client: VLLMClient
    sampling: SamplingParams

    def propose(self, observation: RoleObservation) -> RoleProposal:
        """Handle propose.
        
        Args:
            observation: Role-specific observation payload for decision making.
        
        Returns:
            Computed value produced by the routine.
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
        messages = [
            {"role": "system", "content": system_prompt_for_role(self.role)},
            {"role": "user", "content": proposal_instructions()},
            {"role": "user", "content": json.dumps(user_payload)},
        ]
        try:
            text = self.client.chat(
                model=self.model,
                messages=messages,
                sampling=self.sampling,
                output_schema=RoleProposalSchema,
                tools=build_role_tools(role=self.role, observation=observation),
                require_tool_call=False,
            )
        except Exception as exc:
            return RoleProposal(
                role=self.role,
                action=ActionSpec(
                    role=self.role,
                    action_type=ActionType.NOOP,
                    payload={},
                ),
                outgoing_messages=[],
                raw_text="",
                parse_error=f"proposal_generation_failed: {exc}",
            )
        proposal = parse_role_proposal(role=self.role, raw_text=text)
        if self.role != Role.ENGINEER:
            return proposal
        return _augment_engineer_advice(observation=observation, proposal=proposal)

    def resolve_conflicts(
        self,
        *,
        game_snapshot: dict[str, Any],
        candidate_proposals: list[RoleProposal],
        validation_errors: list[str],
        legal_hints: dict[str, Any],
    ) -> list[ActionSpec]:
        """Resolve conflicts.
        
        Args:
            game_snapshot: Mapping that provides game snapshot data.
            candidate_proposals: Collection of candidate proposals values.
            validation_errors: Collection of validation errors values.
            legal_hints: Precomputed legal-action hints for the acting team.
        
        Returns:
            Ordered collection produced by this routine.
        
        Raises:
            ValueError: If provided values are malformed or out of the accepted range.
        
        Notes:
            Important flow: this routine coordinates `chat`, `ValueError`,
            `parse_captain_resolution` to keep validation, transformation, and state updates
            aligned.
        """
        if self.role != Role.CAPTAIN:
            raise ValueError("Only captain agent can resolve conflicts.")
        payload = {
            "team_id": self.team_id,
            "snapshot": game_snapshot,
            # Keep candidate shape aligned with CaptainResolutionSchema to reduce
            # schema drift in model outputs.
            "candidate_proposals": [proposal_to_resolution_dict(p) for p in candidate_proposals],
            "validation_errors": validation_errors,
            "legal_hints": legal_hints,
        }
        messages = [
            {"role": "system", "content": system_prompt_for_role(self.role)},
            {"role": "user", "content": captain_tiebreak_instructions()},
            {"role": "user", "content": json.dumps(payload)},
        ]
        try:
            text = self.client.chat(
                model=self.model,
                messages=messages,
                sampling=self.sampling,
                output_schema=CaptainResolutionSchema,
                require_tool_call=False,
            )
        except Exception:
            return [ActionSpec(role=Role.CAPTAIN, action_type=ActionType.NOOP, payload={})]
        try:
            actions = parse_captain_resolution(text)
            if not actions:
                raise ValueError("Captain returned empty actions.")
            return actions
        except Exception:
            return [ActionSpec(role=Role.CAPTAIN, action_type=ActionType.NOOP, payload={})]


def proposal_to_dict(proposal: RoleProposal) -> dict[str, Any]:
    """Handle proposal to dict.
    
    Args:
        proposal: Proposal used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    return {
        "role": proposal.role.value,
        "action": {
            "action_type": proposal.action.action_type.value,
            "payload": dict(proposal.action.payload),
        },
        "outgoing_messages": [
            {
                "to_role": message.to_role.value,
                "kind": message.kind,
                "content": message.content,
            }
            for message in proposal.outgoing_messages
        ],
        "parse_error": proposal.parse_error,
    }


def proposal_to_resolution_dict(proposal: RoleProposal) -> dict[str, Any]:
    """Normalize proposal shape for captain conflict-resolution prompts."""
    return {
        "role": proposal.role.value,
        "action_type": proposal.action.action_type.value,
        "payload": dict(proposal.action.payload),
        "outgoing_messages": [
            {
                "to_role": message.to_role.value,
                "kind": message.kind,
                "content": message.content,
            }
            for message in proposal.outgoing_messages
        ],
        "parse_error": proposal.parse_error,
    }


def _augment_engineer_advice(
    *,
    observation: RoleObservation,
    proposal: RoleProposal,
) -> RoleProposal:
    """Handle augment engineer advice.
    
    Args:
        observation: Role-specific observation payload for decision making.
        proposal: Proposal used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    message = _engineer_navigation_advice(observation)
    if message is None:
        return proposal
    if any(
        existing.to_role == message.to_role
        and existing.kind == message.kind
        and existing.content == message.content
        for existing in proposal.outgoing_messages
    ):
        return proposal
    return RoleProposal(
        role=proposal.role,
        action=proposal.action,
        outgoing_messages=[*proposal.outgoing_messages, message],
        raw_text=proposal.raw_text,
        parse_error=proposal.parse_error,
    )


def _engineer_navigation_advice(observation: RoleObservation) -> Message | None:
    """Handle engineer navigation advice.
    
    Args:
        observation: Role-specific observation payload for decision making.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `_dict`, `_marked_engineer_nodes`,
        `_available_tracks_by_direction` to keep validation, transformation, and state updates
        aligned.
    """
    team_state = _dict(observation.visible_state.get("team"))
    marked_nodes = _marked_engineer_nodes(team_state.get("engineer_panels"))
    available_by_direction = _available_tracks_by_direction(observation.legal_hints)
    captain_priority_systems = _captain_priority_systems_from_inbox(observation.message_inbox)
    blocked_systems = set(_string_list(team_state.get("engineer_blocked_systems")))
    priority_blocked = sorted(s for s in captain_priority_systems if s in blocked_systems)
    unavoidable_priority_break = _priority_break_unavoidable(
        marked_nodes=marked_nodes,
        available_by_direction=available_by_direction,
        priority_systems=captain_priority_systems,
    )

    if all(not tracks for tracks in available_by_direction.values()):
        return Message(
            to_role=Role.CAPTAIN,
            kind="engineer_surface_hint",
            content="Engineer board is saturated in all directions. Recommend SURFACE.",
        )

    baseline_best_missing = min(_missing_counts(marked_nodes).values())
    direction_options: dict[str, tuple[list[str], int]] = {}
    for direction in ENGINEER_DIRECTIONS:
        tracks = available_by_direction.get(direction, ())
        if not tracks:
            continue
        best_completed: list[str] = []
        best_missing = 99
        for track in tracks:
            node_id = _first_unmarked_node(
                direction=direction,
                track=track,
                marked_nodes=marked_nodes,
            )
            if node_id is None:
                continue
            after_marks = set(marked_nodes)
            after_marks.add(node_id)
            missing_counts = _missing_counts(after_marks)
            missing_best = min(missing_counts.values())
            completed = sorted(
                [group for group, missing in missing_counts.items() if missing == 0]
            )
            candidate_key = (
                int(bool(completed)),
                -missing_best,
                -len(completed),
            )
            current_key = (
                int(bool(best_completed)),
                -best_missing,
                -len(best_completed),
            )
            if candidate_key > current_key:
                best_completed = completed
                best_missing = missing_best
        if best_missing < 99:
            direction_options[direction] = (best_completed, best_missing)

    if not direction_options:
        return None

    priority_groups = _priority_auto_repair_groups(captain_priority_systems)
    priority_complete_dirs = sorted(
        [
            direction
            for direction, (completed, _) in direction_options.items()
            if any(group in priority_groups for group in completed)
        ]
    )
    if captain_priority_systems and (priority_blocked or unavoidable_priority_break):
        if priority_complete_dirs:
            return Message(
                to_role=Role.CAPTAIN,
                kind="engineer_priority_repair_hint",
                content=(
                    f"Priority systems at risk ({'/'.join(sorted(captain_priority_systems))}). "
                    f"Recommend MOVE {'/'.join(priority_complete_dirs)} to trigger priority auto-repair."
                ),
            )
        best_missing_after = min(missing for _, missing in direction_options.values())
        best_dirs = sorted(
            [
                direction
                for direction, (_, missing) in direction_options.items()
                if missing == best_missing_after
            ]
        )
        return Message(
            to_role=Role.CAPTAIN,
            kind="engineer_priority_repair_hint",
            content=(
                f"Priority systems at risk ({'/'.join(sorted(captain_priority_systems))}). "
                f"Recommend MOVE {'/'.join(best_dirs)} to accelerate auto-repair."
            ),
        )

    complete_dirs = sorted(
        [
            direction
            for direction, (completed, _) in direction_options.items()
            if completed
        ]
    )
    if complete_dirs:
        completed_groups = sorted(
            {
                group
                for direction in complete_dirs
                for group in direction_options[direction][0]
            }
        )
        return Message(
            to_role=Role.CAPTAIN,
            kind="engineer_route_hint",
            content=(
                f"Auto-repair opportunity: prefer MOVE {'/'.join(complete_dirs)} "
                f"to complete {','.join(completed_groups)}."
            ),
        )

    best_missing_after = min(missing for _, missing in direction_options.values())
    if best_missing_after >= baseline_best_missing:
        return None
    best_dirs = sorted(
        [
            direction
            for direction, (_, missing) in direction_options.items()
            if missing == best_missing_after
        ]
    )
    if best_missing_after == 1:
        outcome = "puts auto-repair one mark away"
    else:
        outcome = f"reduces closest auto-repair to {best_missing_after} marks"
    return Message(
        to_role=Role.CAPTAIN,
        kind="engineer_route_hint",
        content=f"Auto-repair setup: prefer MOVE {'/'.join(best_dirs)}; this {outcome}.",
    )


def _dict(raw: Any) -> dict[str, Any]:
    """Handle dict.
    
    Args:
        raw: Raw input value that must be normalized.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    if isinstance(raw, dict):
        return {str(key): value for key, value in raw.items()}
    return {}


def _string_list(raw: Any) -> list[str]:
    """Handle string list.
    
    Args:
        raw: Raw input value that must be normalized.
    
    Returns:
        Ordered collection produced by this routine.
    """
    if not isinstance(raw, list):
        return []
    return [str(item).lower() for item in raw if isinstance(item, str)]


def _marked_engineer_nodes(raw_panels: Any) -> set[str]:
    """Handle marked engineer nodes.
    
    Args:
        raw_panels: Raw panels used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `_dict`, `set`, `get` to keep validation,
        transformation, and state updates aligned.
    """
    panels = _dict(raw_panels)
    marked_nodes: set[str] = set()
    for direction in ENGINEER_DIRECTIONS:
        nodes = panels.get(direction)
        if not isinstance(nodes, list):
            continue
        for node_id in nodes:
            if isinstance(node_id, str):
                marked_nodes.add(node_id)
    return marked_nodes


def _available_tracks_by_direction(legal_hints: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """Handle available tracks by direction.
    
    Args:
        legal_hints: Precomputed legal-action hints for the acting team.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    engineer_hints = legal_hints
    if "available_tracks_by_direction" not in engineer_hints:
        engineer_hints = _dict(legal_hints.get("engineer"))
    available_blob = _dict(engineer_hints.get("available_tracks_by_direction"))
    return {
        direction: tuple(_string_list(available_blob.get(direction)))
        for direction in ENGINEER_DIRECTIONS
    }


def _missing_counts(marked_nodes: set[str]) -> dict[str, int]:
    """Handle missing counts.
    
    Args:
        marked_nodes: Marked nodes used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    return {
        group: sum(1 for node_id in nodes if node_id not in marked_nodes)
        for group, nodes in ENGINEER_AUTO_REPAIR_GROUPS.items()
    }


def _first_unmarked_node(
    *,
    direction: str,
    track: str,
    marked_nodes: set[str],
) -> str | None:
    """Handle first unmarked node.
    
    Args:
        direction: Cardinal direction used for movement or panel selection.
        track: Track used by this routine.
        marked_nodes: Marked nodes used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    node_ids = ENGINEER_TRACK_NODE_IDS_BY_DIRECTION.get(direction, {}).get(track, ())
    for node_id in node_ids:
        if node_id not in marked_nodes:
            return node_id
    return None


def _captain_priority_systems_from_inbox(message_inbox: list[dict[str, Any]]) -> set[str]:
    """Handle captain priority systems from inbox.
    
    Args:
        message_inbox: Collection of message inbox values.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `set`, `lower`, `str` to keep validation,
        transformation, and state updates aligned.
    """
    systems: set[str] = set()
    keywords = ("torpedo", "mine", "silence", "sonar", "drone")
    for message in message_inbox:
        from_role = str(message.get("from_role", "")).lower()
        if from_role != Role.CAPTAIN.value:
            continue
        blob = f"{message.get('kind', '')} {message.get('content', '')}".lower()
        for keyword in keywords:
            if keyword in blob:
                systems.add(keyword)
    return systems


def _priority_auto_repair_groups(priority_systems: set[str]) -> set[str]:
    """Handle priority auto repair groups.
    
    Args:
        priority_systems: Priority systems used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `set`, `items`, `get` to keep validation,
        transformation, and state updates aligned.
    """
    if not priority_systems:
        return set()
    groups: set[str] = set()
    for group_name, nodes in ENGINEER_AUTO_REPAIR_GROUPS.items():
        group_systems: set[str] = set()
        for node_id in nodes:
            track = ENGINEER_NODE_TRACK.get(node_id)
            if track is None:
                continue
            group_systems.update(ENGINEER_TRACK_TO_SYSTEMS.get(track, ()))
        if group_systems & priority_systems:
            groups.add(group_name)
    return groups


def _priority_break_unavoidable(
    *,
    marked_nodes: set[str],
    available_by_direction: dict[str, tuple[str, ...]],
    priority_systems: set[str],
) -> bool:
    """Handle priority break unavoidable.
    
    Args:
        marked_nodes: Marked nodes used by this routine.
        available_by_direction: Mapping that provides available by direction data.
        priority_systems: Priority systems used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `get`, `_first_unmarked_node`, `set` to keep
        validation, transformation, and state updates aligned.
    """
    if not priority_systems:
        return False
    any_candidate = False
    any_safe = False
    for direction in ENGINEER_DIRECTIONS:
        tracks = available_by_direction.get(direction, ())
        for track in tracks:
            node_id = _first_unmarked_node(
                direction=direction,
                track=track,
                marked_nodes=marked_nodes,
            )
            if node_id is None:
                continue
            any_candidate = True
            node_track = ENGINEER_NODE_TRACK.get(node_id, "")
            systems = set(ENGINEER_TRACK_TO_SYSTEMS.get(node_track, ()))
            if not (systems & priority_systems):
                any_safe = True
    if not any_candidate:
        return False
    return not any_safe

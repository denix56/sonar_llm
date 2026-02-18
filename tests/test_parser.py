"""Test coverage for parser behavior.
"""

from __future__ import annotations

from sonar_llm.agents.parser import parse_captain_resolution, parse_role_proposal
from sonar_llm.types import ActionType, Role


def test_parse_role_proposal_with_fenced_json() -> None:
    """Validate that parse role proposal with fenced json.
    """
    raw = """
Some commentary
```json
{
  "action": {"action_type": "move", "payload": {"direction": "N"}},
  "outgoing_messages": [
    {"to_role": "first_mate", "kind": "coord", "content": "move north"}
  ]
}
```
"""
    proposal = parse_role_proposal(Role.CAPTAIN, raw)
    assert proposal.parse_error is None
    assert proposal.action.action_type == ActionType.MOVE
    assert proposal.action.payload["direction"] == "N"
    assert proposal.outgoing_messages[0].to_role == Role.FIRST_MATE


def test_parse_role_proposal_malformed_falls_back_to_noop() -> None:
    """Validate that parse role proposal malformed falls back to noop.
    """
    raw = "not-json-response"
    proposal = parse_role_proposal(Role.ENGINEER, raw)
    assert proposal.parse_error is not None
    assert proposal.action.action_type == ActionType.NOOP
    assert proposal.outgoing_messages == []


def test_parse_role_proposal_normalizes_captain_direction_list() -> None:
    """Validate that parse role proposal normalizes captain direction list.
    """
    raw = """
{
  "action": {"action_type": "move", "payload": {"direction": ["S", "W"]}},
  "outgoing_messages": []
}
"""
    proposal = parse_role_proposal(Role.CAPTAIN, raw)
    assert proposal.parse_error is None
    assert proposal.action.action_type == ActionType.MOVE
    assert proposal.action.payload["direction"] == "S"


def test_parse_role_proposal_normalizes_engineer_track_node_id() -> None:
    """Validate that parse role proposal normalizes engineer track node identifier.
    """
    raw = """
{
  "action": {"action_type": "mark_breakdown", "payload": {"track": "N.lower_mine"}},
  "outgoing_messages": []
}
"""
    proposal = parse_role_proposal(Role.ENGINEER, raw)
    assert proposal.parse_error is None
    assert proposal.action.action_type == ActionType.MARK_BREAKDOWN
    assert proposal.action.payload["track"] == "mine"


def test_parse_captain_resolution_normalizes_payloads() -> None:
    """Validate that parse captain resolution normalizes payloads.
    """
    raw = """
{
  "actions": [
    {"role": "captain", "action_type": "move", "payload": {"direction": ["E", "N"]}},
    {"role": "engineer", "action_type": "mark_breakdown", "payload": {"track": "E.top_silence"}}
  ]
}
"""
    actions = parse_captain_resolution(raw)
    assert actions[0].action_type == ActionType.MOVE
    assert actions[0].payload["direction"] == "E"
    assert actions[1].action_type == ActionType.MARK_BREAKDOWN
    assert actions[1].payload["track"] == "silence"

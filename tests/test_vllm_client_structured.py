"""Test coverage for vllm client structured behavior.
"""

from __future__ import annotations

import pytest

from sonar_llm.agents.schemas import RoleProposalSchema
from sonar_llm.agents.vllm_client import (
    _extract_json_object,
    _is_tool_call_unsupported_error,
    _schema_dump,
)


def test_extract_json_object_from_fenced_block() -> None:
    """Validate that extract json object from fenced block.
    """
    raw = "```json\n{\"action\":{\"action_type\":\"noop\",\"payload\":{}},\"outgoing_messages\":[]}\n```"
    parsed = _extract_json_object(raw)
    assert parsed["action"]["action_type"] == "noop"


def test_schema_dump_validates_payload() -> None:
    """Validate that schema dump validates payload.
    """
    payload = {
        "action": {"action_type": "move", "payload": {"direction": "N"}},
        "outgoing_messages": [],
    }
    dumped = _schema_dump(RoleProposalSchema, payload)
    assert dumped["action"]["action_type"] == "move"


def test_schema_dump_rejects_non_object_payload() -> None:
    """Validate that schema dump rejects non object payload.
    """
    with pytest.raises(ValueError):
        _schema_dump(RoleProposalSchema, ["bad"])  # type: ignore[arg-type]


def test_tool_call_unsupported_error_marker() -> None:
    """Validate that tool call unsupported error marker.
    """
    assert _is_tool_call_unsupported_error(RuntimeError("tool_choice is unsupported"))
    assert _is_tool_call_unsupported_error(
        RuntimeError("Error in extracting tool call from response: JSONDecodeError: Expecting value")
    )
    assert not _is_tool_call_unsupported_error(RuntimeError("network timeout"))

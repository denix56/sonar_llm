from __future__ import annotations

from sonar_llm.agents.schemas import CaptainResolutionSchema


def test_captain_resolution_schema_accepts_flat_action_shape() -> None:
    payload = {
        "actions": [
            {
                "role": "captain",
                "action_type": "move",
                "payload": {"direction": "N"},
            }
        ]
    }
    parsed = CaptainResolutionSchema.model_validate(payload)
    assert parsed.actions[0].role == "captain"
    assert parsed.actions[0].action_type == "move"
    assert parsed.actions[0].payload == {"direction": "N"}


def test_captain_resolution_schema_normalizes_nested_action_shape() -> None:
    payload = {
        "actions": [
            {
                "role": "captain",
                "action": {
                    "action_type": "move",
                    "payload": {"direction": "E"},
                },
            }
        ]
    }
    parsed = CaptainResolutionSchema.model_validate(payload)
    assert parsed.actions[0].role == "captain"
    assert parsed.actions[0].action_type == "move"
    assert parsed.actions[0].payload == {"direction": "E"}

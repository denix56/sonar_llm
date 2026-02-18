"""Test coverage for deterministic tools behavior.
"""

from __future__ import annotations

from sonar_llm.agents.deterministic_tools import (
    action_candidate_is_legal,
    deterministic_action_from_hints,
)
from sonar_llm.types import Role


def test_deterministic_captain_action_prefers_first_legal_move() -> None:
    """Validate that deterministic captain action prefers first legal move.
    """
    action = deterministic_action_from_hints(
        role=Role.CAPTAIN,
        role_hints={
            "actions": [
                {"action_type": "move", "payload": {"direction": ["E", "N"]}},
                {"action_type": "surface"},
            ]
        },
        visible_state={},
    )
    assert action == {"action_type": "move", "payload": {"direction": "E"}}


def test_deterministic_engineer_action_uses_available_tracks_by_direction() -> None:
    """Validate that deterministic engineer action uses available tracks by direction.
    """
    action = deterministic_action_from_hints(
        role=Role.ENGINEER,
        role_hints={
            "available_tracks_by_direction": {
                "W": [],
                "N": ["torpedo", "mine"],
                "S": [],
                "E": [],
            },
            "actions": [{"action_type": "noop"}],
        },
        visible_state={},
    )
    assert action == {"action_type": "mark_breakdown", "payload": {"track": "torpedo"}}


def test_deterministic_radio_action_prefers_known_surface_sector() -> None:
    """Validate that deterministic radio action prefers known surface sector.
    """
    action = deterministic_action_from_hints(
        role=Role.RADIO_OPERATOR,
        role_hints={
            "actions": [
                {"action_type": "track_enemy", "payload": {}},
                {"action_type": "noop"},
            ]
        },
        visible_state={"team": {"enemy_surface_sector": 4}},
    )
    assert action == {"action_type": "track_enemy", "payload": {"sector": 4}}


def test_action_candidate_legality_checks_available_targets() -> None:
    """Validate that action candidate legality checks available targets.
    """
    legal_hints = {
        "actions": [
            {
                "action_type": "use_mine",
                "payload": {"target_x": "<int>", "target_y": "<int>"},
                "available_targets": [{"x": 2, "y": 3}],
            }
        ]
    }
    assert action_candidate_is_legal(
        action_type="use_mine",
        payload={"target_x": 2, "target_y": 3},
        role_hints=legal_hints,
    )
    assert not action_candidate_is_legal(
        action_type="use_mine",
        payload={"target_x": 1, "target_y": 3},
        role_hints=legal_hints,
    )
    assert not action_candidate_is_legal(
        action_type="use_mine",
        payload={},
        role_hints=legal_hints,
    )

"""Test coverage for prompts behavior.
"""

from __future__ import annotations

from sonar_llm.agents.prompts import (
    captain_tiebreak_instructions,
    proposal_instructions,
    system_prompt_for_role,
)
from sonar_llm.types import Role


def test_engineer_prompt_removes_explicit_card_reference_text() -> None:
    """Validate that engineer prompt removes explicit card reference text.
    """
    prompt = system_prompt_for_role(Role.ENGINEER)
    assert "Reference card:" not in prompt
    assert "mark_breakdown" in prompt


def test_first_mate_prompt_removes_explicit_card_reference_text() -> None:
    """Validate that first mate prompt removes explicit card reference text.
    """
    prompt = system_prompt_for_role(Role.FIRST_MATE)
    assert "Reference card:" not in prompt
    assert "Drone asks whether the enemy is in a chosen sector" in prompt


def test_prompts_do_not_include_scanned_card_reference_prefix() -> None:
    """Validate that prompts do not include scanned card reference prefix.
    """
    prompt = system_prompt_for_role(Role.CAPTAIN)
    assert "Reference card:" not in prompt
    assert "Reference map card:" not in prompt


def test_all_roles_include_no_invented_mechanics_guardrail() -> None:
    """Validate that each role prompt includes explicit anti-hallucination mechanics guidance."""
    for role in Role:
        prompt = system_prompt_for_role(role)
        assert "Never invent mechanics." in prompt


def test_shared_prompt_instructions_include_no_invented_mechanics_guardrail() -> None:
    """Validate that shared proposal and tiebreak prompts include anti-hallucination guidance."""
    assert "Never invent mechanics." in proposal_instructions()
    assert "Never invent mechanics." in captain_tiebreak_instructions()

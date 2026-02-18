"""Test coverage for eval tracker behavior.
"""

from __future__ import annotations

import pytest

from sonar_llm.eval.tracker import EpisodeMetrics, EpisodeTracker, summarize_run
from sonar_llm.orchestrator.arbiter import ArbiterDecision
from sonar_llm.types import ActionSpec, ActionType, Message, Role, RoleProposal


def _proposal(
    *,
    role: Role,
    action_type: ActionType,
    payload: dict[str, object] | None = None,
    messages: list[str] | None = None,
    parse_error: str | None = None,
) -> RoleProposal:
    """Validate that proposal.
    
    Args:
        role: Role identifier used to select prompts or routing behavior.
        action_type: Action type used by this routine.
        payload: Structured payload consumed by this routine.
        messages: Messages to route between role inboxes.
        parse_error: Parse error used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    return RoleProposal(
        role=role,
        action=ActionSpec(
            role=role,
            action_type=action_type,
            payload=dict(payload or {}),
        ),
        outgoing_messages=[
            Message(to_role=Role.CAPTAIN, kind="note", content=content)
            for content in (messages or [])
        ],
        parse_error=parse_error,
    )


def test_episode_tracker_record_turn_and_finalize() -> None:
    """Validate that episode tracker record turn and finalize.
    
    Notes:
        Important flow: this routine coordinates `EpisodeTracker`, `ArbiterDecision`,
        `record_turn` to keep validation, transformation, and state updates aligned.
    """
    tracker = EpisodeTracker(episode_id=42)
    proposals = [
        _proposal(
            role=Role.CAPTAIN,
            action_type=ActionType.MOVE,
            payload={"direction": "N"},
            messages=["We should move north now."],
        ),
        _proposal(
            role=Role.ENGINEER,
            action_type=ActionType.MARK_BREAKDOWN,
            payload={"track": "weapons"},
            messages=["panel updates incoming"],
        ),
        _proposal(
            role=Role.RADIO_OPERATOR,
            action_type=ActionType.TRACK_ENEMY,
            payload={"sector": 2},
            parse_error="invalid json",
        ),
    ]
    decision = ArbiterDecision(
        actions=[
            ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.MOVE,
                payload={"direction": "N"},
            ),
            ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.NOOP,
                payload={},
            ),
            ActionSpec(
                role=Role.RADIO_OPERATOR,
                action_type=ActionType.TRACK_ENEMY,
                payload={"sector": 2},
            ),
        ],
        resolution_source="captain_tiebreak",
    )

    tracker.record_turn(
        proposals=proposals,
        decision=decision,
        state_first_contact_turn=4,
    )
    metrics = tracker.finalize(winner="blue")

    assert metrics.episode_id == 42
    assert metrics.winner == "blue"
    assert metrics.turns == 1
    assert metrics.arbiter_intervention_rate == pytest.approx(1.0)
    assert metrics.captain_tiebreak_rate == pytest.approx(1.0)
    assert metrics.illegal_proposals_by_role == {"engineer": 1, "radio_operator": 1}
    assert metrics.message_volume_by_role["captain"] == 1
    assert metrics.message_volume_by_role["engineer"] == 1
    assert metrics.message_consistency_score == pytest.approx(2.0 / 3.0)
    assert metrics.first_contact_turn == 4


def test_episode_tracker_finalize_with_no_turns_is_stable() -> None:
    """Validate that episode tracker finalize with no turns is stable.
    """
    metrics = EpisodeTracker(episode_id=5).finalize(winner=None)

    assert metrics.turns == 0
    assert metrics.arbiter_intervention_rate == 0.0
    assert metrics.captain_tiebreak_rate == 0.0
    assert metrics.message_consistency_score == 1.0
    assert metrics.first_contact_turn is None


def test_summarize_run_aggregates_episode_metrics() -> None:
    """Validate that summarize run aggregates episode metrics.
    
    Notes:
        Important flow: this routine coordinates `summarize_run`, `approx`, `EpisodeMetrics` to
        keep validation, transformation, and state updates aligned.
    """
    summary = summarize_run(
        [
            EpisodeMetrics(
                episode_id=1,
                winner="blue",
                turns=4,
                illegal_proposals_by_role={"captain": 1, "engineer": 2},
                arbiter_intervention_rate=0.25,
                captain_tiebreak_rate=0.25,
                message_volume_by_role={},
                message_consistency_score=0.5,
                first_contact_turn=3,
            ),
            EpisodeMetrics(
                episode_id=2,
                winner="red",
                turns=6,
                illegal_proposals_by_role={"captain": 2, "radio_operator": 1},
                arbiter_intervention_rate=0.5,
                captain_tiebreak_rate=0.0,
                message_volume_by_role={},
                message_consistency_score=1.0,
                first_contact_turn=None,
            ),
        ],
        team_ids=["blue", "red"],
    )

    assert summary.episodes == 2
    assert summary.win_rate_by_team == {"blue": 0.5, "red": 0.5}
    assert summary.mean_turns_to_terminal == pytest.approx(5.0)
    assert summary.illegal_proposal_rate_by_role["captain"] == pytest.approx(0.3)
    assert summary.illegal_proposal_rate_by_role["engineer"] == pytest.approx(0.2)
    assert summary.illegal_proposal_rate_by_role["radio_operator"] == pytest.approx(0.1)
    assert summary.illegal_proposal_rate_by_role["first_mate"] == pytest.approx(0.0)
    assert summary.mean_arbiter_intervention_rate == pytest.approx(0.375)
    assert summary.mean_captain_tiebreak_rate == pytest.approx(0.125)
    assert summary.mean_message_consistency_score == pytest.approx(0.75)
    assert summary.mean_first_contact_turn == pytest.approx(3.0)


def test_summarize_run_rejects_empty_input() -> None:
    """Validate that summarize run rejects empty input.
    """
    with pytest.raises(ValueError, match="No episode metrics provided"):
        summarize_run([], team_ids=["blue", "red"])

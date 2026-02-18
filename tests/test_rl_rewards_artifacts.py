"""Test coverage for rl rewards artifacts behavior.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sonar_llm.cli.config import RLRewardWeights
from sonar_llm.rl.artifacts import read_manifest, write_manifest
from sonar_llm.rl.rewards import assign_episode_rewards, episode_reward_for_team
from sonar_llm.rl.rollout import RolloutEpisode, RolloutRecord
from sonar_llm.rl.schemas import RLArtifactManifest


def _record(
    *,
    team_id: str,
    role: str,
    turn_index: int = 0,
    resolution_source: str = "direct",
    self_damage: int = 0,
    enemy_damage: int = 0,
) -> RolloutRecord:
    """Validate that record.
    
    Args:
        team_id: Identifier of the team this operation targets.
        role: Role identifier used to select prompts or routing behavior.
        self_damage: Self damage used by this routine.
        enemy_damage: Enemy damage used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    return RolloutRecord(
        episode_id=1,
        turn_index=turn_index,
        team_id=team_id,
        role=role,
        prompt="PROMPT",
        completion="{}",
        resolution_source=resolution_source,
        parse_error=None,
        outcome_events=[
            {
                "type": "torpedo",
                "self_damage": self_damage,
                "enemy_damage": enemy_damage,
            }
        ],
        metadata={},
    )


def test_episode_reward_for_team_applies_terminal_and_dense_terms() -> None:
    """Validate that episode reward for team applies terminal and dense terms.
    """
    weights = RLRewardWeights(
        terminal_win=1.0,
        terminal_loss=-1.0,
        illegal_proposal=-0.2,
        self_damage=-0.5,
        enemy_damage=0.25,
        arbiter_intervention=-0.1,
    )
    reward = episode_reward_for_team(
        winner="blue",
        perspective_team_id="blue",
        metrics={
            "illegal_proposals_by_role": {"captain": 1, "engineer": 2},
            "arbiter_intervention_rate": 0.5,
        },
        records=[
            _record(team_id="blue", role="captain", self_damage=1, enemy_damage=2),
            _record(team_id="red", role="captain", self_damage=0, enemy_damage=0),
        ],
        weights=weights,
    )

    # 1.0 win + (-0.2 * 3 illegal) + (-0.1 * 0.5 interventions)
    # + (-0.5 * 1 self-dmg) + (0.25 * 2 enemy-dmg) = 0.35
    assert reward == pytest.approx(0.35)


def test_episode_reward_for_team_adds_faster_win_bonus() -> None:
    """Validate that episode reward for team adds faster win bonus.
    """
    weights = RLRewardWeights(
        terminal_win=1.0,
        terminal_loss=-1.0,
        illegal_proposal=0.0,
        self_damage=0.0,
        enemy_damage=0.0,
        arbiter_intervention=0.0,
        faster_win_bonus=0.3,
    )
    reward = episode_reward_for_team(
        winner="blue",
        perspective_team_id="blue",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[_record(team_id="blue", role="captain")],
        weights=weights,
        turns=8,
        prior_best_win_turns=10,
    )
    # Base win 1.0 + speed bonus 0.3 * ((10-8)/10) = 1.06
    assert reward == pytest.approx(1.06)


def test_episode_reward_for_team_penalizes_tiebreak_and_fallback_per_turn() -> None:
    """Validate that intervention penalties are applied once per team turn.
    """
    weights = RLRewardWeights(
        terminal_win=0.0,
        terminal_loss=0.0,
        illegal_proposal=0.0,
        self_damage=0.0,
        enemy_damage=0.0,
        arbiter_intervention=0.0,
        captain_tiebreak_turn=-0.2,
        fallback_turn=-0.5,
        faster_win_bonus=0.0,
    )
    reward = episode_reward_for_team(
        winner=None,
        perspective_team_id="blue",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[
            _record(
                team_id="blue",
                role="captain",
                turn_index=3,
                resolution_source="captain_tiebreak",
            ),
            _record(
                team_id="blue",
                role="engineer",
                turn_index=3,
                resolution_source="captain_tiebreak",
            ),
            _record(
                team_id="blue",
                role="captain",
                turn_index=4,
                resolution_source="fallback",
            ),
            _record(
                team_id="blue",
                role="radio_operator",
                turn_index=4,
                resolution_source="fallback",
            ),
            _record(
                team_id="blue",
                role="captain",
                turn_index=5,
                resolution_source="direct",
            ),
            _record(
                team_id="red",
                role="captain",
                turn_index=3,
                resolution_source="fallback",
            ),
        ],
        weights=weights,
    )
    # One tiebreak turn and one fallback turn for blue.
    assert reward == pytest.approx(-0.7)


def test_assign_episode_rewards_distributes_by_team() -> None:
    """Validate that assign episode rewards distributes by team.
    """
    weights = RLRewardWeights()
    episode = RolloutEpisode(
        episode_id=1,
        winner="red",
        turns=6,
        terminal_reason="winner_declared",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[
            _record(team_id="blue", role="captain"),
            _record(team_id="blue", role="engineer"),
            _record(team_id="red", role="captain"),
        ],
        event_log_path="events.jsonl",
    )
    reward_by_record = assign_episode_rewards(episode=episode, weights=weights)

    assert reward_by_record[(0, "captain")] == reward_by_record[(1, "engineer")]
    assert reward_by_record[(2, "captain")] > reward_by_record[(0, "captain")]


def test_manifest_round_trip(tmp_path: Path) -> None:
    """Validate that manifest round trip.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    manifest = RLArtifactManifest(
        base_model="base",
        adapter_path="/tmp/adapter",
        merged_model_path="/tmp/merged",
        algorithm="grpo",
        created_at="2026-02-17T00:00:00+00:00",
        config_hash="abc123",
        git_commit="deadbeef",
        eval_metrics={"delta_win_rate": 0.11},
        notes=["ok"],
    )
    path = tmp_path / "manifest.json"
    write_manifest(path, manifest)
    loaded = read_manifest(path)

    assert loaded.base_model == "base"
    assert loaded.merged_model_path == "/tmp/merged"
    assert loaded.eval_metrics["delta_win_rate"] == 0.11

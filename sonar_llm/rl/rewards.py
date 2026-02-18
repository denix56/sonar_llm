"""Application logic for sonar_llm.rl.rewards.
"""

from __future__ import annotations

from typing import Any

from sonar_llm.cli.config import RLRewardWeights
from sonar_llm.rl.rollout import RolloutEpisode, RolloutRecord


def episode_reward_for_team(
    *,
    winner: str | None,
    perspective_team_id: str,
    metrics: dict[str, Any],
    records: list[RolloutRecord],
    weights: RLRewardWeights,
    turns: int | None = None,
    prior_best_win_turns: int | None = None,
) -> float:
    """Handle episode reward for team.
    
    Args:
        winner: Winning team identifier, or None for a draw.
        perspective_team_id: Identifier for the perspective team entity.
        metrics: Mapping that provides metrics data.
        records: Collection of records values.
        weights: Weights used by this routine.
        turns: Turns used by this routine.
        prior_best_win_turns: Prior best win turns used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `get`, `isinstance`, `float` to keep
        validation, transformation, and state updates aligned.
    """
    reward = 0.0
    if winner == perspective_team_id:
        reward += weights.terminal_win
    elif winner is not None:
        reward += weights.terminal_loss

    illegal_by_role = metrics.get("illegal_proposals_by_role", {})
    illegal_count = 0
    if isinstance(illegal_by_role, dict):
        illegal_count = sum(
            int(value)
            for value in illegal_by_role.values()
            if isinstance(value, (int, float))
        )
    reward += weights.illegal_proposal * float(illegal_count)

    intervention_rate = float(metrics.get("arbiter_intervention_rate", 0.0))
    reward += weights.arbiter_intervention * intervention_rate
    tiebreak_turns, fallback_turns = _intervention_turn_counts(
        records=records,
        perspective_team_id=perspective_team_id,
    )
    reward += weights.captain_tiebreak_turn * float(tiebreak_turns)
    reward += weights.fallback_turn * float(fallback_turns)

    self_damage = 0
    enemy_damage = 0
    for record in records:
        if record.team_id != perspective_team_id:
            continue
        for event in record.outcome_events:
            if not isinstance(event, dict):
                continue
            self_damage += int(event.get("self_damage", 0) or 0)
            enemy_damage += int(event.get("enemy_damage", 0) or 0)
            if event.get("type") == "engineer_damage":
                self_damage += int(event.get("damage", 1) or 1)

    reward += weights.self_damage * float(self_damage)
    reward += weights.enemy_damage * float(enemy_damage)
    if (
        winner == perspective_team_id
        and turns is not None
        and prior_best_win_turns is not None
        and prior_best_win_turns > 0
        and turns < prior_best_win_turns
    ):
        improvement = (prior_best_win_turns - turns) / prior_best_win_turns
        reward += weights.faster_win_bonus * float(improvement)
    return reward


def _intervention_turn_counts(
    *,
    records: list[RolloutRecord],
    perspective_team_id: str,
) -> tuple[int, int]:
    """Count per-turn intervention sources for one team.

    Multiple role records exist for the same team turn, so we collapse them to one
    source label per turn before applying penalties.
    """
    source_by_turn: dict[int, str] = {}
    priority = {"direct": 0, "captain_tiebreak": 1, "fallback": 2}

    for record in records:
        if record.team_id != perspective_team_id:
            continue
        source = str(record.resolution_source or "direct")
        turn_index = int(record.turn_index)
        current = source_by_turn.get(turn_index)
        if current is None:
            source_by_turn[turn_index] = source
            continue
        if priority.get(source, -1) > priority.get(current, -1):
            source_by_turn[turn_index] = source

    tiebreak_turns = 0
    fallback_turns = 0
    for source in source_by_turn.values():
        if source == "captain_tiebreak":
            tiebreak_turns += 1
        elif source == "fallback":
            fallback_turns += 1
    return tiebreak_turns, fallback_turns


def assign_episode_rewards(
    *,
    episode: RolloutEpisode,
    weights: RLRewardWeights,
    prior_best_win_turns_by_team: dict[str, int] | None = None,
) -> dict[tuple[int, str], float]:
    """Handle assign episode rewards.
    
    Args:
        episode: Episode record used for evaluation or training.
        weights: Weights used by this routine.
        prior_best_win_turns_by_team: Mapping that provides prior best win turns by team data.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    team_ids = sorted({record.team_id for record in episode.records})
    reward_by_team: dict[str, float] = {
        team_id: episode_reward_for_team(
            winner=episode.winner,
            perspective_team_id=team_id,
            metrics=episode.metrics,
            records=episode.records,
            weights=weights,
            turns=episode.turns,
            prior_best_win_turns=(
                prior_best_win_turns_by_team.get(team_id)
                if prior_best_win_turns_by_team is not None
                else None
            ),
        )
        for team_id in team_ids
    }
    reward_by_record: dict[tuple[int, str], float] = {}
    for index, record in enumerate(episode.records):
        reward_by_record[(index, record.role)] = reward_by_team.get(record.team_id, 0.0)
    return reward_by_record

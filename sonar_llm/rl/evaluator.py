"""Application logic for sonar_llm.rl.evaluator.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

from sonar_llm.cli.config import RunConfig
from sonar_llm.eval.tracker import EpisodeMetrics, summarize_run
from sonar_llm.game.engine import TEAM_IDS
from sonar_llm.rl.rollout import (
    RolloutEpisodePlan,
    collect_selfplay_rollouts,
)


def evaluate_baseline_vs_candidate(
    *,
    config: RunConfig,
    baseline_model: str,
    candidate_model: str,
    episodes: int,
    output_dir: Path,
    on_turn_snapshot: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Evaluate baseline vs candidate.
    
    Args:
        config: Runtime configuration object.
        baseline_model: Baseline model used by this routine.
        candidate_model: Candidate model used by this routine.
        episodes: Episodes used by this routine.
        output_dir: Filesystem path for output dir.
        on_turn_snapshot: Mapping that provides on turn snapshot data.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    head_to_head = _run_head_to_head_eval(
        config=config,
        baseline_model=baseline_model,
        candidate_model=candidate_model,
        episodes=episodes,
        output_dir=output_dir / "head_to_head",
        seed_offset=1000,
        on_turn_snapshot=on_turn_snapshot,
    )
    baseline_win = float(head_to_head["baseline_win_rate"])
    candidate_win = float(head_to_head["candidate_win_rate"])
    delta = candidate_win - baseline_win
    return {
        "episodes": episodes,
        "baseline_model": baseline_model,
        "candidate_model": candidate_model,
        "baseline": {
            "model": baseline_model,
            "wins": int(head_to_head["baseline_wins"]),
            "win_rate": baseline_win,
        },
        "candidate": {
            "model": candidate_model,
            "wins": int(head_to_head["candidate_wins"]),
            "win_rate": candidate_win,
        },
        "head_to_head": dict(head_to_head["summary"]),
        "draw_rate": float(head_to_head["draw_rate"]),
        "candidate_side_games": dict(head_to_head["candidate_side_games"]),
        "baseline_win_rate": baseline_win,
        "candidate_win_rate": candidate_win,
        "delta_win_rate": delta,
    }


def _run_head_to_head_eval(
    *,
    config: RunConfig,
    baseline_model: str,
    candidate_model: str,
    episodes: int,
    output_dir: Path,
    seed_offset: int,
    on_turn_snapshot: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run head-to-head evaluation.
    
    Args:
        config: Runtime configuration object.
        baseline_model: Baseline model used by this routine.
        candidate_model: Candidate model used by this routine.
        episodes: Episodes used by this routine.
        output_dir: Filesystem path for output dir.
        seed_offset: Seed offset used by this routine.
        on_turn_snapshot: Mapping that provides on turn snapshot data.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_config = copy.deepcopy(config)
    eval_config.experiment.seed = int(config.experiment.seed) + int(seed_offset)

    def _plan_for_episode(episode_offset: int) -> RolloutEpisodePlan:
        """Plan for episode.
        
        Args:
            episode_offset: Zero-based index of this episode in the batch.
        
        Returns:
            Computed value produced by the routine.
        """
        candidate_team_id = TEAM_IDS[episode_offset % len(TEAM_IDS)]
        team_models = {team_id: baseline_model for team_id in TEAM_IDS}
        team_models[candidate_team_id] = candidate_model
        return RolloutEpisodePlan(
            learner_team_id=candidate_team_id,
            team_models=team_models,
            opponent_source="eval_head_to_head",
        )

    snapshot_callback = _with_eval_meta(
        callback=on_turn_snapshot,
        eval_batch="head_to_head",
        eval_model=candidate_model,
        eval_baseline_model=baseline_model,
    )
    rollout_episodes = collect_selfplay_rollouts(
        config=eval_config,
        model=candidate_model,
        episodes=episodes,
        max_turns=config.rl.rollout.max_turns,
        output_dir=output_dir,
        episode_plan_factory=_plan_for_episode,
        on_turn_snapshot=snapshot_callback,
    )

    metrics = [
        _episode_metrics_from_dict(episode.metrics)
        for episode in rollout_episodes
    ]
    summary = summarize_run(metrics, list(TEAM_IDS))
    candidate_wins = 0
    baseline_wins = 0
    draws = 0
    candidate_side_games = {team_id: 0 for team_id in TEAM_IDS}
    for episode in rollout_episodes:
        candidate_team_id = episode.learner_team_id
        if candidate_team_id in candidate_side_games:
            candidate_side_games[candidate_team_id] += 1
        winner = episode.winner
        if winner is None:
            draws += 1
            continue
        if candidate_team_id is not None and winner == candidate_team_id:
            candidate_wins += 1
        else:
            baseline_wins += 1

    total = len(rollout_episodes)
    return {
        "summary": summary.to_dict(),
        "candidate_wins": candidate_wins,
        "baseline_wins": baseline_wins,
        "candidate_win_rate": candidate_wins / total,
        "baseline_win_rate": baseline_wins / total,
        "draw_rate": draws / total,
        "candidate_side_games": candidate_side_games,
    }


def _episode_metrics_from_dict(payload: dict[str, Any]) -> EpisodeMetrics:
    """Handle episode metrics from dict.
    
    Args:
        payload: Structured payload consumed by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    return EpisodeMetrics(
        episode_id=int(payload.get("episode_id", 0)),
        winner=payload.get("winner"),
        turns=int(payload.get("turns", 0)),
        illegal_proposals_by_role={
            str(role): int(count)
            for role, count in dict(payload.get("illegal_proposals_by_role", {})).items()
        },
        arbiter_intervention_rate=float(payload.get("arbiter_intervention_rate", 0.0)),
        captain_tiebreak_rate=float(payload.get("captain_tiebreak_rate", 0.0)),
        message_volume_by_role={
            str(role): int(count)
            for role, count in dict(payload.get("message_volume_by_role", {})).items()
        },
        message_consistency_score=float(payload.get("message_consistency_score", 1.0)),
        first_contact_turn=(
            int(payload["first_contact_turn"])
            if payload.get("first_contact_turn") is not None
            else None
        ),
    )


def _with_eval_meta(
    *,
    callback: Callable[[dict[str, Any]], None] | None,
    eval_batch: str,
    eval_model: str,
    eval_baseline_model: str | None = None,
) -> Callable[[dict[str, Any]], None] | None:
    """Handle with eval meta.
    
    Args:
        callback: Mapping that provides callback data.
        eval_batch: Eval batch used by this routine.
        eval_model: Eval model used by this routine.
        eval_baseline_model: Baseline model used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    if callback is None:
        return None

    def _wrapped(payload: dict[str, Any]) -> None:
        """Handle wrapped.
        
        Args:
            payload: Structured payload consumed by this routine.
        """
        tagged_payload = copy.deepcopy(payload)
        meta_blob = tagged_payload.get("rollout_meta")
        meta = dict(meta_blob) if isinstance(meta_blob, dict) else {}
        meta["eval_batch"] = eval_batch
        meta["eval_model"] = eval_model
        if eval_baseline_model:
            meta["eval_baseline_model"] = eval_baseline_model
        tagged_payload["rollout_meta"] = meta
        callback(tagged_payload)

    return _wrapped

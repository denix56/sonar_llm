"""Test coverage for rl evaluator behavior.
"""

from __future__ import annotations

from pathlib import Path

import sonar_llm.rl.evaluator as evaluator_module
from sonar_llm.cli.config import (
    ExperimentConfig,
    GameConfig,
    LoggingConfig,
    RLConfig,
    RunConfig,
    SamplingConfig,
    VLLMConfig,
)
from sonar_llm.rl.rollout import RolloutEpisode


def _config(tmp_path: Path) -> RunConfig:
    """Validate that config.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    
    Returns:
        Computed value produced by the routine.
    """
    artifacts_dir = tmp_path / "rl_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return RunConfig(
        vllm=VLLMConfig(base_url="http://127.0.0.1:8000", model="baseline_model"),
        sampling=SamplingConfig(),
        game=GameConfig(),
        experiment=ExperimentConfig(seed=9),
        logging=LoggingConfig(output_dir=str(tmp_path / "artifacts")),
        rl=RLConfig(
            artifacts_dir=str(artifacts_dir),
            trained_adapter_dir=str(artifacts_dir / "adapter"),
            merged_model_dir=str(artifacts_dir / "merged"),
        ),
    )


def _episode(
    *,
    episode_id: int,
    winner: str | None,
    opponent_source: str,
    learner_team_id: str,
    team_models: dict[str, str],
) -> RolloutEpisode:
    """Validate that episode.
    
    Args:
        episode_id: Numeric identifier for the episode.
        winner: Winning team identifier, or None for a draw.
        opponent_source: Opponent source used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    return RolloutEpisode(
        episode_id=episode_id,
        winner=winner,
        turns=5,
        terminal_reason="winner_declared",
        metrics={
            "episode_id": episode_id,
            "winner": winner,
            "turns": 5,
            "illegal_proposals_by_role": {},
            "arbiter_intervention_rate": 0.2,
            "captain_tiebreak_rate": 0.1,
            "message_volume_by_role": {},
            "message_consistency_score": 1.0,
            "first_contact_turn": None,
        },
        records=[],
        event_log_path=f"events_{episode_id}.jsonl",
        learner_team_id=learner_team_id,
        team_models=team_models,
        opponent_source=opponent_source,
    )


def test_evaluate_baseline_vs_candidate_streams_eval_snapshots(tmp_path: Path, monkeypatch) -> None:
    """Validate that evaluate baseline vs candidate streams eval snapshots.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        monkeypatch: Monkeypatch used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_config`, `setattr`,
        `evaluate_baseline_vs_candidate` to keep validation, transformation, and state updates
        aligned.
    """
    config = _config(tmp_path)
    captured: list[dict[str, object]] = []
    calls: list[dict[str, object]] = []

    def fake_collect_selfplay_rollouts(
        *,
        config,
        model,
        episodes,
        max_turns,
        output_dir,
        stop_event=None,
        on_episode_finished=None,
        episode_plan_factory=None,
        on_turn_snapshot=None,
    ):
        """Validate that fake collect selfplay rollouts.
        
        Args:
            config: Runtime configuration object.
            model: Model identifier to use for inference.
            episodes: Episodes used by this routine.
            max_turns: Max turns used by this routine.
            output_dir: Output dir used by this routine.
            stop_event: Stop event used by this routine.
            on_episode_finished: On episode finished used by this routine.
            episode_plan_factory: Episode plan factory used by this routine.
            on_turn_snapshot: On turn snapshot used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del config, max_turns, output_dir, stop_event, on_episode_finished, model
        payload: list[RolloutEpisode] = []
        for episode_offset in range(episodes):
            plan = (
                episode_plan_factory(episode_offset)
                if episode_plan_factory is not None
                else None
            )
            assert plan is not None
            source = plan.opponent_source
            calls.append(
                {
                    "source": source,
                    "learner_team_id": plan.learner_team_id,
                    "team_models": dict(plan.team_models),
                }
            )
            if on_turn_snapshot is not None:
                on_turn_snapshot(
                    {
                        "status": "running",
                        "rollout_meta": {
                            "episode_id": episode_offset + 1,
                            "opponent_source": source,
                        },
                    }
                )
            if episode_offset == 0:
                winner = plan.learner_team_id
            else:
                winner = next(
                    team_id
                    for team_id in plan.team_models
                    if team_id != plan.learner_team_id
                )
            payload.append(
                _episode(
                    episode_id=episode_offset + 1,
                    winner=winner,
                    opponent_source=source,
                    learner_team_id=plan.learner_team_id,
                    team_models=dict(plan.team_models),
                )
            )
        return payload

    monkeypatch.setattr(
        evaluator_module,
        "collect_selfplay_rollouts",
        fake_collect_selfplay_rollouts,
    )

    result = evaluator_module.evaluate_baseline_vs_candidate(
        config=config,
        baseline_model="baseline_model",
        candidate_model="candidate_model",
        episodes=2,
        output_dir=tmp_path / "eval",
        on_turn_snapshot=lambda payload: captured.append(payload),
    )

    assert [str(call["source"]) for call in calls] == [
        "eval_head_to_head",
        "eval_head_to_head",
    ]
    assert calls[0]["learner_team_id"] == "blue"
    assert calls[0]["team_models"] == {"blue": "candidate_model", "red": "baseline_model"}
    assert calls[1]["learner_team_id"] == "red"
    assert calls[1]["team_models"] == {"blue": "baseline_model", "red": "candidate_model"}
    assert len(captured) == 2
    assert captured[0]["rollout_meta"]["eval_batch"] == "head_to_head"
    assert captured[0]["rollout_meta"]["eval_model"] == "candidate_model"
    assert captured[0]["rollout_meta"]["eval_baseline_model"] == "baseline_model"
    assert result["baseline_win_rate"] == 0.5
    assert result["candidate_win_rate"] == 0.5
    assert result["delta_win_rate"] == 0.0
    assert result["candidate"]["wins"] == 1
    assert result["baseline"]["wins"] == 1
    assert result["candidate_side_games"] == {"blue": 1, "red": 1}

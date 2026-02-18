"""Application logic for sonar_llm.rl.trainer.
"""

from __future__ import annotations

import copy
import gc
import inspect
import json
import math
import os
import random
import shutil
from pathlib import Path
from threading import Event
from typing import Any, Callable
from urllib import error as url_error
from urllib import request as url_request

from sonar_llm.agents.parser import parse_role_proposal
from sonar_llm.cli.config import RunConfig
from sonar_llm.game.engine import TEAM_IDS
from sonar_llm.game.engine import ROLES
from sonar_llm.rl.artifacts import (
    build_manifest,
    ensure_rl_directories,
    manifest_path,
    read_manifest,
    training_log_path,
    training_report_path,
    write_manifest,
)
from sonar_llm.rl.dataset import SFTExample, read_sft_dataset, write_sft_dataset
from sonar_llm.rl.evaluator import evaluate_baseline_vs_candidate
from sonar_llm.rl.rewards import assign_episode_rewards
from sonar_llm.rl.rollout import (
    RolloutEpisode,
    RolloutEpisodePlan,
    collect_selfplay_rollouts,
)
from sonar_llm.rl.schemas import TrainingResult, TrainingState, TrainingStatus
from sonar_llm.types import Role


def train_shared_lora(
    *,
    config: RunConfig,
    stop_event: Event | None = None,
    progress_callback: Callable[[TrainingState], None] | None = None,
    rollout_snapshot_callback: Callable[[dict[str, Any]], None] | None = None,
) -> TrainingResult:
    """Run the end-to-end shared-LoRA RL training pipeline.

    Args:
        config: Runtime configuration object.
        stop_event: Optional cancellation event checked between major stages.
        progress_callback: Optional callback for incremental TrainingState updates.
        rollout_snapshot_callback: Optional callback for streaming rollout events.

    Returns:
        TrainingResult describing final status, best win-rate, and artifact paths.

    Raises:
        RuntimeError: If training is cancelled or a critical stage fails.

    Notes:
        Important flow: iterate bootstrap self-play collection, build/update SFT
        datasets, run SFT warm-start plus GRPO optimization, evaluate against the
        baseline, and write manifests/reports for reproducible artifacts.
    """
    dirs = ensure_rl_directories(config)
    artifacts_root = dirs["artifacts_root"]
    adapter_dir = dirs["adapter_dir"]
    merged_dir = dirs["merged_dir"]
    report_path = training_report_path(config)
    log_path = training_log_path(config)
    manifest_file = manifest_path(config)

    state = TrainingState(
        status=TrainingStatus.RUNNING,
        step=0,
        max_steps=max(3, config.rl.grpo.steps),
        stage="bootstrap",
        stage_step=0,
        stage_max_steps=max(1, config.rl.rollout.episodes_per_iteration),
        stage_message="Collecting bootstrap self-play episodes.",
        episodes_collected=0,
        loss=None,
        best_win_rate=None,
        artifact_path=None,
        error=None,
    )
    _emit_progress(state, progress_callback)

    preferred_learner_model = config.rl.base_model or config.vllm.model
    if _is_vllm_rollout_model(preferred_learner_model, config=config):
        learner_model = preferred_learner_model
    else:
        learner_model = config.vllm.model
    opponent_sampler = _OpponentSampler.build(
        config=config,
        learner_model=learner_model,
    )
    total_target_updates = max(1, int(config.rl.grpo.steps))
    update_chunk = max(1, int(config.rl.rollout.eval_every_steps))
    total_iterations = max(1, math.ceil(total_target_updates / update_chunk))
    eval_every_iterations = max(1, int(config.rl.rollout.eval_every_iterations))
    early_stop_patience_evals = max(1, int(config.rl.rollout.early_stop_patience_evals))
    updates_completed = 0
    iteration_index = 0
    all_bootstrap_episodes: list[RolloutEpisode] = []
    dataset_paths: list[str] = []
    total_examples = 0
    replay_buffer: list[SFTExample] = []
    per_iteration_eval: list[dict[str, Any]] = []
    best_iter_candidate_win = -1.0
    stale_eval_count = 0
    latest_eval_metrics: dict[str, Any] | None = None
    eval_completed_at_iteration: int | None = None
    warned_non_vllm_rollout = False
    runtime_lora_name = str(config.rl.rollout.runtime_lora_name).strip()
    eval_candidate_model = str(merged_dir)

    training_notes = [
        "Bootstrap self-play uses a learner-vs-opponent pool policy "
        "(50% latest-1, 30% older checkpoints, 20% no_rl baseline) with side alternation.",
        "Opponent pool and baseline are kept as disk model references and lazily requested per episode "
        "(no eager GPU preloading in trainer).",
        "Iterative training enabled: collect fresh self-play before each GRPO update chunk.",
    ]

    while updates_completed < total_target_updates:
        iteration_index += 1
        iteration_updates = min(update_chunk, total_target_updates - updates_completed)
        bootstrap_start_count = state.episodes_collected
        _set_stage_progress(
            state,
            progress_callback,
            stage="bootstrap",
            stage_step=0,
            stage_max_steps=max(1, config.rl.rollout.episodes_per_iteration),
            stage_message=(
                "Collecting bootstrap self-play episodes "
                f"(iteration {iteration_index}/{total_iterations})."
            ),
        )

        episodes = collect_selfplay_rollouts(
            config=config,
            model=learner_model,
            episodes=config.rl.rollout.episodes_per_iteration,
            max_turns=config.rl.rollout.max_turns,
            output_dir=artifacts_root / f"bootstrap_rollouts_iter_{iteration_index:02d}",
            stop_event=stop_event,
            on_episode_finished=lambda episode, start_count=bootstrap_start_count: _on_episode_finished(
                state,
                progress_callback,
                episode=episode,
                bootstrap_started_count=start_count,
            ),
            episode_plan_factory=opponent_sampler.plan_for_episode,
            on_turn_snapshot=rollout_snapshot_callback,
        )
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("Training cancelled.")

        all_bootstrap_episodes.extend(episodes)
        examples = _build_examples(
            config=config,
            episodes=episodes,
            append_log=iteration_index > 1,
        )
        replay_before = len(replay_buffer)
        training_examples = _mix_with_replay_buffer(
            latest_examples=examples,
            replay_buffer=replay_buffer,
            replay_mix_ratio=float(config.rl.rollout.replay_mix_ratio),
            replay_buffer_size=max(1, int(config.rl.rollout.replay_buffer_size)),
            rng_seed=config.experiment.seed + iteration_index * 7919,
        )
        replay_after = len(replay_buffer)
        total_examples += len(training_examples)
        dataset_path = artifacts_root / f"sft_dataset_iter_{iteration_index:02d}.jsonl"
        write_sft_dataset(dataset_path, training_examples)
        dataset_paths.append(str(dataset_path))

        training_notes.append(
            f"Iteration {iteration_index}/{total_iterations}: "
            f"{len(episodes)} episodes collected, "
            f"{len(examples)} latest examples, {len(training_examples)} train examples "
            f"(replay {replay_before}->{replay_after})."
        )

        iteration_config = copy.deepcopy(config)
        training_base_model = learner_model
        if (
            config.rl.rollout.runtime_lora_enabled
            and runtime_lora_name
            and learner_model == runtime_lora_name
        ):
            # Adapter aliases are valid for serving rollouts, but training must
            # load actual model weights from disk.
            training_base_model = str(merged_dir)
        iteration_config.rl.base_model = training_base_model
        iteration_config.rl.grpo.steps = max(1, iteration_updates)
        _set_stage_progress(
            state,
            progress_callback,
            stage="sft",
            stage_step=0,
            stage_max_steps=max(1, iteration_config.rl.sft.epochs),
            stage_message=(
                "Running SFT warm-start "
                f"(iteration {iteration_index}/{total_iterations})."
            ),
        )
        iteration_notes = _run_grpo_backend_if_available(
            config=iteration_config,
            adapter_dir=adapter_dir,
            merged_dir=merged_dir,
            dataset_path=dataset_path,
            stop_event=stop_event,
            state=state,
            progress_callback=progress_callback,
            total_updates=updates_completed + iteration_updates,
        )
        training_notes.extend(
            [
                f"[iter {iteration_index}] {note}"
                for note in iteration_notes
            ]
        )
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("Training cancelled.")

        runtime_lora_loaded = False
        if config.rl.rollout.runtime_lora_enabled:
            loaded, reason = _load_runtime_lora_adapter(
                config=config,
                lora_name=runtime_lora_name,
                lora_path=adapter_dir,
                load_inplace=bool(config.rl.rollout.runtime_lora_load_inplace),
                timeout_s=max(1, int(config.rl.rollout.runtime_lora_timeout_s)),
            )
            if loaded:
                learner_model = runtime_lora_name
                runtime_lora_loaded = True
                eval_candidate_model = runtime_lora_name
                training_notes.append(
                    f"[iter {iteration_index}] Runtime LoRA loaded: {runtime_lora_name} "
                    f"from {adapter_dir}."
                )
            else:
                raise RuntimeError(
                    "Runtime LoRA loading failed while runtime_lora_enabled=true "
                    f"(iteration {iteration_index}): {reason}"
                )

        updates_completed += iteration_updates
        state.step = min(state.max_steps, updates_completed)
        _emit_progress(state, progress_callback)
        if not runtime_lora_loaded:
            # Continue self-play from the latest merged artifact only if the vLLM
            # endpoint can address it by model id. Otherwise keep the current
            # rollout model to avoid 404 NotFound errors.
            merged_rollout_candidate = str(merged_dir)
            if _is_vllm_rollout_model(merged_rollout_candidate, config=config):
                learner_model = merged_rollout_candidate
            elif not warned_non_vllm_rollout:
                training_notes.append(
                    "Merged artifact is not addressable as a vLLM model id for self-play rollouts; "
                    "continuing rollouts with the current served model."
                )
                warned_non_vllm_rollout = True
        opponent_sampler = _OpponentSampler.build(
            config=config,
            learner_model=learner_model,
        )

        should_eval_iteration = iteration_index % eval_every_iterations == 0
        is_last_iteration = updates_completed >= total_target_updates
        if should_eval_iteration or is_last_iteration:
            _set_stage_progress(
                state,
                progress_callback,
                stage="eval",
                stage_step=0,
                stage_max_steps=1,
                stage_message=(
                    "Periodic evaluation "
                    f"(iteration {iteration_index}/{total_iterations})."
                ),
            )
            try:
                eval_metrics = _evaluate_with_optional_rollout_snapshot(
                    config=config,
                    baseline_model=config.vllm.model,
                    candidate_model=eval_candidate_model,
                    episodes=max(1, int(config.rl.rollout.eval_episodes)),
                    output_dir=artifacts_root / f"eval_iter_{iteration_index:02d}",
                    rollout_snapshot_callback=rollout_snapshot_callback,
                )
            except Exception as exc:
                eval_metrics = {
                    "episodes": 0,
                    "baseline_model": config.vllm.model,
                    "candidate_model": eval_candidate_model,
                    "baseline_win_rate": 0.0,
                    "candidate_win_rate": 0.0,
                    "delta_win_rate": 0.0,
                    "error": str(exc),
                }
                training_notes.append(
                    f"[iter {iteration_index}] Periodic evaluation error: {exc}"
                )
            _set_stage_progress(
                state,
                progress_callback,
                stage="eval",
                stage_step=1,
                stage_max_steps=1,
            )
            per_iteration_eval.append(
                {
                    "iteration": iteration_index,
                    "updates_completed": updates_completed,
                    **eval_metrics,
                }
            )
            latest_eval_metrics = eval_metrics
            eval_completed_at_iteration = iteration_index
            candidate_win = float(eval_metrics.get("candidate_win_rate", 0.0))
            if candidate_win > best_iter_candidate_win + 1e-9:
                best_iter_candidate_win = candidate_win
                stale_eval_count = 0
            else:
                stale_eval_count += 1
                if (
                    not is_last_iteration
                    and stale_eval_count >= early_stop_patience_evals
                ):
                    training_notes.append(
                        "Early stopping triggered: no improvement in periodic eval for "
                        f"{stale_eval_count} evaluation checkpoints."
                    )
                    break

    eval_notes: list[str] = []
    if (
        latest_eval_metrics is not None
        and eval_completed_at_iteration is not None
        and eval_completed_at_iteration == iteration_index
    ):
        eval_metrics = latest_eval_metrics
    else:
        _set_stage_progress(
            state,
            progress_callback,
            stage="eval",
            stage_step=0,
            stage_max_steps=1,
            stage_message="Evaluating trained model against baseline.",
        )
        try:
            eval_metrics = _evaluate_with_optional_rollout_snapshot(
                config=config,
                baseline_model=config.vllm.model,
                candidate_model=eval_candidate_model,
                episodes=max(1, int(config.rl.rollout.eval_episodes)),
                output_dir=artifacts_root / "eval",
                rollout_snapshot_callback=rollout_snapshot_callback,
            )
        except Exception as exc:
            eval_metrics = {
                "episodes": 0,
                "baseline_model": config.vllm.model,
                "candidate_model": eval_candidate_model,
                "baseline_win_rate": 0.0,
                "candidate_win_rate": 0.0,
                "delta_win_rate": 0.0,
                "error": str(exc),
            }
            eval_notes.append(
                "Evaluation skipped due runtime error. Configure serving for merged model "
                "or adjust eval settings before enforcing gate."
            )
        _set_stage_progress(
            state,
            progress_callback,
            stage="eval",
            stage_step=1,
            stage_max_steps=1,
        )
    delta = float(eval_metrics.get("delta_win_rate", 0.0))
    state.best_win_rate = float(eval_metrics.get("candidate_win_rate", 0.0))
    passes_gate = delta >= config.rl.success_win_rate_delta
    if not passes_gate:
        training_notes.append(
            f"Evaluation gate not met (delta={delta:.4f}, target={config.rl.success_win_rate_delta:.4f})."
        )
    training_notes.extend(eval_notes)

    manifest = build_manifest(
        config=config,
        adapter_path=adapter_dir,
        merged_model_path=merged_dir,
        eval_metrics={
            **eval_metrics,
            "passes_gate": passes_gate,
            "target_delta": config.rl.success_win_rate_delta,
        },
        notes=training_notes,
    )
    _set_stage_progress(
        state,
        progress_callback,
        stage="finalize",
        stage_step=1,
        stage_max_steps=1,
        stage_message="Writing artifacts and manifest.",
    )
    write_manifest(manifest_file, manifest)
    state.step = state.max_steps
    state.artifact_path = str(manifest_file)
    _emit_progress(state, progress_callback)

    report = {
        "status": "finished",
        "dataset_path": dataset_paths[-1] if dataset_paths else "",
        "dataset_paths": dataset_paths,
        "dataset_examples": total_examples,
        "iterations": iteration_index,
        "periodic_eval": per_iteration_eval,
        "bootstrap_episodes": [episode.to_dict() for episode in all_bootstrap_episodes],
        "opponent_policy": opponent_sampler.to_dict(),
        "training_notes": training_notes,
        "eval": eval_metrics,
        "gate": {
            "target_delta": config.rl.success_win_rate_delta,
            "passes": passes_gate,
        },
        "manifest_path": str(manifest_file),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return TrainingResult(
        manifest=manifest,
        manifest_path=str(manifest_file),
        report_path=str(report_path),
        training_log_path=str(log_path),
        best_win_rate=state.best_win_rate,
    )


def _build_examples(
    *,
    config: RunConfig,
    episodes: list[RolloutEpisode],
    append_log: bool = False,
) -> list[SFTExample]:
    """Build examples.
    
    Args:
        config: Runtime configuration object.
        episodes: Collection of episodes values.
        append_log: Append log used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `open`, `assign_episode_rewards`, `enumerate`
        to keep validation, transformation, and state updates aligned.
    """
    examples: list[SFTExample] = []
    best_win_turns_by_team: dict[str, int] = {}
    with training_log_path(config).open("a" if append_log else "w", encoding="utf-8") as log_handle:
        for episode in episodes:
            reward_by_record = assign_episode_rewards(
                episode=episode,
                weights=config.rl.reward_weights,
                prior_best_win_turns_by_team=best_win_turns_by_team,
            )
            for record_index, record in enumerate(episode.records):
                if (
                    episode.learner_team_id is not None
                    and record.team_id != episode.learner_team_id
                ):
                    continue
                reward = reward_by_record.get((record_index, record.role), 0.0)
                examples.append(
                    SFTExample(
                        episode_id=record.episode_id,
                        turn_index=record.turn_index,
                        team_id=record.team_id,
                        role=record.role,
                        prompt=record.prompt,
                        completion=record.completion,
                        reward=reward,
                        metadata={
                            "resolution_source": record.resolution_source,
                            "parse_error": record.parse_error,
                            "winner": episode.winner,
                            "terminal_reason": episode.terminal_reason,
                            "learner_team_id": episode.learner_team_id,
                            "opponent_source": episode.opponent_source,
                        },
                    )
                )
                log_handle.write(
                    json.dumps(
                        {
                            "episode_id": record.episode_id,
                            "turn_index": record.turn_index,
                            "team_id": record.team_id,
                            "role": record.role,
                            "reward": reward,
                            "resolution_source": record.resolution_source,
                            "learner_team_id": episode.learner_team_id,
                            "opponent_source": episode.opponent_source,
                        }
                    )
                    + "\n"
                )
            learner_team_id = episode.learner_team_id
            if (
                learner_team_id is not None
                and episode.winner == learner_team_id
                and episode.turns > 0
            ):
                previous = best_win_turns_by_team.get(learner_team_id)
                if previous is None or episode.turns < previous:
                    best_win_turns_by_team[learner_team_id] = episode.turns
    return examples


def _mix_with_replay_buffer(
    *,
    latest_examples: list[SFTExample],
    replay_buffer: list[SFTExample],
    replay_mix_ratio: float,
    replay_buffer_size: int,
    rng_seed: int,
) -> list[SFTExample]:
    """Handle mix with replay buffer.
    
    Args:
        latest_examples: Collection of latest examples values.
        replay_buffer: Collection of replay buffer values.
        replay_mix_ratio: Replay mix ratio used by this routine.
        replay_buffer_size: Replay buffer size used by this routine.
        rng_seed: Rng seed used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `max`, `list`, `min` to keep validation,
        transformation, and state updates aligned.
    """
    if not latest_examples:
        return []
    ratio = max(0.0, min(1.0, float(replay_mix_ratio)))
    target_buffer_size = max(1, int(replay_buffer_size))

    replay_candidates = list(replay_buffer)
    replay_take = min(len(replay_candidates), int(round(len(latest_examples) * ratio)))
    sampled_replay: list[SFTExample] = []
    if replay_take > 0:
        rng = random.Random(rng_seed)
        # Use reward-weighted sampling so stronger historic trajectories are reused more.
        min_reward = min(example.reward for example in replay_candidates)
        weights = [
            max(1e-6, float(example.reward - min_reward + 0.01))
            for example in replay_candidates
        ]
        available = list(range(len(replay_candidates)))
        for _ in range(replay_take):
            if not available:
                break
            local_weights = [weights[index] for index in available]
            picked_local = rng.choices(range(len(available)), weights=local_weights, k=1)[0]
            picked_index = available.pop(picked_local)
            sampled_replay.append(replay_candidates[picked_index])

    replay_buffer.extend(latest_examples)
    if len(replay_buffer) > target_buffer_size:
        replay_buffer.sort(key=lambda item: item.reward, reverse=True)
        del replay_buffer[target_buffer_size:]
    return [*latest_examples, *sampled_replay]


class _OpponentSampler:
    """Represent opponent sampler.
    
    This class concentrates behavior that is reused by multiple callers and keeps related state
    transitions in one place.
    """
    def __init__(
        self,
        *,
        learner_model: str,
        baseline_model: str,
        latest_previous_model: str | None,
        older_models: list[str],
        latest_weight: float,
        older_weight: float,
        baseline_weight: float,
        seed: int,
    ) -> None:
        """Initialize a _OpponentSampler instance.
        
        Args:
            learner_model: Learner model used by this routine.
            baseline_model: Baseline model used by this routine.
            latest_previous_model: Latest previous model used by this routine.
            older_models: Collection of older models values.
            latest_weight: Latest weight used by this routine.
            older_weight: Older weight used by this routine.
            baseline_weight: Baseline weight used by this routine.
            seed: Seed value used for deterministic randomization.
        """
        self.learner_model = learner_model
        self.baseline_model = baseline_model
        self.latest_previous_model = latest_previous_model
        self.older_models = older_models
        self.latest_weight = max(0.0, latest_weight)
        self.older_weight = max(0.0, older_weight)
        self.baseline_weight = max(0.0, baseline_weight)
        self._rng = random.Random(seed)

    @classmethod
    def build(cls, *, config: RunConfig, learner_model: str) -> "_OpponentSampler":
        """Build the requested result.
        
        Args:
            config: Runtime configuration object.
            learner_model: Learner model used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        baseline_model = config.vllm.model
        latest_previous_model = _latest_previous_model(
            config=config,
            learner_model=learner_model,
        )
        older_models = _older_opponent_models(
            config=config,
            learner_model=learner_model,
            latest_previous_model=latest_previous_model,
        )
        return cls(
            learner_model=learner_model,
            baseline_model=baseline_model,
            latest_previous_model=latest_previous_model,
            older_models=older_models,
            latest_weight=config.rl.opponent_pool.latest_weight,
            older_weight=config.rl.opponent_pool.older_weight,
            baseline_weight=config.rl.opponent_pool.baseline_weight,
            seed=config.experiment.seed + 1337,
        )

    def plan_for_episode(self, episode_offset: int) -> RolloutEpisodePlan:
        """Plan for episode.
        
        Args:
            episode_offset: Episode offset used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        learner_team_id = TEAM_IDS[episode_offset % len(TEAM_IDS)]
        opponent_team_id = TEAM_IDS[(episode_offset + 1) % len(TEAM_IDS)]
        opponent_model, source = self._sample_opponent_model()
        return RolloutEpisodePlan(
            learner_team_id=learner_team_id,
            team_models={
                learner_team_id: self.learner_model,
                opponent_team_id: opponent_model,
            },
            opponent_source=source,
        )

    def to_dict(self) -> dict[str, Any]:
        """Handle to dict.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return {
            "policy": "learner_vs_pool",
            "weights": {
                "latest_previous": self.latest_weight,
                "older": self.older_weight,
                "baseline": self.baseline_weight,
            },
            "learner_model": self.learner_model,
            "baseline_model": self.baseline_model,
            "latest_previous_model": self.latest_previous_model,
            "older_models_count": len(self.older_models),
            "alternating_learner_side": True,
            "gpu_preload_opponent_pool": False,
        }

    def _sample_opponent_model(self) -> tuple[str, str]:
        """Handle sample opponent model.
        
        Returns:
            Tuple with structured values produced by this routine.
        
        Notes:
            Important flow: this routine coordinates `sum`, `append`,
            `_sample_older_model_recency_weighted` to keep validation, transformation, and state
            updates aligned.
        """
        buckets: list[tuple[str, float, str]] = []
        if self.latest_previous_model and self.latest_weight > 0.0:
            buckets.append(
                ("latest_previous", self.latest_weight, self.latest_previous_model)
            )
        if self.older_models and self.older_weight > 0.0:
            chosen_older = self._sample_older_model_recency_weighted()
            buckets.append(("older", self.older_weight, chosen_older))
        if self.baseline_weight > 0.0:
            buckets.append(("baseline", self.baseline_weight, self.baseline_model))
        if not buckets:
            return self.learner_model, "mirror_fallback"

        total = sum(weight for _, weight, _ in buckets)
        if total <= 0:
            return self.learner_model, "mirror_fallback"

        threshold = self._rng.random() * total
        cumulative = 0.0
        for source, weight, model in buckets:
            cumulative += weight
            if threshold <= cumulative:
                return model, source
        source, _, model = buckets[-1]
        return model, source

    def _sample_older_model_recency_weighted(self) -> str:
        """Handle sample older model recency weighted.
        
        Returns:
            Computed value produced by the routine.
        """
        if len(self.older_models) == 1:
            return self.older_models[0]
        # Favor newer checkpoints while still sampling the full pool.
        weights = [index + 1 for index in range(len(self.older_models))]
        return self._rng.choices(self.older_models, weights=weights, k=1)[0]


def _latest_previous_model(
    *,
    config: RunConfig,
    learner_model: str,
) -> str | None:
    """Handle latest previous model.
    
    Args:
        config: Runtime configuration object.
        learner_model: Learner model used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `manifest_path`, `strip`, `exists` to keep
        validation, transformation, and state updates aligned.
    """
    mf_path = manifest_path(config)
    if not mf_path.exists():
        return None
    try:
        manifest = read_manifest(mf_path)
    except Exception:
        return None
    merged = str(manifest.merged_model_path).strip()
    if not merged:
        return None
    if merged == learner_model:
        return None
    if not _is_vllm_rollout_model(merged, config=config):
        return None
    return merged


def _older_opponent_models(
    *,
    config: RunConfig,
    learner_model: str,
    latest_previous_model: str | None,
) -> list[str]:
    """Handle older opponent models.
    
    Args:
        config: Runtime configuration object.
        learner_model: Learner model used by this routine.
        latest_previous_model: Latest previous model used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `sorted`, `max`, `Path` to keep validation,
        transformation, and state updates aligned.
    """
    pool_dir = Path(config.rl.artifacts_dir) / "opponent_pool"
    if not pool_dir.exists():
        return []
    excluded = {
        learner_model,
        config.vllm.model,
    }
    if latest_previous_model:
        excluded.add(latest_previous_model)
    candidates: list[str] = []
    for path in sorted(pool_dir.iterdir()):
        if not (path.is_dir() or path.is_symlink()):
            continue
        value = str(path)
        if value in excluded:
            continue
        if not _is_vllm_rollout_model(value, config=config):
            continue
        candidates.append(value)
    max_count = max(1, int(config.rl.opponent_pool.max_checkpoints))
    if len(candidates) > max_count:
        return candidates[-max_count:]
    return candidates


def _is_vllm_rollout_model(model: str, *, config: RunConfig) -> bool:
    """Return whether vllm rollout model.
    
    Args:
        model: Model identifier to use for inference.
        config: Runtime configuration object.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `strip`, `exists`, `startswith` to keep
        validation, transformation, and state updates aligned.
    """
    value = str(model).strip()
    if not value:
        return False
    if value == config.vllm.model:
        return True
    # Likely path-based local artifacts are not vLLM-served model ids.
    if value.startswith("/") or value.startswith("./") or value.startswith("../"):
        return False
    if value.startswith("artifacts/") or value.startswith("artifacts\\"):
        return False
    if Path(value).exists():
        return False
    return True


def _load_runtime_lora_adapter(
    *,
    config: RunConfig,
    lora_name: str,
    lora_path: Path,
    load_inplace: bool,
    timeout_s: int,
) -> tuple[bool, str]:
    """Load runtime lora adapter.
    
    Args:
        config: Runtime configuration object.
        lora_name: Lora name used by this routine.
        lora_path: Filesystem path for lora path.
        load_inplace: Load inplace used by this routine.
        timeout_s: Timeout in seconds before aborting the wait.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `strip`, `Path`, `rstrip` to keep validation,
        transformation, and state updates aligned.
    """
    name = str(lora_name).strip()
    if not name:
        return False, "runtime_lora_name is empty."
    path = Path(lora_path)
    if not path.exists():
        return False, f"adapter path not found: {path}"

    base_url = str(config.vllm.base_url).rstrip("/")
    if base_url.endswith("/v1"):
        url = f"{base_url}/load_lora_adapter"
    else:
        url = f"{base_url}/v1/load_lora_adapter"

    payload = {
        "lora_name": name,
        "lora_path": str(path.resolve()),
        "load_inplace": bool(load_inplace),
    }
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    api_key = _resolve_api_key(config.vllm.api_key_env)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = url_request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with url_request.urlopen(request, timeout=max(1, int(timeout_s))) as response:
            response.read()
        return True, "ok"
    except url_error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return False, f"HTTP {exc.code}: {body}"
    except Exception as exc:  # pragma: no cover - network/runtime failure path
        return False, str(exc)


def _resolve_api_key(api_key_env: str | None) -> str | None:
    """Resolve api key.
    
    Args:
        api_key_env: Name of the environment variable that stores the API key.
    
    Returns:
        Computed value produced by the routine.
    """
    if not api_key_env:
        return None
    return os.getenv(api_key_env, api_key_env)


def _evaluate_with_optional_rollout_snapshot(
    *,
    config: RunConfig,
    baseline_model: str,
    candidate_model: str,
    episodes: int,
    output_dir: Path,
    rollout_snapshot_callback: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    """Evaluate with optional rollout snapshot.
    
    Args:
        config: Runtime configuration object.
        baseline_model: Baseline model used by this routine.
        candidate_model: Candidate model used by this routine.
        episodes: Episodes used by this routine.
        output_dir: Filesystem path for output dir.
        rollout_snapshot_callback: Mapping that provides rollout snapshot callback data.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `evaluate_baseline_vs_candidate`, `signature`
        to keep validation, transformation, and state updates aligned.
    """
    kwargs: dict[str, Any] = {
        "config": config,
        "baseline_model": baseline_model,
        "candidate_model": candidate_model,
        "episodes": episodes,
        "output_dir": output_dir,
    }
    if rollout_snapshot_callback is not None:
        try:
            params = inspect.signature(evaluate_baseline_vs_candidate).parameters
            if "on_turn_snapshot" in params:
                kwargs["on_turn_snapshot"] = rollout_snapshot_callback
        except Exception:
            pass
    return evaluate_baseline_vs_candidate(**kwargs)


def _run_grpo_backend_if_available(
    *,
    config: RunConfig,
    adapter_dir: Path,
    merged_dir: Path,
    dataset_path: Path,
    stop_event: Event | None,
    state: TrainingState,
    progress_callback: Callable[[TrainingState], None] | None,
    total_updates: int,
) -> list[str]:
    """Run grpo backend if available.
    
    Args:
        config: Runtime configuration object.
        adapter_dir: Filesystem path for adapter dir.
        merged_dir: Filesystem path for merged dir.
        dataset_path: Filesystem path for dataset path.
        stop_event: Stop event used by this routine.
        state: Mutable state object passed through the workflow.
        progress_callback: Progress callback used by this routine.
        total_updates: Total updates used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
        Exception: If the operation cannot be completed successfully.
    
    Notes:
        Important flow: this routine coordinates `mkdir`, `_preferred_torch_dtype`, `append` to
        keep validation, transformation, and state updates aligned.
    """
    notes: list[str] = []
    adapter_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    try:
        import datasets
        import peft
        import torch
        import transformers
        import trl
    except Exception as exc:
        notes.append(
            "GRPO backend dependencies unavailable. Install RL extras "
            "('torch', 'transformers', 'peft', 'trl', 'datasets') to enable full training."
        )
        notes.append(f"Dependency import error: {exc}")
        _write_stub_artifacts(
            config=config,
            adapter_dir=adapter_dir,
            merged_dir=merged_dir,
            dataset_path=dataset_path,
            mode="dependency_fallback",
        )
        _set_stage_progress(
            state,
            progress_callback,
            stage="finalize",
            stage_step=1,
            stage_max_steps=1,
            stage_message="Dependency fallback artifacts created.",
        )
        notes.extend(
            _snapshot_current_model_to_pool(
                config=config,
                merged_model_path=merged_dir,
                total_updates=total_updates,
            )
        )
        return notes

    if stop_event is not None and stop_event.is_set():
        return notes

    torch_dtype = _preferred_torch_dtype(
        torch_module=torch,
        preferred=config.rl.mixed_precision,
    )
    notes.append(
        "RL mixed precision policy: "
        f"{config.rl.mixed_precision} (resolved dtype={str(torch_dtype).replace('torch.', '')})"
    )

    examples = read_sft_dataset(dataset_path)
    if not examples:
        notes.append("SFT dataset is empty. Produced placeholder artifacts instead of training.")
        _write_stub_artifacts(
            config=config,
            adapter_dir=adapter_dir,
            merged_dir=merged_dir,
            dataset_path=dataset_path,
            mode="empty_dataset",
        )
        _set_stage_progress(
            state,
            progress_callback,
            stage="finalize",
            stage_step=1,
            stage_max_steps=1,
            stage_message="Empty dataset fallback artifacts created.",
        )
        notes.extend(
            _snapshot_current_model_to_pool(
                config=config,
                merged_model_path=merged_dir,
                total_updates=total_updates,
            )
        )
        return notes

    base_model = config.rl.base_model or config.vllm.model
    working_root = Path(config.rl.artifacts_dir) / "working"
    sft_output_dir = working_root / "sft"
    grpo_output_dir = working_root / "grpo"
    sft_adapter_dir = working_root / "sft_adapter"
    sft_merged_dir = working_root / "sft_merged"
    for path in (sft_output_dir, grpo_output_dir, sft_adapter_dir, sft_merged_dir):
        _reset_dir(path)

    tokenizer = transformers.AutoTokenizer.from_pretrained(base_model)
    _ensure_padding_token(tokenizer)
    sft_rows = [
        {"text": _compose_sft_text(prompt=example.prompt, completion=example.completion)}
        for example in examples
    ]
    sft_dataset = datasets.Dataset.from_list(sft_rows)

    grpo_rows: list[dict[str, Any]] = []
    for example in examples:
        role_name = _safe_role_name(example.role)
        grpo_rows.append(
            {
                "prompt": example.prompt,
                "role": role_name,
                "target_completion": example.completion,
                "target_signature": _action_signature(
                    raw_text=example.completion,
                    role_name=role_name,
                ),
                "target_reward": float(example.reward),
            }
        )
    grpo_dataset = datasets.Dataset.from_list(grpo_rows)

    lora_config = peft.LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    stop_callback = _build_stop_callback(
        transformers_module=transformers,
        stop_event=stop_event,
    )

    notes.append(
        f"Loaded {len(examples)} learner examples for SFT warm-start and GRPO."
    )
    _set_stage_progress(
        state,
        progress_callback,
        stage="sft",
        stage_step=0,
        stage_max_steps=max(1, config.rl.sft.epochs),
        stage_message="Running SFT warm-start.",
    )
    try:
        notes.extend(
            _run_sft_warm_start(
                trl_module=trl,
                transformers_module=transformers,
                torch_module=torch,
                peft_module=peft,
                base_model=base_model,
                tokenizer=tokenizer,
                lora_config=lora_config,
                sft_dataset=sft_dataset,
                output_dir=sft_output_dir,
                adapter_dir=sft_adapter_dir,
                config=config,
                stop_callback=stop_callback,
                torch_dtype=torch_dtype,
                training_state=state,
                progress_callback=progress_callback,
            )
        )
    except RuntimeError as exc:
        if not _is_oom_error(exc):
            raise
        _cleanup_torch_memory(torch)
        notes.append(
            "SFT stage hit CUDA OOM after retries. Falling back to placeholder artifacts "
            "instead of failing training."
        )
        _write_stub_artifacts(
            config=config,
            adapter_dir=adapter_dir,
            merged_dir=merged_dir,
            dataset_path=dataset_path,
            mode="oom_fallback_sft",
        )
        _set_stage_progress(
            state,
            progress_callback,
            stage="finalize",
            stage_step=1,
            stage_max_steps=1,
            stage_message="SFT OOM fallback artifacts created.",
        )
        notes.extend(
            _snapshot_current_model_to_pool(
                config=config,
                merged_model_path=merged_dir,
                total_updates=total_updates,
            )
        )
        return notes
    if stop_event is not None and stop_event.is_set():
        raise RuntimeError("Training cancelled.")

    _merge_lora_adapter(
        transformers_module=transformers,
        peft_module=peft,
        base_model=base_model,
        adapter_path=sft_adapter_dir,
        merged_output=sft_merged_dir,
        tokenizer=tokenizer,
        torch_module=torch,
        torch_dtype=torch_dtype,
    )
    _cleanup_torch_memory(torch)
    notes.append(f"SFT warm-start merged into: {sft_merged_dir}")
    _set_stage_progress(
        state,
        progress_callback,
        stage="sft",
        stage_step=max(1, config.rl.sft.epochs),
        stage_max_steps=max(1, config.rl.sft.epochs),
    )

    if not hasattr(trl, "GRPOTrainer") or not hasattr(trl, "GRPOConfig"):
        notes.append(
            "Installed TRL build does not expose GRPOTrainer/GRPOConfig. "
            "Produced SFT-only trained artifacts."
        )
        _reset_dir(adapter_dir)
        _reset_dir(merged_dir)
        shutil.copytree(sft_adapter_dir, adapter_dir, dirs_exist_ok=True)
        shutil.copytree(sft_merged_dir, merged_dir, dirs_exist_ok=True)
        _set_stage_progress(
            state,
            progress_callback,
            stage="finalize",
            stage_step=1,
            stage_max_steps=1,
            stage_message="TRL GRPO unavailable; finalized SFT-only artifact.",
        )
        notes.extend(
            _snapshot_current_model_to_pool(
                config=config,
                merged_model_path=merged_dir,
                total_updates=total_updates,
            )
        )
        return notes

    reward_function = _ReferenceRewardFunction()
    _set_stage_progress(
        state,
        progress_callback,
        stage="grpo",
        stage_step=0,
        stage_max_steps=max(1, config.rl.grpo.steps),
        stage_message="Optimizing policy with GRPO.",
    )
    try:
        notes.extend(
            _run_grpo_stage(
                trl_module=trl,
                transformers_module=transformers,
                base_model=str(sft_merged_dir),
                tokenizer=tokenizer,
                lora_config=lora_config,
                grpo_dataset=grpo_dataset,
                output_dir=grpo_output_dir,
                adapter_dir=adapter_dir,
                config=config,
                reward_function=reward_function,
                stop_callback=stop_callback,
                torch_module=torch,
                torch_dtype=torch_dtype,
                training_state=state,
                progress_callback=progress_callback,
            )
        )
    except RuntimeError as exc:
        if not _is_oom_error(exc):
            raise
        _cleanup_torch_memory(torch)
        notes.append(
            "GRPO stage hit CUDA OOM after retries. Falling back to SFT-only artifact "
            "instead of failing training."
        )
        _reset_dir(adapter_dir)
        _reset_dir(merged_dir)
        shutil.copytree(sft_adapter_dir, adapter_dir, dirs_exist_ok=True)
        shutil.copytree(sft_merged_dir, merged_dir, dirs_exist_ok=True)
        _set_stage_progress(
            state,
            progress_callback,
            stage="finalize",
            stage_step=1,
            stage_max_steps=1,
            stage_message="GRPO OOM fallback to SFT-only artifact.",
        )
        notes.extend(
            _snapshot_current_model_to_pool(
                config=config,
                merged_model_path=merged_dir,
                total_updates=total_updates,
            )
        )
        return notes
    if stop_event is not None and stop_event.is_set():
        raise RuntimeError("Training cancelled.")

    _merge_lora_adapter(
        transformers_module=transformers,
        peft_module=peft,
        base_model=str(sft_merged_dir),
        adapter_path=adapter_dir,
        merged_output=merged_dir,
        tokenizer=tokenizer,
        torch_module=torch,
        torch_dtype=torch_dtype,
    )
    _cleanup_torch_memory(torch)
    notes.append(f"GRPO adapter merged into serving artifact: {merged_dir}")
    _set_stage_progress(
        state,
        progress_callback,
        stage="grpo",
        stage_step=max(1, config.rl.grpo.steps),
        stage_max_steps=max(1, config.rl.grpo.steps),
    )
    notes.extend(
        _snapshot_current_model_to_pool(
            config=config,
            merged_model_path=merged_dir,
            total_updates=total_updates,
        )
    )
    return notes


def _run_sft_warm_start(
    *,
    trl_module: Any,
    transformers_module: Any,
    torch_module: Any,
    peft_module: Any,
    base_model: str,
    tokenizer: Any,
    lora_config: Any,
    sft_dataset: Any,
    output_dir: Path,
    adapter_dir: Path,
    config: RunConfig,
    stop_callback: Any | None,
    torch_dtype: Any,
    training_state: TrainingState,
    progress_callback: Callable[[TrainingState], None] | None,
) -> list[str]:
    """Run SFT warm-start with progressive low-memory fallback presets.

    Args:
        trl_module: Imported `trl` module namespace.
        transformers_module: Imported `transformers` module namespace.
        torch_module: Imported `torch` module namespace.
        peft_module: Imported `peft` module namespace.
        base_model: Base model identifier/path used to initialize training.
        tokenizer: Tokenizer instance used for dataset preparation.
        lora_config: LoRA adapter configuration passed to trainer construction.
        sft_dataset: Prepared supervised-fine-tuning dataset.
        output_dir: Temporary trainer output directory.
        adapter_dir: Destination directory for trained LoRA adapter weights.
        config: Runtime configuration object.
        stop_callback: Optional trainer callback used to support cancellation.
        torch_dtype: Effective dtype selected for this stage.
        training_state: Mutable training state object for progress reporting.
        progress_callback: Optional callback for live progress updates.

    Returns:
        Human-readable stage notes describing presets and fallback behavior.

    Raises:
        Exception: Propagates trainer/runtime failures after retries are exhausted.

    Notes:
        Important flow: attempt configured preset first, retry with lower-memory
        presets on OOM, and persist adapter/tokenizer outputs on the first
        successful training path.
    """
    notes: list[str] = []
    _reset_dir(output_dir)
    _reset_dir(adapter_dir)
    presets = [
        (max(1, config.rl.sft.batch_size), 2048, "configured"),
        (1, 1024, "low_memory_retry"),
        (1, 512, "ultra_low_memory_retry"),
    ]
    attempted_low_memory = False
    for index, (batch_size, seq_len, preset_name) in enumerate(presets):
        _set_stage_progress(
            training_state,
            progress_callback,
            stage="sft",
            stage_message=f"SFT preset: {preset_name} (batch={batch_size}, seq_len={seq_len})",
        )
        callbacks = _compose_callbacks(
            stop_callback,
            _build_stage_progress_callback(
                transformers_module=transformers_module,
                training_state=training_state,
                progress_callback=progress_callback,
                stage_name="sft",
                default_max_steps=max(1, config.rl.sft.epochs),
            ),
        )
        common_arg_kwargs = {
            "output_dir": str(output_dir),
            "num_train_epochs": config.rl.sft.epochs,
            "learning_rate": config.rl.sft.learning_rate,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": 1,
            "logging_steps": 10,
            "save_strategy": "no",
            "report_to": [],
            "bf16": bool(getattr(torch_module, "bfloat16", None) == torch_dtype),
            "fp16": bool(getattr(torch_module, "float16", None) == torch_dtype),
            "gradient_checkpointing": True,
        }
        try:
            if hasattr(trl_module, "SFTTrainer"):
                sft_trainer_cls = trl_module.SFTTrainer
                sft_config_cls = getattr(trl_module, "SFTConfig", None)
                if sft_config_cls is not None:
                    sft_args = _construct_with_supported_kwargs(
                        sft_config_cls,
                        common_arg_kwargs,
                    )
                else:
                    sft_args = _construct_with_supported_kwargs(
                        transformers_module.TrainingArguments,
                        common_arg_kwargs,
                    )
                trainer_kwargs = {
                    "model": base_model,
                    "args": sft_args,
                    "train_dataset": sft_dataset,
                    "peft_config": lora_config,
                    "dataset_text_field": "text",
                    "max_seq_length": seq_len,
                    "model_init_kwargs": {
                        "torch_dtype": torch_dtype,
                        "low_cpu_mem_usage": True,
                    },
                    "tokenizer": tokenizer,
                    "processing_class": tokenizer,
                    "callbacks": callbacks,
                }
                trainer_kwargs = _filter_kwargs_for_callable(
                    sft_trainer_cls,
                    trainer_kwargs,
                )
                trainer = sft_trainer_cls(**trainer_kwargs)
                trainer.train()
                trainer.model.save_pretrained(str(adapter_dir))
                tokenizer.save_pretrained(str(adapter_dir))
                notes.append(f"SFT warm-start complete ({preset_name}).")
                return notes

            notes.append(
                "TRL SFTTrainer unavailable; falling back to transformers Trainer for SFT warm-start."
            )
            training_args = _construct_with_supported_kwargs(
                transformers_module.TrainingArguments,
                common_arg_kwargs,
            )

            model = _load_causal_lm(
                transformers_module=transformers_module,
                model_name=base_model,
                torch_dtype=torch_dtype,
                prefer_cpu=False,
            )
            model = peft_module.get_peft_model(model, lora_config)

            tokenized_dataset = sft_dataset.map(
                lambda row: _tokenize_sft_row(
                    row=row,
                    tokenizer=tokenizer,
                    max_length=seq_len,
                ),
                remove_columns=sft_dataset.column_names,
            )
            trainer_kwargs = {
                "model": model,
                "args": training_args,
                "train_dataset": tokenized_dataset,
                "data_collator": transformers_module.DataCollatorForLanguageModeling(
                    tokenizer=tokenizer,
                    mlm=False,
                ),
                "callbacks": callbacks,
            }
            trainer_kwargs = _filter_kwargs_for_callable(
                transformers_module.Trainer,
                trainer_kwargs,
            )
            trainer = transformers_module.Trainer(**trainer_kwargs)
            trainer.train()
            trainer.model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            notes.append(f"SFT warm-start complete ({preset_name}, transformers fallback).")
            return notes
        except RuntimeError as exc:
            if _is_oom_error(exc) and index < len(presets) - 1:
                attempted_low_memory = True
                notes.append(
                    "SFT OOM detected. Retrying with lower-memory preset "
                    f"(batch={presets[index + 1][0]}, seq_len={presets[index + 1][1]})."
                )
                _cleanup_torch_memory(torch_module)
                continue
            raise
        finally:
            _cleanup_torch_memory(torch_module)

    if attempted_low_memory:
        notes.append("SFT fallback attempts exhausted due OOM.")
    return notes


def _run_grpo_stage(
    *,
    trl_module: Any,
    transformers_module: Any,
    base_model: str,
    tokenizer: Any,
    lora_config: Any,
    grpo_dataset: Any,
    output_dir: Path,
    adapter_dir: Path,
    config: RunConfig,
    reward_function: Callable[..., list[float]],
    stop_callback: Any | None,
    torch_module: Any,
    torch_dtype: Any,
    training_state: TrainingState,
    progress_callback: Callable[[TrainingState], None] | None,
) -> list[str]:
    """Run the GRPO optimization stage with adaptive memory presets.

    Args:
        trl_module: Imported `trl` module namespace.
        transformers_module: Imported `transformers` module namespace.
        base_model: Base model identifier/path used to initialize training.
        tokenizer: Tokenizer instance used for dataset preparation.
        lora_config: LoRA adapter configuration for GRPO training.
        grpo_dataset: Prompt/completion dataset used by GRPO trainer.
        output_dir: Temporary trainer output directory.
        adapter_dir: Destination directory for trained LoRA adapter weights.
        config: Runtime configuration object.
        reward_function: Reward callable consumed by GRPO trainer.
        stop_callback: Optional trainer callback used to support cancellation.
        torch_module: Imported `torch` module namespace.
        torch_dtype: Effective dtype selected for this stage.
        training_state: Mutable training state object for progress reporting.
        progress_callback: Optional callback for live progress updates.

    Returns:
        Human-readable stage notes describing selected presets and adjustments.

    Raises:
        Exception: Propagates trainer/runtime failures after retries are exhausted.

    Notes:
        Important flow: normalize generation batch divisibility, try progressively
        smaller memory presets on OOM, and persist adapter/tokenizer outputs once
        a full GRPO run completes.
    """
    notes: list[str] = []
    _reset_dir(output_dir)
    _reset_dir(adapter_dir)

    grpo_config_cls = trl_module.GRPOConfig
    grpo_trainer_cls = trl_module.GRPOTrainer
    presets = [
        (
            max(2, config.rl.grpo.group_size),
            2048,
            max(32, config.rl.grpo.generation_max_tokens),
            2,
            "configured",
        ),
        (
            2,
            1024,
            min(128, max(32, config.rl.grpo.generation_max_tokens)),
            1,
            "low_memory_retry",
        ),
        (
            2,
            512,
            64,
            1,
            "ultra_low_memory_retry",
        ),
    ]
    for index, (num_generations, prompt_len, completion_len, per_device_train_batch_size, preset_name) in enumerate(presets):
        gradient_accumulation_steps = 1
        generation_batch_size = max(
            1,
            int(per_device_train_batch_size) * int(gradient_accumulation_steps),
        )
        effective_num_generations = _normalize_num_generations(
            requested=max(1, int(num_generations)),
            generation_batch_size=generation_batch_size,
        )
        if effective_num_generations != int(num_generations):
            notes.append(
                "Adjusted GRPO num_generations from "
                f"{num_generations} to {effective_num_generations} "
                f"to satisfy generation_batch_size divisibility ({generation_batch_size})."
            )
        _set_stage_progress(
            training_state,
            progress_callback,
            stage="grpo",
            stage_message=(
                "GRPO preset: "
                f"{preset_name} (gen_batch={generation_batch_size}, gen={effective_num_generations}, "
                f"prompt={prompt_len}, completion={completion_len})"
            ),
        )
        callbacks = _compose_callbacks(
            stop_callback,
            _build_stage_progress_callback(
                transformers_module=transformers_module,
                training_state=training_state,
                progress_callback=progress_callback,
                stage_name="grpo",
                default_max_steps=max(1, config.rl.grpo.steps),
            ),
        )
        try:
            grpo_args = _construct_with_supported_kwargs(
                grpo_config_cls,
                {
                    "output_dir": str(output_dir),
                    "learning_rate": config.rl.grpo.learning_rate,
                    "max_steps": config.rl.grpo.steps,
                    "per_device_train_batch_size": per_device_train_batch_size,
                    "gradient_accumulation_steps": gradient_accumulation_steps,
                    "num_generations": effective_num_generations,
                    "max_prompt_length": prompt_len,
                    "max_completion_length": completion_len,
                    "temperature": config.rl.grpo.temperature,
                    "top_p": config.rl.grpo.top_p,
                    "logging_steps": 10,
                    "save_strategy": "no",
                    "report_to": [],
                    "bf16": bool(getattr(torch_module, "bfloat16", None) == torch_dtype),
                    "fp16": bool(getattr(torch_module, "float16", None) == torch_dtype),
                    "gradient_checkpointing": True,
                },
            )
            trainer_kwargs = {
                "model": base_model,
                "args": grpo_args,
                "train_dataset": grpo_dataset,
                "reward_funcs": [reward_function],
                "reward_func": reward_function,
                "peft_config": lora_config,
                "model_init_kwargs": {
                    "torch_dtype": torch_dtype,
                    "low_cpu_mem_usage": True,
                },
                "tokenizer": tokenizer,
                "processing_class": tokenizer,
                "callbacks": callbacks,
            }
            trainer_kwargs = _filter_kwargs_for_callable(
                grpo_trainer_cls,
                trainer_kwargs,
            )
            trainer = grpo_trainer_cls(**trainer_kwargs)
            trainer.train()
            trainer.model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            notes.append(
                "GRPO stage complete "
                f"({preset_name}, generation_batch_size={generation_batch_size}, "
                f"generations={effective_num_generations}, prompt={prompt_len}, completion={completion_len})."
            )
            return notes
        except RuntimeError as exc:
            if _is_oom_error(exc) and index < len(presets) - 1:
                notes.append(
                    "GRPO OOM detected. Retrying with lower-memory preset "
                    f"(generations={presets[index + 1][0]}, prompt={presets[index + 1][1]}, "
                    f"completion={presets[index + 1][2]}, generation_batch_size={presets[index + 1][3]})."
                )
                _cleanup_torch_memory(torch_module)
                continue
            raise
        finally:
            _cleanup_torch_memory(torch_module)
    return notes


def _merge_lora_adapter(
    *,
    transformers_module: Any,
    peft_module: Any,
    base_model: str,
    adapter_path: Path,
    merged_output: Path,
    tokenizer: Any,
    torch_module: Any,
    torch_dtype: Any,
) -> None:
    """Handle merge lora adapter.
    
    Args:
        transformers_module: Transformers module used by this routine.
        peft_module: Peft module used by this routine.
        base_model: Base model used by this routine.
        adapter_path: Filesystem path for adapter path.
        merged_output: Filesystem path for merged output.
        tokenizer: Tokenizer instance used for dataset preparation.
        torch_module: Torch module used by this routine.
        torch_dtype: Torch dtype used by this routine.
    """
    _reset_dir(merged_output)
    base = _load_causal_lm(
        transformers_module=transformers_module,
        model_name=base_model,
        torch_dtype=torch_dtype,
        prefer_cpu=True,
    )
    peft_model = peft_module.PeftModel.from_pretrained(base, str(adapter_path))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_output), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_output))
    _cleanup_torch_memory(torch_module)


def _compose_sft_text(*, prompt: str, completion: str) -> str:
    """Compose sft text.
    
    Args:
        prompt: Prompt used by this routine.
        completion: Completion used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    return f"{prompt.strip()}\n\nASSISTANT:\n{completion.strip()}"


def _tokenize_sft_row(*, row: dict[str, Any], tokenizer: Any, max_length: int) -> dict[str, Any]:
    """Tokenize sft row.
    
    Args:
        row: Mapping that provides row data.
        tokenizer: Tokenizer instance used for dataset preparation.
        max_length: Max length used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    encoded = tokenizer(
        str(row.get("text", "")),
        truncation=True,
        max_length=max(256, max_length),
    )
    encoded["labels"] = list(encoded["input_ids"])
    return encoded


def _construct_with_supported_kwargs(factory: Any, kwargs: dict[str, Any]) -> Any:
    """Handle construct with supported kwargs.
    
    Args:
        factory: Factory used by this routine.
        kwargs: Mapping that provides kwargs data.
    
    Returns:
        Computed value produced by the routine.
    """
    filtered = _filter_kwargs_for_callable(factory, kwargs)
    return factory(**filtered)


def _filter_kwargs_for_callable(target: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs for callable.
    
    Args:
        target: Target value or entity for the operation.
        kwargs: Mapping that provides kwargs data.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    callable_target = target.__init__ if inspect.isclass(target) else target
    params = inspect.signature(callable_target).parameters
    return {
        key: value
        for key, value in kwargs.items()
        if value is not None and key in params
    }


def _build_stop_callback(*, transformers_module: Any, stop_event: Event | None) -> Any | None:
    """Build stop callback.
    
    Args:
        transformers_module: Transformers module used by this routine.
        stop_event: Stop event used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `_StopCallback`, `hasattr`, `is_set` to keep
        validation, transformation, and state updates aligned.
    """
    if stop_event is None:
        return None
    if not hasattr(transformers_module, "TrainerCallback"):
        return None

    class _StopCallback(transformers_module.TrainerCallback):  # type: ignore[misc]
        """Represent stop callback.
        """
        def on_step_end(  # type: ignore[override]
            self,
            args: Any,
            state: Any,
            control: Any,
            **kwargs: Any,
        ) -> Any:
            """Handle on step end.
            
            Args:
                args: Args used by this routine.
                state: Mutable state object passed through the workflow.
                control: Control used by this routine.
                **kwargs: Additional keyword arguments passed through to the implementation.
            
            Returns:
                Computed value produced by the routine.
            """
            del args, state, kwargs
            if stop_event.is_set():
                control.should_training_stop = True
            return control

    return _StopCallback()


def _build_stage_progress_callback(
    *,
    transformers_module: Any,
    training_state: TrainingState,
    progress_callback: Callable[[TrainingState], None] | None,
    stage_name: str,
    default_max_steps: int,
) -> Any | None:
    """Build stage progress callback.
    
    Args:
        transformers_module: Transformers module used by this routine.
        training_state: Training state used by this routine.
        progress_callback: Progress callback used by this routine.
        stage_name: Stage name used by this routine.
        default_max_steps: Default max steps used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `_StageProgressCallback`, `hasattr`,
        `_set_stage_progress` to keep validation, transformation, and state updates aligned.
    """
    if progress_callback is None:
        return None
    if not hasattr(transformers_module, "TrainerCallback"):
        return None

    class _StageProgressCallback(transformers_module.TrainerCallback):  # type: ignore[misc]
        """Represent stage progress callback.
        """
        def on_step_end(  # type: ignore[override]
            self,
            args: Any,
            state: Any,
            control: Any,
            **kwargs: Any,
        ) -> Any:
            """Handle on step end.
            
            Args:
                args: Args used by this routine.
                state: Mutable state object passed through the workflow.
                control: Control used by this routine.
                **kwargs: Additional keyword arguments passed through to the implementation.
            
            Returns:
                Computed value produced by the routine.
            """
            del args, kwargs
            try:
                global_step = int(getattr(state, "global_step", 0))
            except Exception:
                global_step = 0
            try:
                max_steps = int(getattr(state, "max_steps", 0))
            except Exception:
                max_steps = 0
            _set_stage_progress(
                training_state,
                progress_callback,
                stage=stage_name,
                stage_step=max(0, global_step),
                stage_max_steps=max(1, max_steps or default_max_steps),
                emit=False,
            )
            _emit_progress(training_state, progress_callback)
            return control

    return _StageProgressCallback()


def _compose_callbacks(*callbacks: Any | None) -> list[Any] | None:
    """Compose callbacks.
    
    Args:
        *callbacks: Additional positional arguments passed through to the implementation.
    
    Returns:
        Ordered collection produced by this routine.
    """
    valid = [callback for callback in callbacks if callback is not None]
    return valid or None


def _reset_dir(path: Path) -> None:
    """Handle reset dir.
    
    Args:
        path: Filesystem path for reading or writing artifacts.
    """
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _ensure_padding_token(tokenizer: Any) -> None:
    """Ensure padding token.
    
    Args:
        tokenizer: Tokenizer instance used for dataset preparation.
    """
    if getattr(tokenizer, "pad_token", None) is not None:
        return
    eos = getattr(tokenizer, "eos_token", None)
    if eos is not None:
        tokenizer.pad_token = eos


def _preferred_torch_dtype(*, torch_module: Any, preferred: str) -> Any:
    """Handle preferred torch dtype.
    
    Args:
        torch_module: Torch module used by this routine.
        preferred: Preferred value before fallback logic is applied.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `lower`, `getattr`, `callable` to keep
        validation, transformation, and state updates aligned.
    """
    mode = str(preferred).strip().lower()
    if mode == "fp32":
        return torch_module.float32

    cuda = getattr(torch_module, "cuda", None)
    cuda_available = (
        cuda is not None
        and callable(getattr(cuda, "is_available", None))
        and cuda.is_available()
    )
    if mode == "fp16-mixed":
        return torch_module.float16 if cuda_available else torch_module.float32

    # Default policy: bf16-mixed
    if cuda_available:
        if callable(getattr(cuda, "is_bf16_supported", None)) and cuda.is_bf16_supported():
            return torch_module.bfloat16
        return torch_module.float16
    return torch_module.float32


def _cleanup_torch_memory(torch_module: Any) -> None:
    """Handle cleanup torch memory.
    
    Args:
        torch_module: Torch module used by this routine.
    
    Notes:
        Important flow: this routine coordinates `collect`, `getattr`, `callable` to keep
        validation, transformation, and state updates aligned.
    """
    gc.collect()
    cuda = getattr(torch_module, "cuda", None)
    if cuda is None:
        return
    is_available = getattr(cuda, "is_available", None)
    if callable(is_available) and is_available():
        empty_cache = getattr(cuda, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()
        ipc_collect = getattr(cuda, "ipc_collect", None)
        if callable(ipc_collect):
            ipc_collect()


def _is_oom_error(exc: Exception) -> bool:
    """Return whether oom error.
    
    Args:
        exc: Raised exception instance to inspect.
    
    Returns:
        True when the condition holds; otherwise False.
    """
    text = str(exc).lower()
    return "out of memory" in text or "cuda error: out of memory" in text


def _load_causal_lm(
    *,
    transformers_module: Any,
    model_name: str,
    torch_dtype: Any,
    prefer_cpu: bool,
) -> Any:
    """Load causal lm.
    
    Args:
        transformers_module: Transformers module used by this routine.
        model_name: Configured model name from input or routing.
        torch_dtype: Torch dtype used by this routine.
        prefer_cpu: Prefer cpu used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        Exception: If the operation cannot be completed successfully.
    
    Notes:
        Important flow: this routine coordinates `from_pretrained`, `pop` to keep validation,
        transformation, and state updates aligned.
    """
    kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "low_cpu_mem_usage": True,
    }
    if prefer_cpu:
        kwargs["device_map"] = "cpu"
    try:
        return transformers_module.AutoModelForCausalLM.from_pretrained(
            model_name,
            **kwargs,
        )
    except Exception:
        if "device_map" in kwargs:
            kwargs.pop("device_map", None)
            return transformers_module.AutoModelForCausalLM.from_pretrained(
                model_name,
                **kwargs,
            )
        raise


class _ReferenceRewardFunction:
    # TRL expects reward callables to expose __name__ for metric keys/logging.
    """Represent reference reward function.
    
    Attributes:
        __name__:   name   used by this routine.
    """
    __name__ = "reference_reward"

    def __call__(self, *args: Any, **kwargs: Any) -> list[float]:
        """Run the callable interface for this object.
        
        Args:
            *args: Additional positional arguments passed through to the implementation.
            **kwargs: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Ordered collection produced by this routine.
        
        Notes:
            Important flow: this routine coordinates `get`, `_as_list`, `enumerate` to keep
            validation, transformation, and state updates aligned.
        """
        completions_raw = kwargs.get("completions")
        if completions_raw is None and len(args) >= 2:
            completions_raw = args[1]
        elif completions_raw is None and len(args) >= 1:
            completions_raw = args[0]

        completions = _as_list(completions_raw)
        if not completions:
            return []

        roles = _as_list(kwargs.get("role"))
        target_rewards_raw = _as_list(kwargs.get("target_reward"))
        rewards: list[float] = []
        for idx, completion_item in enumerate(completions):
            role_name = _pick_from_sequence(roles, idx, default="captain")
            generated_text = _completion_to_text(completion_item)
            generated_sig = _action_signature(
                raw_text=generated_text,
                role_name=role_name,
            )
            target_reward = _coerce_float(
                _pick_from_sequence(target_rewards_raw, idx, default=0.0)
            )
            # Environment-driven base reward comes from trajectory outcomes.
            # Keep only a small format bonus/penalty for parser-valid actions.
            valid_bonus = 0.05 if generated_sig else -0.35
            shaped = max(-2.0, min(2.0, target_reward + valid_bonus))
            rewards.append(shaped)
        return rewards


def _completion_to_text(value: Any) -> str:
    """Handle completion to text.
    
    Args:
        value: Input value to validate or transform.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `isinstance`, `str`, `get` to keep validation,
        transformation, and state updates aligned.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(_completion_to_text(item) for item in content).strip()
        text = value.get("text")
        if isinstance(text, str):
            return text
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, list):
        return "\n".join(_completion_to_text(item) for item in value).strip()
    return str(value)


def _action_signature(*, raw_text: str, role_name: str) -> str:
    """Handle action signature.
    
    Args:
        raw_text: Raw text to parse into structured values.
        role_name: Role name used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    role = _safe_role(role_name)
    proposal = parse_role_proposal(role, raw_text)
    if proposal.parse_error:
        return ""
    payload_blob = json.dumps(
        proposal.action.payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"{proposal.action.action_type.value}|{payload_blob}"


def _safe_role(role_name: str) -> Role:
    """Handle safe role.
    
    Args:
        role_name: Role name used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    normalized = _safe_role_name(role_name)
    try:
        return Role(normalized)
    except Exception:
        return Role.CAPTAIN


def _safe_role_name(role_name: str) -> str:
    """Handle safe role name.
    
    Args:
        role_name: Role name used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    normalized = str(role_name).strip().lower()
    valid = {role.value for role in ROLES}
    return normalized if normalized in valid else Role.CAPTAIN.value


def _as_list(value: Any) -> list[Any]:
    """Handle as list.
    
    Args:
        value: Input value to validate or transform.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `isinstance`, `list` to keep validation,
        transformation, and state updates aligned.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _pick_from_sequence(sequence: list[Any], index: int, *, default: Any) -> Any:
    """Pick from sequence.
    
    Args:
        sequence: Collection of sequence values.
        index: Zero-based index used for deterministic selection.
        default: Fallback value used when parsing fails.
    
    Returns:
        Computed value produced by the routine.
    """
    if not sequence:
        return default
    if 0 <= index < len(sequence):
        return sequence[index]
    return sequence[index % len(sequence)]


def _coerce_float(value: Any) -> float:
    """Coerce float.
    
    Args:
        value: Input value to validate or transform.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `isinstance`, `float` to keep validation,
        transformation, and state updates aligned.
    """
    if isinstance(value, float):
        return value
    if isinstance(value, int):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def _normalize_num_generations(*, requested: int, generation_batch_size: int) -> int:
    """Normalize num generations.
    
    Args:
        requested: Requested used by this routine.
        generation_batch_size: Generation batch size used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `max`, `range`, `int` to keep validation,
        transformation, and state updates aligned.
    """
    req = max(1, int(requested))
    batch = max(1, int(generation_batch_size))
    if batch % req == 0:
        return req
    for candidate in range(min(req, batch), 0, -1):
        if batch % candidate == 0:
            return candidate
    return 1


def _write_stub_artifacts(
    *,
    config: RunConfig,
    adapter_dir: Path,
    merged_dir: Path,
    dataset_path: Path,
    mode: str,
) -> None:
    """Write stub artifacts.
    
    Args:
        config: Runtime configuration object.
        adapter_dir: Filesystem path for adapter dir.
        merged_dir: Filesystem path for merged dir.
        dataset_path: Filesystem path for dataset path.
        mode: Mode used by this routine.
    """
    adapter_metadata = {
        "base_model": config.rl.base_model or config.vllm.model,
        "algorithm": config.rl.algorithm,
        "mode": mode,
        "dataset_path": str(dataset_path),
    }
    (adapter_dir / "adapter_stub.json").write_text(
        json.dumps(adapter_metadata, indent=2),
        encoding="utf-8",
    )
    merged_metadata = {
        "serving_model": config.vllm.model,
        "mode": mode,
        "note": (
            "Merged artifact placeholder. Configure your vLLM server to load the real merged model "
            "from this directory when GRPO training loop is enabled."
        ),
    }
    (merged_dir / "merge_stub.json").write_text(
        json.dumps(merged_metadata, indent=2),
        encoding="utf-8",
    )


def _snapshot_current_model_to_pool(
    *,
    config: RunConfig,
    merged_model_path: Path,
    total_updates: int,
) -> list[str]:
    """Snapshot current model to pool.
    
    Args:
        config: Runtime configuration object.
        merged_model_path: Filesystem path for merged model path.
        total_updates: Total updates used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `max`, `mkdir`, `resolve` to keep validation,
        transformation, and state updates aligned.
    """
    notes: list[str] = []
    configured_cadence = max(1, int(config.rl.opponent_pool.snapshot_every_updates))
    if total_updates < configured_cadence:
        cadence = max(1, total_updates // 4)
        if cadence != configured_cadence:
            notes.append(
                "Adaptive opponent snapshot cadence enabled: "
                f"{configured_cadence} -> {cadence} (total_updates={total_updates})."
            )
    else:
        cadence = configured_cadence

    pool_dir = Path(config.rl.artifacts_dir) / "opponent_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    source = merged_model_path.resolve()
    for step in range(cadence, total_updates + 1, cadence):
        snapshot_path = pool_dir / f"step_{step:07d}"
        if snapshot_path.exists():
            continue
        try:
            os.symlink(source, snapshot_path, target_is_directory=True)
        except Exception:
            snapshot_path.mkdir(parents=True, exist_ok=True)
            (snapshot_path / "model_ref.txt").write_text(
                str(source),
                encoding="utf-8",
            )
        notes.append(f"Opponent-pool snapshot stored at step {step}: {snapshot_path}")

    max_count = max(1, int(config.rl.opponent_pool.max_checkpoints))
    snapshots = sorted(
        [path for path in pool_dir.iterdir() if path.is_dir() or path.is_symlink()]
    )
    for obsolete in snapshots[: max(0, len(snapshots) - max_count)]:
        try:
            if obsolete.is_symlink():
                obsolete.unlink(missing_ok=True)
            else:
                shutil.rmtree(obsolete)
        except Exception:
            notes.append(f"Could not prune old opponent snapshot: {obsolete}")
    return notes


def _on_episode_finished(
    state: TrainingState,
    callback: Callable[[TrainingState], None] | None,
    *,
    episode: RolloutEpisode,
    bootstrap_started_count: int | None = None,
) -> None:
    """Handle on episode finished.
    
    Args:
        state: Mutable state object passed through the workflow.
        callback: Callback used by this routine.
        episode: Episode record used for evaluation or training.
        bootstrap_started_count: Bootstrap started count used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_episode_loss`, `append`, `touch` to keep
        validation, transformation, and state updates aligned.
    """
    max_episode_winner_history = 64
    previous_count = state.episodes_collected
    episode_loss = _episode_loss(episode=episode)
    previous_loss = state.loss if state.loss is not None else episode_loss
    total = (previous_loss * previous_count) + episode_loss
    state.episodes_collected += 1
    state.loss = total / max(1, state.episodes_collected)
    state.episode_winners.append(_episode_winner_code(episode=episode))
    if len(state.episode_winners) > max_episode_winner_history:
        state.episode_winners = state.episode_winners[-max_episode_winner_history:]
    if state.stage == "bootstrap":
        max_stage = max(1, int(state.stage_max_steps or 1))
        if bootstrap_started_count is None:
            stage_completed = state.episodes_collected
        else:
            stage_completed = max(0, state.episodes_collected - bootstrap_started_count)
        state.stage_step = min(max_stage, stage_completed)
        state.stage_max_steps = max_stage
        state.stage_message = "Collecting bootstrap self-play episodes."
    state.touch()
    if callback is not None:
        callback(state)


def _episode_loss(*, episode: RolloutEpisode) -> float:
    """Handle episode loss.
    
    Args:
        episode: Episode record used for evaluation or training.
    
    Returns:
        Computed value produced by the routine.
    """
    learner_team_id = episode.learner_team_id
    if learner_team_id is None:
        return 0.5
    if episode.winner is None:
        return 0.5
    return 0.0 if episode.winner == learner_team_id else 1.0


def _episode_winner_code(*, episode: RolloutEpisode) -> str:
    """Handle episode winner code.
    
    Args:
        episode: Episode record used for evaluation or training.
    
    Returns:
        Computed value produced by the routine.
    """
    if episode.winner is None:
        return "T"
    learner_team_id = episode.learner_team_id
    if learner_team_id is not None and episode.winner == learner_team_id:
        return "M"
    return "B"


def _emit_progress(
    state: TrainingState,
    callback: Callable[[TrainingState], None] | None,
) -> None:
    """Emit progress.
    
    Args:
        state: Mutable state object passed through the workflow.
        callback: Callback used by this routine.
    """
    state.touch()
    if callback is not None:
        callback(state)


def _set_stage_progress(
    state: TrainingState,
    callback: Callable[[TrainingState], None] | None,
    *,
    stage: str,
    stage_step: int | None = None,
    stage_max_steps: int | None = None,
    stage_message: str | None = None,
    emit: bool = True,
) -> None:
    """Handle set stage progress.
    
    Args:
        state: Mutable state object passed through the workflow.
        callback: Callback used by this routine.
        stage: Stage used by this routine.
        stage_step: Stage step used by this routine.
        stage_max_steps: Stage max steps used by this routine.
        stage_message: Stage message used by this routine.
        emit: Emit used by this routine.
    
    Notes:
        Important flow: this routine coordinates `max`, `_emit_progress`, `int` to keep
        validation, transformation, and state updates aligned.
    """
    state.stage = stage
    if stage_step is not None:
        state.stage_step = max(0, int(stage_step))
    if stage_max_steps is not None:
        state.stage_max_steps = max(1, int(stage_max_steps))
    if stage_message is not None:
        state.stage_message = stage_message
    if emit:
        _emit_progress(state, callback)

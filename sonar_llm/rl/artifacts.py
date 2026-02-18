"""Application logic for sonar_llm.rl.artifacts.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sonar_llm.cli.config import RunConfig
from sonar_llm.rl.schemas import RLArtifactManifest


def ensure_rl_directories(config: RunConfig) -> dict[str, Path]:
    """Ensure rl directories.
    
    Args:
        config: Runtime configuration object.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    artifacts_root = Path(config.rl.artifacts_dir)
    adapter_dir = Path(config.rl.trained_adapter_dir)
    merged_dir = Path(config.rl.merged_model_dir)
    for path in (artifacts_root, adapter_dir, merged_dir):
        path.mkdir(parents=True, exist_ok=True)
    return {
        "artifacts_root": artifacts_root,
        "adapter_dir": adapter_dir,
        "merged_dir": merged_dir,
    }


def manifest_path(config: RunConfig) -> Path:
    """Handle manifest path.
    
    Args:
        config: Runtime configuration object.
    
    Returns:
        Path pointing to the resolved or generated filesystem resource.
    """
    return Path(config.rl.artifacts_dir) / "manifest.json"


def training_report_path(config: RunConfig) -> Path:
    """Handle training report path.
    
    Args:
        config: Runtime configuration object.
    
    Returns:
        Path pointing to the resolved or generated filesystem resource.
    """
    return Path(config.rl.artifacts_dir) / "training_report.json"


def training_log_path(config: RunConfig) -> Path:
    """Handle training log path.
    
    Args:
        config: Runtime configuration object.
    
    Returns:
        Path pointing to the resolved or generated filesystem resource.
    """
    return Path(config.rl.artifacts_dir) / "training_log.jsonl"


def write_manifest(path: Path, manifest: RLArtifactManifest) -> None:
    """Write manifest.
    
    Args:
        path: Filesystem path for reading or writing artifacts.
        manifest: Artifact manifest to serialize or validate.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")


def read_manifest(path: Path) -> RLArtifactManifest:
    """Read manifest.
    
    Args:
        path: Filesystem path for reading or writing artifacts.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid manifest payload in {path}.")
    return RLArtifactManifest.from_dict(payload)


def config_hash(config: RunConfig) -> str:
    """Handle config hash.
    
    Args:
        config: Runtime configuration object.
    
    Returns:
        Computed value produced by the routine.
    """
    payload: dict[str, Any] = {
        "vllm": {
            "base_url": config.vllm.base_url,
            "model": config.vllm.model,
            "trained_base_url": config.vllm.trained_base_url,
            "trained_model": config.vllm.trained_model,
        },
        "sampling": {
            "temperature": config.sampling.temperature,
            "max_tokens": config.sampling.max_tokens,
            "top_p": config.sampling.top_p,
            "seed": config.sampling.seed,
        },
        "game": {
            "width": config.game.width,
            "height": config.game.height,
            "islands": config.game.islands,
            "max_turns": config.game.max_turns,
        },
        "experiment": {
            "episodes": config.experiment.episodes,
            "seed": config.experiment.seed,
        },
        "rl": {
            "mode_default": config.rl.mode_default,
            "run_profile_default": config.rl.run_profile_default,
            "algorithm": config.rl.algorithm,
            "mixed_precision": config.rl.mixed_precision,
            "base_model": config.rl.base_model,
            "sft": {
                "epochs": config.rl.sft.epochs,
                "learning_rate": config.rl.sft.learning_rate,
                "batch_size": config.rl.sft.batch_size,
            },
            "grpo": {
                "group_size": config.rl.grpo.group_size,
                "learning_rate": config.rl.grpo.learning_rate,
                "steps": config.rl.grpo.steps,
                "generation_max_tokens": config.rl.grpo.generation_max_tokens,
                "temperature": config.rl.grpo.temperature,
                "top_p": config.rl.grpo.top_p,
            },
            "rollout": {
                "episodes_per_iteration": config.rl.rollout.episodes_per_iteration,
                "max_turns": config.rl.rollout.max_turns,
                "eval_every_steps": config.rl.rollout.eval_every_steps,
                "eval_episodes": config.rl.rollout.eval_episodes,
                "eval_every_iterations": config.rl.rollout.eval_every_iterations,
                "early_stop_patience_evals": config.rl.rollout.early_stop_patience_evals,
                "replay_mix_ratio": config.rl.rollout.replay_mix_ratio,
                "replay_buffer_size": config.rl.rollout.replay_buffer_size,
            },
            "reward_weights": {
                "terminal_win": config.rl.reward_weights.terminal_win,
                "terminal_loss": config.rl.reward_weights.terminal_loss,
                "illegal_proposal": config.rl.reward_weights.illegal_proposal,
                "self_damage": config.rl.reward_weights.self_damage,
                "enemy_damage": config.rl.reward_weights.enemy_damage,
                "arbiter_intervention": config.rl.reward_weights.arbiter_intervention,
                "captain_tiebreak_turn": config.rl.reward_weights.captain_tiebreak_turn,
                "fallback_turn": config.rl.reward_weights.fallback_turn,
                "faster_win_bonus": config.rl.reward_weights.faster_win_bonus,
            },
            "opponent_pool": {
                "latest_weight": config.rl.opponent_pool.latest_weight,
                "older_weight": config.rl.opponent_pool.older_weight,
                "baseline_weight": config.rl.opponent_pool.baseline_weight,
                "snapshot_every_updates": config.rl.opponent_pool.snapshot_every_updates,
                "max_checkpoints": config.rl.opponent_pool.max_checkpoints,
            },
        },
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def git_commit_hash() -> str | None:
    """Handle git commit hash.
    
    Returns:
        Computed value produced by the routine.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception:
        return None
    value = completed.stdout.strip()
    return value or None


def build_manifest(
    *,
    config: RunConfig,
    adapter_path: Path,
    merged_model_path: Path,
    eval_metrics: dict[str, Any],
    notes: list[str] | None = None,
) -> RLArtifactManifest:
    """Build manifest.
    
    Args:
        config: Runtime configuration object.
        adapter_path: Filesystem path for adapter path.
        merged_model_path: Filesystem path for merged model path.
        eval_metrics: Mapping that provides eval metrics data.
        notes: Collection of notes values.
    
    Returns:
        Computed value produced by the routine.
    """
    return RLArtifactManifest(
        base_model=config.rl.base_model or config.vllm.model,
        adapter_path=str(adapter_path),
        merged_model_path=str(merged_model_path),
        algorithm=config.rl.algorithm,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        config_hash=config_hash(config),
        git_commit=git_commit_hash(),
        eval_metrics=eval_metrics,
        notes=notes or [],
    )

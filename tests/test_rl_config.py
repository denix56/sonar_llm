"""Test coverage for rl config behavior.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from sonar_llm.cli.config import load_run_config


def _write_config(tmp_path: Path, body: str) -> Path:
    """Validate that write config.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        body: Body used by this routine.
    
    Returns:
        Path pointing to the resolved or generated filesystem resource.
    """
    path = tmp_path / "run.yaml"
    path.write_text(textwrap.dedent(body).strip() + "\n", encoding="utf-8")
    return path


def test_load_run_config_populates_rl_defaults(tmp_path: Path) -> None:
    """Validate that load run config populates rl defaults.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    
    Notes:
        Important flow: this routine coordinates `_write_config`, `load_run_config`, `endswith`
        to keep validation, transformation, and state updates aligned.
    """
    config_path = _write_config(
        tmp_path,
        """
        vllm:
          base_url: http://127.0.0.1:8000
          model: baseline-model
        """,
    )

    config = load_run_config(config_path)

    assert config.rl.mode_default == "no_rl"
    assert config.rl.run_profile_default == "mirror_self_play"
    assert config.rl.algorithm == "grpo"
    assert config.rl.mixed_precision == "bf16-mixed"
    assert config.rl.base_model == "baseline-model"
    assert config.rl.trained_adapter_dir.endswith("/adapter")
    assert config.rl.merged_model_dir.endswith("/merged_model")
    assert config.rl.opponent_pool.latest_weight == 0.5
    assert config.rl.opponent_pool.older_weight == 0.3
    assert config.rl.opponent_pool.baseline_weight == 0.2
    assert config.rl.opponent_pool.snapshot_every_updates == 500
    assert config.rl.rollout.eval_every_iterations == 10
    assert config.rl.rollout.early_stop_patience_evals == 3
    assert config.rl.rollout.replay_mix_ratio == 0.35
    assert config.rl.rollout.replay_buffer_size == 4000
    assert config.rl.rollout.runtime_lora_enabled is False
    assert config.rl.rollout.runtime_lora_name == "learner_live"
    assert config.rl.rollout.runtime_lora_load_inplace is True
    assert config.rl.rollout.runtime_lora_timeout_s == 30
    assert config.rl.reward_weights.captain_tiebreak_turn == -0.05
    assert config.rl.reward_weights.fallback_turn == -0.15
    assert config.rl.reward_weights.faster_win_bonus == 0.25
    assert config.vllm.trained_base_url is None
    assert config.vllm.trained_model is None
    assert config.vllm.trained_api_key_env is None
    assert config.vllm.enable_tool_calling is False


def test_load_run_config_accepts_rl_overrides(tmp_path: Path) -> None:
    """Validate that load run config accepts rl overrides.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    
    Notes:
        Important flow: this routine coordinates `_write_config`, `load_run_config` to keep
        validation, transformation, and state updates aligned.
    """
    config_path = _write_config(
        tmp_path,
        """
        vllm:
          base_url: http://127.0.0.1:8000
          model: baseline-model
          enable_tool_calling: true
          trained_base_url: http://127.0.0.1:8001
          trained_model: trained-model
          trained_api_key_env: trained-token
        rl:
          mode_default: run_trained
          run_profile_default: trained_vs_no_rl
          mixed_precision: fp16-mixed
          base_model: hf://frozen-base
          artifacts_dir: /tmp/rl_artifacts
          trained_adapter_dir: /tmp/rl_artifacts/adapter_best
          merged_model_dir: /tmp/rl_artifacts/merged
          success_win_rate_delta: 0.12
          sft:
            epochs: 3
            learning_rate: 2.0e-5
            batch_size: 4
          grpo:
            group_size: 6
            learning_rate: 1.0e-5
            steps: 50
            generation_max_tokens: 300
            temperature: 0.8
            top_p: 0.9
          rollout:
            episodes_per_iteration: 5
            max_turns: 90
            eval_every_steps: 10
            eval_episodes: 15
            eval_every_iterations: 7
            early_stop_patience_evals: 2
            replay_mix_ratio: 0.6
            replay_buffer_size: 5000
            runtime_lora_enabled: true
            runtime_lora_name: learner_live_custom
            runtime_lora_load_inplace: false
            runtime_lora_timeout_s: 45
          reward_weights:
            terminal_win: 2.0
            terminal_loss: -1.5
            illegal_proposal: -0.4
            self_damage: -0.8
            enemy_damage: 0.3
            arbiter_intervention: -0.2
            captain_tiebreak_turn: -0.12
            fallback_turn: -0.3
            faster_win_bonus: 0.45
          opponent_pool:
            latest_weight: 0.45
            older_weight: 0.35
            baseline_weight: 0.20
            snapshot_every_updates: 700
            max_checkpoints: 9
        """,
    )

    config = load_run_config(config_path)

    assert config.rl.mode_default == "run_trained"
    assert config.rl.run_profile_default == "trained_vs_no_rl"
    assert config.vllm.trained_base_url == "http://127.0.0.1:8001"
    assert config.vllm.trained_model == "trained-model"
    assert config.vllm.trained_api_key_env == "trained-token"
    assert config.vllm.enable_tool_calling is True
    assert config.rl.mixed_precision == "fp16-mixed"
    assert config.rl.base_model == "hf://frozen-base"
    assert config.rl.artifacts_dir == "/tmp/rl_artifacts"
    assert config.rl.trained_adapter_dir == "/tmp/rl_artifacts/adapter_best"
    assert config.rl.merged_model_dir == "/tmp/rl_artifacts/merged"
    assert config.rl.success_win_rate_delta == 0.12
    assert config.rl.sft.epochs == 3
    assert config.rl.grpo.group_size == 6
    assert config.rl.rollout.max_turns == 90
    assert config.rl.rollout.eval_every_iterations == 7
    assert config.rl.rollout.early_stop_patience_evals == 2
    assert config.rl.rollout.replay_mix_ratio == 0.6
    assert config.rl.rollout.replay_buffer_size == 5000
    assert config.rl.rollout.runtime_lora_enabled is True
    assert config.rl.rollout.runtime_lora_name == "learner_live_custom"
    assert config.rl.rollout.runtime_lora_load_inplace is False
    assert config.rl.rollout.runtime_lora_timeout_s == 45
    assert config.rl.reward_weights.self_damage == -0.8
    assert config.rl.reward_weights.captain_tiebreak_turn == -0.12
    assert config.rl.reward_weights.fallback_turn == -0.3
    assert config.rl.reward_weights.faster_win_bonus == 0.45
    assert config.rl.opponent_pool.latest_weight == 0.45
    assert config.rl.opponent_pool.older_weight == 0.35
    assert config.rl.opponent_pool.baseline_weight == 0.20
    assert config.rl.opponent_pool.snapshot_every_updates == 700
    assert config.rl.opponent_pool.max_checkpoints == 9


def test_load_run_config_rejects_invalid_rl_mode(tmp_path: Path) -> None:
    """Validate that load run config rejects invalid rl mode.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    config_path = _write_config(
        tmp_path,
        """
        vllm:
          base_url: http://127.0.0.1:8000
          model: baseline-model
        rl:
          mode_default: invalid
        """,
    )

    with pytest.raises(ValueError, match="rl.mode_default"):
        load_run_config(config_path)


def test_load_run_config_rejects_invalid_run_profile_default(tmp_path: Path) -> None:
    """Validate that load run config rejects invalid run profile default.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    config_path = _write_config(
        tmp_path,
        """
        vllm:
          base_url: http://127.0.0.1:8000
          model: baseline-model
        rl:
          run_profile_default: invalid_profile
        """,
    )

    with pytest.raises(ValueError, match="rl.run_profile_default"):
        load_run_config(config_path)


def test_load_run_config_rejects_invalid_mixed_precision(tmp_path: Path) -> None:
    """Validate that load run config rejects invalid mixed precision.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    config_path = _write_config(
        tmp_path,
        """
        vllm:
          base_url: http://127.0.0.1:8000
          model: baseline-model
        rl:
          mixed_precision: tf32
        """,
    )

    with pytest.raises(ValueError, match="rl.mixed_precision"):
        load_run_config(config_path)


def test_load_run_config_rejects_empty_opponent_pool_weights(tmp_path: Path) -> None:
    """Validate that load run config rejects empty opponent pool weights.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    config_path = _write_config(
        tmp_path,
        """
        vllm:
          base_url: http://127.0.0.1:8000
          model: baseline-model
        rl:
          opponent_pool:
            latest_weight: 0
            older_weight: 0
            baseline_weight: 0
        """,
    )

    with pytest.raises(ValueError, match="opponent_pool"):
        load_run_config(config_path)

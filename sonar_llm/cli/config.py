"""Application logic for sonar_llm.cli.config.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class VLLMConfig:
    """Store configuration for vllm.
    
    Attributes:
        base_url: Base URL for the model or service endpoint.
        model: Model identifier to use for inference.
        api_key_env: Name of the environment variable that stores the API key.
        enable_tool_calling: Enable tool/function-calling requests.
        trained_base_url: Trained base url used by this routine.
        trained_model: Trained model used by this routine.
        trained_api_key_env: Trained api key env used by this routine.
    """
    base_url: str
    model: str
    api_key_env: str | None = None
    enable_tool_calling: bool = False
    trained_base_url: str | None = None
    trained_model: str | None = None
    trained_api_key_env: str | None = None


@dataclass
class SamplingConfig:
    """Store configuration for sampling.
    
    Attributes:
        temperature: Temperature used by this routine.
        max_tokens: Max tokens used by this routine.
        top_p: Top p used by this routine.
        seed: Seed value used for deterministic randomization.
    """
    temperature: float = 0.2
    max_tokens: int = 512
    top_p: float = 0.95
    seed: int | None = None


@dataclass
class GameConfig:
    """Store configuration for game.
    
    Attributes:
        width: Width used by this routine.
        height: Height used by this routine.
        islands: Collection of islands values.
        max_turns: Max turns used by this routine.
    """
    width: int = 10
    height: int = 10
    islands: list[list[int]] = field(default_factory=list)
    max_turns: int = 120


@dataclass
class ExperimentConfig:
    """Store configuration for experiment.
    
    Attributes:
        episodes: Episodes used by this routine.
        seed: Seed value used for deterministic randomization.
    """
    episodes: int = 10
    seed: int = 7


@dataclass
class LoggingConfig:
    """Store configuration for logging.
    
    Attributes:
        output_dir: Output dir used by this routine.
    """
    output_dir: str = "artifacts"


@dataclass
class RLSFTConfig:
    """Store configuration for rlsft.
    
    Attributes:
        epochs: Epochs used by this routine.
        learning_rate: Learning rate used by this routine.
        batch_size: Batch size used by this routine.
    """
    epochs: int = 1
    learning_rate: float = 1e-5
    batch_size: int = 2


@dataclass
class RLGRPOConfig:
    """Store configuration for rlgrpo.
    
    Attributes:
        group_size: Group size used by this routine.
        learning_rate: Learning rate used by this routine.
        steps: Steps used by this routine.
        generation_max_tokens: Generation max tokens used by this routine.
        temperature: Temperature used by this routine.
        top_p: Top p used by this routine.
    """
    group_size: int = 4
    learning_rate: float = 5e-6
    steps: int = 64
    generation_max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95


@dataclass
class RLRolloutConfig:
    """Store configuration for rl rollout.
    
    Attributes:
        episodes_per_iteration: Episodes per iteration used by this routine.
        max_turns: Max turns used by this routine.
        eval_every_steps: Eval every steps used by this routine.
        eval_episodes: Eval episodes used by this routine.
        eval_every_iterations: Eval every iterations used by this routine.
        early_stop_patience_evals: Early stop patience evals used by this routine.
        replay_mix_ratio: Replay mix ratio used by this routine.
        replay_buffer_size: Replay buffer size used by this routine.
        runtime_lora_enabled: Runtime lora enabled used by this routine.
        runtime_lora_name: Runtime lora name used by this routine.
    """
    episodes_per_iteration: int = 8
    max_turns: int = 120
    eval_every_steps: int = 16
    eval_episodes: int = 20
    eval_every_iterations: int = 10
    early_stop_patience_evals: int = 3
    replay_mix_ratio: float = 0.35
    replay_buffer_size: int = 4000
    runtime_lora_enabled: bool = False
    runtime_lora_name: str = "learner_live"
    runtime_lora_load_inplace: bool = True
    runtime_lora_timeout_s: int = 30


@dataclass
class RLRewardWeights:
    """Represent rl reward weights.
    
    Attributes:
        terminal_win: Terminal win used by this routine.
        terminal_loss: Terminal loss used by this routine.
        illegal_proposal: Illegal proposal used by this routine.
        self_damage: Self damage used by this routine.
        enemy_damage: Enemy damage used by this routine.
        arbiter_intervention: Arbiter intervention used by this routine.
        captain_tiebreak_turn: Captain tiebreak turn used by this routine.
        fallback_turn: Fallback turn used by this routine.
        faster_win_bonus: Faster win bonus used by this routine.
    """
    terminal_win: float = 1.0
    terminal_loss: float = -1.0
    illegal_proposal: float = -0.25
    self_damage: float = -0.5
    enemy_damage: float = 0.2
    arbiter_intervention: float = -0.1
    captain_tiebreak_turn: float = -0.05
    fallback_turn: float = -0.15
    faster_win_bonus: float = 0.25


@dataclass
class RLOpponentPoolConfig:
    """Store configuration for rl opponent pool.
    
    Attributes:
        latest_weight: Latest weight used by this routine.
        older_weight: Older weight used by this routine.
        baseline_weight: Baseline weight used by this routine.
        snapshot_every_updates: Snapshot every updates used by this routine.
        max_checkpoints: Max checkpoints used by this routine.
    """
    latest_weight: float = 0.5
    older_weight: float = 0.3
    baseline_weight: float = 0.2
    snapshot_every_updates: int = 500
    max_checkpoints: int = 12


@dataclass
class RLConfig:
    """Store configuration for rl.
    
    Attributes:
        mode_default: Mode default used by this routine.
        run_profile_default: Run profile default used by this routine.
        algorithm: Algorithm used by this routine.
        mixed_precision: Mixed precision used by this routine.
        base_model: Base model used by this routine.
        artifacts_dir: Artifacts dir used by this routine.
        trained_adapter_dir: Trained adapter dir used by this routine.
        merged_model_dir: Merged model dir used by this routine.
        success_win_rate_delta: Success win rate delta used by this routine.
        sft: Sft used by this routine.
    """
    mode_default: str = "no_rl"
    run_profile_default: str = "mirror_self_play"
    algorithm: str = "grpo"
    mixed_precision: str = "bf16-mixed"
    base_model: str = ""
    artifacts_dir: str = "artifacts/rl"
    trained_adapter_dir: str = "artifacts/rl/adapter"
    merged_model_dir: str = "artifacts/rl/merged_model"
    success_win_rate_delta: float = 0.10
    sft: RLSFTConfig = field(default_factory=RLSFTConfig)
    grpo: RLGRPOConfig = field(default_factory=RLGRPOConfig)
    rollout: RLRolloutConfig = field(default_factory=RLRolloutConfig)
    reward_weights: RLRewardWeights = field(default_factory=RLRewardWeights)
    opponent_pool: RLOpponentPoolConfig = field(default_factory=RLOpponentPoolConfig)


@dataclass
class RunConfig:
    """Store configuration for run.
    
    Attributes:
        vllm: Vllm used by this routine.
        sampling: Sampling used by this routine.
        game: Game used by this routine.
        experiment: Experiment used by this routine.
        logging: Logging used by this routine.
        rl: Rl used by this routine.
    """
    vllm: VLLMConfig
    sampling: SamplingConfig
    game: GameConfig
    experiment: ExperimentConfig
    logging: LoggingConfig
    rl: RLConfig


def load_run_config(path: str | Path) -> RunConfig:
    """Load run config.
    
    Args:
        path: Filesystem path for reading or writing artifacts.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    """
    config_path = Path(path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Config root must be a mapping.")

    vllm = _parse_vllm(payload.get("vllm") or {})
    return RunConfig(
        vllm=vllm,
        sampling=_parse_sampling(payload.get("sampling") or {}),
        game=_parse_game(payload.get("game") or {}),
        experiment=_parse_experiment(payload.get("experiment") or {}),
        logging=_parse_logging(payload.get("logging") or {}),
        rl=_parse_rl(payload.get("rl") or {}, default_base_model=vllm.model),
    )


def _parse_vllm(blob: dict[str, Any]) -> VLLMConfig:
    """Parse vllm.
    
    Args:
        blob: Mapping that provides blob data.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    """
    base_url = str(blob.get("base_url", "")).strip()
    model = str(blob.get("model", "")).strip()
    if not base_url:
        raise ValueError("vllm.base_url is required.")
    if not model:
        raise ValueError("vllm.model is required.")
    api_key_env = blob.get("api_key_env")
    enable_tool_calling = blob.get("enable_tool_calling", False)
    trained_base_url = blob.get("trained_base_url")
    trained_model = blob.get("trained_model")
    trained_api_key_env = blob.get("trained_api_key_env")
    return VLLMConfig(
        base_url=base_url,
        model=model,
        api_key_env=str(api_key_env) if api_key_env is not None else None,
        enable_tool_calling=bool(enable_tool_calling),
        trained_base_url=(
            str(trained_base_url).strip()
            if trained_base_url is not None and str(trained_base_url).strip()
            else None
        ),
        trained_model=(
            str(trained_model).strip()
            if trained_model is not None and str(trained_model).strip()
            else None
        ),
        trained_api_key_env=(
            str(trained_api_key_env).strip()
            if trained_api_key_env is not None and str(trained_api_key_env).strip()
            else None
        ),
    )


def _parse_sampling(blob: dict[str, Any]) -> SamplingConfig:
    """Parse sampling.
    
    Args:
        blob: Mapping that provides blob data.
    
    Returns:
        Computed value produced by the routine.
    """
    return SamplingConfig(
        temperature=float(blob.get("temperature", 0.2)),
        max_tokens=int(blob.get("max_tokens", 512)),
        top_p=float(blob.get("top_p", 0.95)),
        seed=int(blob["seed"]) if blob.get("seed") is not None else None,
    )


def _parse_game(blob: dict[str, Any]) -> GameConfig:
    """Parse game.
    
    Args:
        blob: Mapping that provides blob data.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    """
    islands = blob.get("islands") or []
    if not isinstance(islands, list):
        raise ValueError("game.islands must be a list of [x, y].")
    return GameConfig(
        width=int(blob.get("width", 10)),
        height=int(blob.get("height", 10)),
        islands=[[int(coord[0]), int(coord[1])] for coord in islands],
        max_turns=int(blob.get("max_turns", 120)),
    )


def _parse_experiment(blob: dict[str, Any]) -> ExperimentConfig:
    """Parse experiment.
    
    Args:
        blob: Mapping that provides blob data.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    """
    episodes = int(blob.get("episodes", 10))
    if episodes <= 0:
        raise ValueError("experiment.episodes must be > 0.")
    return ExperimentConfig(
        episodes=episodes,
        seed=int(blob.get("seed", 7)),
    )


def _parse_logging(blob: dict[str, Any]) -> LoggingConfig:
    """Parse logging.
    
    Args:
        blob: Mapping that provides blob data.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    """
    output_dir = str(blob.get("output_dir", "artifacts")).strip()
    if not output_dir:
        raise ValueError("logging.output_dir cannot be empty.")
    return LoggingConfig(output_dir=output_dir)


def _parse_rl(blob: dict[str, Any], *, default_base_model: str) -> RLConfig:
    """Parse rl.
    
    Args:
        blob: Mapping that provides blob data.
        default_base_model: Default base model used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    
    Notes:
        Important flow: this routine coordinates `lower`, `strip`, `RLSFTConfig` to keep
        validation, transformation, and state updates aligned.
    """
    mode_default = str(blob.get("mode_default", "no_rl")).strip().lower()
    if mode_default not in {"no_rl", "train_rl", "run_trained"}:
        raise ValueError("rl.mode_default must be one of: no_rl, train_rl, run_trained.")
    run_profile_default = str(
        blob.get("run_profile_default", "mirror_self_play")
    ).strip().lower()
    if run_profile_default not in {"mirror_self_play", "trained_vs_no_rl"}:
        raise ValueError(
            "rl.run_profile_default must be one of: mirror_self_play, trained_vs_no_rl."
        )

    algorithm = str(blob.get("algorithm", "grpo")).strip().lower()
    if algorithm != "grpo":
        raise ValueError("rl.algorithm currently supports only 'grpo'.")
    mixed_precision = str(blob.get("mixed_precision", "bf16-mixed")).strip().lower()
    if mixed_precision not in {"bf16-mixed", "fp16-mixed", "fp32"}:
        raise ValueError(
            "rl.mixed_precision must be one of: bf16-mixed, fp16-mixed, fp32."
        )

    base_model = str(blob.get("base_model", default_base_model)).strip() or default_base_model
    artifacts_dir = str(blob.get("artifacts_dir", "artifacts/rl")).strip() or "artifacts/rl"
    trained_adapter_dir = str(blob.get("trained_adapter_dir", "artifacts/rl/adapter")).strip()
    if not trained_adapter_dir:
        trained_adapter_dir = "artifacts/rl/adapter"
    merged_model_dir = str(blob.get("merged_model_dir", "artifacts/rl/merged_model")).strip()
    if not merged_model_dir:
        merged_model_dir = "artifacts/rl/merged_model"

    sft_blob = blob.get("sft") or {}
    grpo_blob = blob.get("grpo") or {}
    rollout_blob = blob.get("rollout") or {}
    reward_blob = blob.get("reward_weights") or {}
    opponent_pool_blob = blob.get("opponent_pool") or {}

    sft = RLSFTConfig(
        epochs=max(1, int(sft_blob.get("epochs", 1))),
        learning_rate=float(sft_blob.get("learning_rate", 1e-5)),
        batch_size=max(1, int(sft_blob.get("batch_size", 2))),
    )
    grpo = RLGRPOConfig(
        group_size=max(2, int(grpo_blob.get("group_size", 4))),
        learning_rate=float(grpo_blob.get("learning_rate", 5e-6)),
        steps=max(1, int(grpo_blob.get("steps", 64))),
        generation_max_tokens=max(32, int(grpo_blob.get("generation_max_tokens", 256))),
        temperature=float(grpo_blob.get("temperature", 0.7)),
        top_p=float(grpo_blob.get("top_p", 0.95)),
    )
    rollout = RLRolloutConfig(
        episodes_per_iteration=max(1, int(rollout_blob.get("episodes_per_iteration", 8))),
        max_turns=max(1, int(rollout_blob.get("max_turns", 120))),
        eval_every_steps=max(1, int(rollout_blob.get("eval_every_steps", 16))),
        eval_episodes=max(1, int(rollout_blob.get("eval_episodes", 20))),
        eval_every_iterations=max(1, int(rollout_blob.get("eval_every_iterations", 10))),
        early_stop_patience_evals=max(
            1,
            int(rollout_blob.get("early_stop_patience_evals", 3)),
        ),
        replay_mix_ratio=max(
            0.0,
            min(1.0, float(rollout_blob.get("replay_mix_ratio", 0.35))),
        ),
        replay_buffer_size=max(1, int(rollout_blob.get("replay_buffer_size", 4000))),
        runtime_lora_enabled=bool(rollout_blob.get("runtime_lora_enabled", False)),
        runtime_lora_name=(
            str(rollout_blob.get("runtime_lora_name", "learner_live")).strip()
            or "learner_live"
        ),
        runtime_lora_load_inplace=bool(rollout_blob.get("runtime_lora_load_inplace", True)),
        runtime_lora_timeout_s=max(1, int(rollout_blob.get("runtime_lora_timeout_s", 30))),
    )
    reward_weights = RLRewardWeights(
        terminal_win=float(reward_blob.get("terminal_win", 1.0)),
        terminal_loss=float(reward_blob.get("terminal_loss", -1.0)),
        illegal_proposal=float(reward_blob.get("illegal_proposal", -0.25)),
        self_damage=float(reward_blob.get("self_damage", -0.5)),
        enemy_damage=float(reward_blob.get("enemy_damage", 0.2)),
        arbiter_intervention=float(reward_blob.get("arbiter_intervention", -0.1)),
        captain_tiebreak_turn=float(reward_blob.get("captain_tiebreak_turn", -0.05)),
        fallback_turn=float(reward_blob.get("fallback_turn", -0.15)),
        faster_win_bonus=float(reward_blob.get("faster_win_bonus", 0.25)),
    )
    latest_weight = max(0.0, float(opponent_pool_blob.get("latest_weight", 0.5)))
    older_weight = max(0.0, float(opponent_pool_blob.get("older_weight", 0.3)))
    baseline_weight = max(0.0, float(opponent_pool_blob.get("baseline_weight", 0.2)))
    if latest_weight + older_weight + baseline_weight <= 0.0:
        raise ValueError("rl.opponent_pool weights must sum to > 0.")
    opponent_pool = RLOpponentPoolConfig(
        latest_weight=latest_weight,
        older_weight=older_weight,
        baseline_weight=baseline_weight,
        snapshot_every_updates=max(1, int(opponent_pool_blob.get("snapshot_every_updates", 500))),
        max_checkpoints=max(1, int(opponent_pool_blob.get("max_checkpoints", 12))),
    )
    success_delta = float(blob.get("success_win_rate_delta", 0.10))
    if success_delta < 0:
        raise ValueError("rl.success_win_rate_delta must be >= 0.")

    return RLConfig(
        mode_default=mode_default,
        run_profile_default=run_profile_default,
        algorithm=algorithm,
        mixed_precision=mixed_precision,
        base_model=base_model,
        artifacts_dir=artifacts_dir,
        trained_adapter_dir=trained_adapter_dir,
        merged_model_dir=merged_model_dir,
        success_win_rate_delta=success_delta,
        sft=sft,
        grpo=grpo,
        rollout=rollout,
        reward_weights=reward_weights,
        opponent_pool=opponent_pool,
    )

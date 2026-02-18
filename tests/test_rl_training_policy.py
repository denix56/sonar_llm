"""Test coverage for rl training policy behavior.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import sonar_llm.rl.trainer as trainer_module
from sonar_llm.agents.role_agent import RoleAgent
from sonar_llm.cli.config import (
    ExperimentConfig,
    GameConfig,
    LoggingConfig,
    RLConfig,
    RLOpponentPoolConfig,
    RunConfig,
    SamplingConfig,
    VLLMConfig,
)
from sonar_llm.rl.artifacts import read_manifest, training_log_path, write_manifest
from sonar_llm.rl.rollout import RolloutEpisode, RolloutRecord, collect_selfplay_rollouts
from sonar_llm.rl.schemas import RLArtifactManifest, TrainingState, TrainingStatus
from sonar_llm.rl.trainer import (
    _ReferenceRewardFunction,
    _OpponentSampler,
    _build_examples,
    _episode_winner_code,
    _normalize_num_generations,
    _on_episode_finished,
    _run_grpo_stage,
    _safe_role_name,
    _snapshot_current_model_to_pool,
    train_shared_lora,
)
from sonar_llm.types import ActionSpec, ActionType, Message, Role, RoleObservation, RoleProposal


def _config(tmp_path: Path, *, opponent_pool: RLOpponentPoolConfig | None = None) -> RunConfig:
    """Validate that config.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        opponent_pool: Opponent pool used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    (tmp_path / "rl_artifacts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "learner_model").mkdir(parents=True, exist_ok=True)
    rl = RLConfig(
        base_model=str(tmp_path / "learner_model"),
        artifacts_dir=str(tmp_path / "rl_artifacts"),
        trained_adapter_dir=str(tmp_path / "rl_artifacts" / "adapter"),
        merged_model_dir=str(tmp_path / "rl_artifacts" / "merged"),
        opponent_pool=opponent_pool or RLOpponentPoolConfig(),
    )
    return RunConfig(
        vllm=VLLMConfig(base_url="http://127.0.0.1:8000", model="baseline_model"),
        sampling=SamplingConfig(),
        game=GameConfig(),
        experiment=ExperimentConfig(seed=7),
        logging=LoggingConfig(output_dir=str(tmp_path / "artifacts")),
        rl=rl,
    )


def _record(*, team_id: str, role: str) -> RolloutRecord:
    """Validate that record.
    
    Args:
        team_id: Identifier of the team this operation targets.
        role: Role identifier used to select prompts or routing behavior.
    
    Returns:
        Computed value produced by the routine.
    """
    return RolloutRecord(
        episode_id=1,
        turn_index=0,
        team_id=team_id,
        role=role,
        prompt="PROMPT",
        completion="{}",
        resolution_source="direct",
        parse_error=None,
        outcome_events=[],
        metadata={},
    )


def test_build_examples_keeps_only_learner_team_records(tmp_path: Path) -> None:
    """Validate that build examples keeps only learner team records.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    config = _config(tmp_path)
    episode = RolloutEpisode(
        episode_id=1,
        winner="blue",
        turns=2,
        terminal_reason="winner_declared",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[
            _record(team_id="blue", role="captain"),
            _record(team_id="red", role="captain"),
        ],
        event_log_path="events.jsonl",
        learner_team_id="blue",
        opponent_source="latest_previous",
    )
    examples = _build_examples(config=config, episodes=[episode])
    assert len(examples) == 1
    assert examples[0].team_id == "blue"
    assert examples[0].metadata["learner_team_id"] == "blue"


def test_opponent_sampler_uses_latest_previous_and_alternates_side(tmp_path: Path) -> None:
    """Validate that opponent sampler uses latest previous and alternates side.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    
    Notes:
        Important flow: this routine coordinates `_config`, `RLArtifactManifest`,
        `write_manifest` to keep validation, transformation, and state updates aligned.
    """
    config = _config(
        tmp_path,
        opponent_pool=RLOpponentPoolConfig(
            latest_weight=1.0,
            older_weight=0.0,
            baseline_weight=0.0,
            snapshot_every_updates=500,
            max_checkpoints=12,
        ),
    )
    manifest = RLArtifactManifest(
        base_model="base",
        adapter_path=str(tmp_path / "adapter"),
        merged_model_path="remote-previous-model",
        algorithm="grpo",
        created_at="2026-02-17T00:00:00+00:00",
        config_hash="abc123",
        git_commit=None,
        eval_metrics={},
        notes=[],
    )
    write_manifest(Path(config.rl.artifacts_dir) / "manifest.json", manifest)

    sampler = _OpponentSampler.build(config=config, learner_model=config.rl.base_model)
    plan0 = sampler.plan_for_episode(0)
    plan1 = sampler.plan_for_episode(1)

    assert plan0.learner_team_id == "blue"
    assert plan1.learner_team_id == "red"
    assert plan0.opponent_source == "latest_previous"
    assert plan1.opponent_source == "latest_previous"
    assert "remote-previous-model" in plan0.team_models.values()
    assert "remote-previous-model" in plan1.team_models.values()


def test_opponent_sampler_keeps_pool_as_lazy_model_references(tmp_path: Path) -> None:
    """Validate that opponent sampler keeps pool as lazy model references.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    config = _config(tmp_path)
    sampler = _OpponentSampler.build(config=config, learner_model=config.rl.base_model)
    plan = sampler.plan_for_episode(0)
    policy = sampler.to_dict()

    assert policy["gpu_preload_opponent_pool"] is False
    assert isinstance(policy["baseline_model"], str)
    assert isinstance(plan.team_models["blue"], str)
    assert isinstance(plan.team_models["red"], str)


def test_snapshot_current_model_to_pool_uses_cadence_and_prunes(tmp_path: Path) -> None:
    """Validate that snapshot current model to pool uses cadence and prunes.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    config = _config(
        tmp_path,
        opponent_pool=RLOpponentPoolConfig(
            latest_weight=0.5,
            older_weight=0.3,
            baseline_weight=0.2,
            snapshot_every_updates=500,
            max_checkpoints=1,
        ),
    )
    merged_model_dir = Path(config.rl.merged_model_dir)
    merged_model_dir.mkdir(parents=True, exist_ok=True)
    notes = _snapshot_current_model_to_pool(
        config=config,
        merged_model_path=merged_model_dir,
        total_updates=1200,
    )

    pool_dir = Path(config.rl.artifacts_dir) / "opponent_pool"
    snapshots = sorted([p for p in pool_dir.iterdir() if p.is_dir() or p.is_symlink()])
    assert len(snapshots) == 1
    assert snapshots[0].name == "step_0001000"
    assert any("step 500" in note or "step 1000" in note for note in notes)


def test_build_examples_rewards_faster_second_win(tmp_path: Path) -> None:
    """Validate that build examples rewards faster second win.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    config = _config(tmp_path)
    config.rl.reward_weights.faster_win_bonus = 0.4
    episode_slow = RolloutEpisode(
        episode_id=1,
        winner="blue",
        turns=10,
        terminal_reason="winner_declared",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[_record(team_id="blue", role="captain")],
        event_log_path="events_1.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )
    episode_fast = RolloutEpisode(
        episode_id=2,
        winner="blue",
        turns=8,
        terminal_reason="winner_declared",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[_record(team_id="blue", role="captain")],
        event_log_path="events_2.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )

    examples = _build_examples(config=config, episodes=[episode_slow, episode_fast])
    assert len(examples) == 2
    assert examples[1].reward > examples[0].reward


def test_reference_reward_function_prefers_matching_action() -> None:
    """Validate that reference reward function prefers matching action.
    """
    reward_fn = _ReferenceRewardFunction()
    assert reward_fn.__name__ == "reference_reward"
    rewards = reward_fn(
        completions=[
            '{"action":{"action_type":"move","payload":{"direction":"N"}},"outgoing_messages":[]}',
            'not-json',
        ],
        role=["captain", "captain"],
        target_reward=[0.2, 0.2],
    )
    assert len(rewards) == 2
    assert rewards[0] > rewards[1]


def test_safe_role_name_falls_back_for_invalid_role() -> None:
    """Validate that safe role name falls back for invalid role.
    """
    assert _safe_role_name("captain") == "captain"
    assert _safe_role_name("bad-role-name") == "captain"


def test_episode_winner_code_maps_to_model_baseline_tie() -> None:
    """Validate that episode winner code maps to model baseline tie.
    """
    model_wins = RolloutEpisode(
        episode_id=1,
        winner="blue",
        turns=3,
        terminal_reason="winner_declared",
        metrics={},
        records=[],
        event_log_path="events_1.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )
    baseline_wins = RolloutEpisode(
        episode_id=2,
        winner="red",
        turns=4,
        terminal_reason="winner_declared",
        metrics={},
        records=[],
        event_log_path="events_2.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )
    tie = RolloutEpisode(
        episode_id=3,
        winner=None,
        turns=6,
        terminal_reason="max_turns_reached",
        metrics={},
        records=[],
        event_log_path="events_3.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )

    assert _episode_winner_code(episode=model_wins) == "M"
    assert _episode_winner_code(episode=baseline_wins) == "B"
    assert _episode_winner_code(episode=tie) == "T"


def test_on_episode_finished_appends_winner_history() -> None:
    """Validate that on episode finished appends winner history.
    """
    state = TrainingState(status=TrainingStatus.RUNNING)
    episode = RolloutEpisode(
        episode_id=1,
        winner="blue",
        turns=3,
        terminal_reason="winner_declared",
        metrics={},
        records=[],
        event_log_path="events_1.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )

    _on_episode_finished(state, None, episode=episode)

    assert state.episodes_collected == 1
    assert state.episode_winners == ["M"]


def test_collect_rollouts_snapshot_contains_outgoing_messages(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validate that collect rollouts snapshot contains outgoing messages.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        monkeypatch: Monkeypatch used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_config`, `setattr`,
        `collect_selfplay_rollouts` to keep validation, transformation, and state updates
        aligned.
    """
    config = _config(tmp_path)

    def first_legal_direction(legal_hints: dict[str, object]) -> str | None:
        """Validate that first legal direction.
        
        Args:
            legal_hints: Precomputed legal-action hints for the acting team.
        
        Returns:
            Computed value produced by the routine.
        
        Notes:
            Important flow: this routine coordinates `get`, `isinstance`, `upper` to keep
            validation, transformation, and state updates aligned.
        """
        captain_hints = legal_hints.get("captain", {})
        if not isinstance(captain_hints, dict):
            return None
        actions = captain_hints.get("actions", [])
        if not isinstance(actions, list):
            return None
        for action in actions:
            if not isinstance(action, dict) or action.get("action_type") != "move":
                continue
            payload = action.get("payload", {})
            if not isinstance(payload, dict):
                continue
            direction = payload.get("direction")
            if isinstance(direction, str):
                token = direction.upper()
                if token in {"N", "S", "E", "W"}:
                    return token
            if isinstance(direction, list):
                for item in direction:
                    token = str(item).upper()
                    if token in {"N", "S", "E", "W"}:
                        return token
        return None

    def first_charge_system(legal_hints: dict[str, object]) -> str | None:
        """Validate that first charge system.
        
        Args:
            legal_hints: Precomputed legal-action hints for the acting team.
        
        Returns:
            Computed value produced by the routine.
        
        Notes:
            Important flow: this routine coordinates `get`, `isinstance` to keep validation,
            transformation, and state updates aligned.
        """
        hints = legal_hints.get("first_mate", {})
        if not isinstance(hints, dict):
            return None
        actions = hints.get("actions", [])
        if not isinstance(actions, list):
            return None
        for action in actions:
            if not isinstance(action, dict) or action.get("action_type") != "charge_system":
                continue
            payload = action.get("payload", {})
            if not isinstance(payload, dict):
                continue
            system = payload.get("system")
            if isinstance(system, str) and system:
                return system
        return None

    def first_engineer_track(
        legal_hints: dict[str, object],
        direction: str | None,
    ) -> str | None:
        """Validate that first engineer track.
        
        Args:
            legal_hints: Precomputed legal-action hints for the acting team.
            direction: Cardinal direction used for movement or panel selection.
        
        Returns:
            Computed value produced by the routine.
        
        Notes:
            Important flow: this routine coordinates `get`, `isinstance`, `str` to keep
            validation, transformation, and state updates aligned.
        """
        if not direction:
            return None
        hints = legal_hints.get("engineer", {})
        if not isinstance(hints, dict):
            return None
        available = hints.get("available_tracks_by_direction", {})
        if not isinstance(available, dict):
            return None
        tracks = available.get(direction)
        if not isinstance(tracks, list) or not tracks:
            return None
        return str(tracks[0]) if tracks[0] is not None else None

    def patched_propose(self: RoleAgent, observation: RoleObservation) -> RoleProposal:
        """Validate that patched propose.
        
        Args:
            observation: Role-specific observation payload for decision making.
        
        Returns:
            Computed value produced by the routine.
        
        Notes:
            Important flow: this routine coordinates `RoleProposal`, `first_legal_direction`,
            `first_charge_system` to keep validation, transformation, and state updates aligned.
        """
        legal_hints = observation.legal_hints
        if self.role == Role.CAPTAIN:
            direction = first_legal_direction(legal_hints)
            action = (
                ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={})
                if direction is None
                else ActionSpec(
                    role=Role.CAPTAIN,
                    action_type=ActionType.MOVE,
                    payload={"direction": direction},
                )
            )
            outgoing = [
                Message(
                    to_role=Role.FIRST_MATE,
                    kind="intent",
                    content="charge torpedo soon",
                )
            ]
            return RoleProposal(
                role=self.role,
                action=action,
                outgoing_messages=outgoing,
                raw_text="{}",
            )

        if self.role == Role.FIRST_MATE:
            system = first_charge_system(legal_hints)
            action = (
                ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={})
                if system is None
                else ActionSpec(
                    role=Role.FIRST_MATE,
                    action_type=ActionType.CHARGE_SYSTEM,
                    payload={"system": system},
                )
            )
            return RoleProposal(
                role=self.role,
                action=action,
                outgoing_messages=[
                    Message(
                        to_role=Role.CAPTAIN,
                        kind="status",
                        content="charging",
                    )
                ],
                raw_text="{}",
            )

        if self.role == Role.ENGINEER:
            direction = first_legal_direction(legal_hints)
            track = first_engineer_track(legal_hints, direction)
            action = (
                ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={})
                if track is None
                else ActionSpec(
                    role=Role.ENGINEER,
                    action_type=ActionType.MARK_BREAKDOWN,
                    payload={"track": track},
                )
            )
            return RoleProposal(
                role=self.role,
                action=action,
                outgoing_messages=[
                    Message(
                        to_role=Role.CAPTAIN,
                        kind="engineer_hint",
                        content="auto-repair path available",
                    )
                ],
                raw_text="{}",
            )

        return RoleProposal(
            role=self.role,
            action=ActionSpec(
                role=Role.RADIO_OPERATOR,
                action_type=ActionType.TRACK_ENEMY,
                payload={},
            ),
            outgoing_messages=[
                Message(
                    to_role=Role.CAPTAIN,
                    kind="radio_hint",
                    content="tracking hypothesis",
                )
            ],
            raw_text="{}",
        )

    monkeypatch.setattr(RoleAgent, "propose", patched_propose)

    snapshots: list[dict[str, object]] = []
    collect_selfplay_rollouts(
        config=config,
        model=str(config.rl.base_model),
        episodes=1,
        max_turns=1,
        output_dir=tmp_path / "rollout",
        on_turn_snapshot=lambda payload: snapshots.append(payload),
    )

    history_snapshots = [snapshot for snapshot in snapshots if snapshot.get("history")]
    assert history_snapshots
    history = history_snapshots[-1]["history"]
    assert isinstance(history, list) and history
    turn_event = history[-1]
    assert isinstance(turn_event, dict)
    proposals = turn_event.get("proposals")
    assert isinstance(proposals, list) and proposals
    captain_proposal = next(
        proposal
        for proposal in proposals
        if isinstance(proposal, dict) and proposal.get("role") == "captain"
    )
    outgoing = captain_proposal.get("outgoing_messages")
    assert isinstance(outgoing, list) and outgoing
    first = outgoing[0]
    assert isinstance(first, dict)
    assert first.get("to_role") == "first_mate"


def test_normalize_num_generations_matches_batch_divisibility() -> None:
    """Validate that normalize num generations matches batch divisibility.
    """
    assert _normalize_num_generations(requested=4, generation_batch_size=1) == 1
    assert _normalize_num_generations(requested=4, generation_batch_size=8) == 4
    assert _normalize_num_generations(requested=6, generation_batch_size=8) == 4


class _FakeTorchModule:
    """Represent fake torch module.
    
    Attributes:
        bfloat16: Bfloat16 used by this routine.
        float16: Float16 used by this routine.
        float32: Float32 used by this routine.
        cuda: Cuda used by this routine.
    """
    bfloat16 = object()
    float16 = object()
    float32 = object()
    cuda = None


class _FakeTokenizer:
    """Represent fake tokenizer.
    """
    def save_pretrained(self, path: str) -> None:
        """Validate that save pretrained.
        
        Args:
            path: Filesystem path for reading or writing artifacts.
        """
        output_dir = Path(path)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "tokenizer.json").write_text("{}", encoding="utf-8")


class _FakeGRPOConfig:
    """Store configuration for fake grpo.
    """
    def __init__(
        self,
        output_dir: str,
        learning_rate: float,
        max_steps: int,
        per_device_train_batch_size: int,
        gradient_accumulation_steps: int,
        num_generations: int,
        max_prompt_length: int,
        max_completion_length: int,
        temperature: float,
        top_p: float,
        logging_steps: int,
        save_strategy: str,
        report_to: list[object],
        bf16: bool,
        fp16: bool,
        gradient_checkpointing: bool,
    ) -> None:
        """Initialize a _FakeGRPOConfig instance.
        
        Args:
            output_dir: Output dir used by this routine.
            learning_rate: Learning rate used by this routine.
            max_steps: Max steps used by this routine.
            per_device_train_batch_size: Per device train batch size used by this routine.
            gradient_accumulation_steps: Gradient accumulation steps used by this routine.
            num_generations: Num generations used by this routine.
            max_prompt_length: Max prompt length used by this routine.
            max_completion_length: Max completion length used by this routine.
            temperature: Temperature used by this routine.
            top_p: Top p used by this routine.
            logging_steps: Logging steps used by this routine.
            save_strategy: Save strategy used by this routine.
            report_to: Collection of report to values.
            bf16: Bf16 used by this routine.
            fp16: Fp16 used by this routine.
            gradient_checkpointing: Gradient checkpointing used by this routine.
        
        Notes:
            Important flow: this routine performs a multi-step state and validation sequence.
        """
        self.output_dir = output_dir
        self.learning_rate = learning_rate
        self.max_steps = max_steps
        self.per_device_train_batch_size = per_device_train_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_generations = num_generations
        self.max_prompt_length = max_prompt_length
        self.max_completion_length = max_completion_length
        self.temperature = temperature
        self.top_p = top_p
        self.logging_steps = logging_steps
        self.save_strategy = save_strategy
        self.report_to = report_to
        self.bf16 = bf16
        self.fp16 = fp16
        self.gradient_checkpointing = gradient_checkpointing


class _FakeGRPOTrainer:
    """Represent fake grpo trainer.
    
    This class concentrates behavior that is reused by multiple callers and keeps related state
    transitions in one place.
    
    Attributes:
        init_records: Collection of init records values.
        train_calls: Train calls used by this routine.
        fail_first_train: Fail first train used by this routine.
    """
    init_records: list[dict[str, int]] = []
    train_calls: int = 0
    fail_first_train: bool = False

    @classmethod
    def reset(cls) -> None:
        """Validate that reset.
        """
        cls.init_records = []
        cls.train_calls = 0
        cls.fail_first_train = False

    def __init__(
        self,
        model: str,
        args: _FakeGRPOConfig,
        train_dataset: list[dict[str, object]],
        reward_funcs: list[object],
        reward_func: object,
        peft_config: object,
        model_init_kwargs: dict[str, object],
        tokenizer: object,
        processing_class: object,
        callbacks: list[object] | None = None,
    ) -> None:
        """Initialize a _FakeGRPOTrainer instance.
        
        Args:
            model: Model identifier to use for inference.
            args: Args used by this routine.
            train_dataset: Collection of train dataset values.
            reward_funcs: Collection of reward funcs values.
            reward_func: Reward func used by this routine.
            peft_config: Peft config used by this routine.
            model_init_kwargs: Mapping that provides model init kwargs data.
            tokenizer: Tokenizer instance used for dataset preparation.
            processing_class: Processing class used by this routine.
            callbacks: Collection of callbacks values.
        """
        del model, train_dataset, peft_config, model_init_kwargs, tokenizer, processing_class, callbacks
        # Mirrors TRL expectation that reward callables expose __name__.
        assert reward_funcs
        assert hasattr(reward_funcs[0], "__name__")
        assert reward_func is reward_funcs[0]
        type(self).init_records.append(
            {
                "num_generations": args.num_generations,
                "max_prompt_length": args.max_prompt_length,
                "max_completion_length": args.max_completion_length,
                "per_device_train_batch_size": args.per_device_train_batch_size,
            }
        )
        self.model = self

    def train(self) -> None:
        """Validate that train.
        
        Raises:
            RuntimeError: If the routine cannot produce a valid outcome.
        """
        type(self).train_calls += 1
        if type(self).fail_first_train and type(self).train_calls == 1:
            raise RuntimeError("CUDA error: out of memory")

    def save_pretrained(self, path: str) -> None:
        """Validate that save pretrained.
        
        Args:
            path: Filesystem path for reading or writing artifacts.
        """
        output_dir = Path(path)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "adapter.safetensors").write_text("stub", encoding="utf-8")


def test_run_grpo_stage_executes_with_named_reward_callable(tmp_path: Path) -> None:
    """Validate that run grpo stage executes with named reward callable.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    
    Notes:
        Important flow: this routine coordinates `_config`, `TrainingState`, `reset` to keep
        validation, transformation, and state updates aligned.
    """
    config = _config(tmp_path)
    config.rl.grpo.steps = 3
    config.rl.grpo.group_size = 4
    config.rl.grpo.generation_max_tokens = 96
    output_dir = tmp_path / "grpo_work"
    adapter_dir = tmp_path / "grpo_adapter"
    training_state = TrainingState(status=TrainingStatus.RUNNING)
    _FakeGRPOTrainer.reset()
    trl_module = SimpleNamespace(
        GRPOConfig=_FakeGRPOConfig,
        GRPOTrainer=_FakeGRPOTrainer,
    )

    notes = _run_grpo_stage(
        trl_module=trl_module,
        transformers_module=SimpleNamespace(),
        base_model="stub-base-model",
        tokenizer=_FakeTokenizer(),
        lora_config=object(),
        grpo_dataset=[{"prompt": "p"}],
        output_dir=output_dir,
        adapter_dir=adapter_dir,
        config=config,
        reward_function=_ReferenceRewardFunction(),
        stop_callback=None,
        torch_module=_FakeTorchModule,
        torch_dtype=_FakeTorchModule.bfloat16,
        training_state=training_state,
        progress_callback=None,
    )

    assert any("GRPO stage complete (configured" in note for note in notes)
    assert (adapter_dir / "adapter.safetensors").exists()
    assert (adapter_dir / "tokenizer.json").exists()
    assert _FakeGRPOTrainer.init_records
    # With generation batch size 2 in configured preset, num_generations
    # must be normalized from 4 to 2.
    assert _FakeGRPOTrainer.init_records[0]["num_generations"] == 2
    assert _FakeGRPOTrainer.init_records[0]["per_device_train_batch_size"] == 2
    assert training_state.stage == "grpo"
    assert "configured" in (training_state.stage_message or "")


def test_run_grpo_stage_retries_after_oom_then_succeeds(tmp_path: Path) -> None:
    """Validate that run grpo stage retries after oom then succeeds.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    
    Notes:
        Important flow: this routine coordinates `_config`, `TrainingState`, `reset` to keep
        validation, transformation, and state updates aligned.
    """
    config = _config(tmp_path)
    config.rl.grpo.steps = 2
    config.rl.grpo.group_size = 4
    output_dir = tmp_path / "grpo_work_oom"
    adapter_dir = tmp_path / "grpo_adapter_oom"
    training_state = TrainingState(status=TrainingStatus.RUNNING)
    _FakeGRPOTrainer.reset()
    _FakeGRPOTrainer.fail_first_train = True
    trl_module = SimpleNamespace(
        GRPOConfig=_FakeGRPOConfig,
        GRPOTrainer=_FakeGRPOTrainer,
    )

    notes = _run_grpo_stage(
        trl_module=trl_module,
        transformers_module=SimpleNamespace(),
        base_model="stub-base-model",
        tokenizer=_FakeTokenizer(),
        lora_config=object(),
        grpo_dataset=[{"prompt": "p"}],
        output_dir=output_dir,
        adapter_dir=adapter_dir,
        config=config,
        reward_function=_ReferenceRewardFunction(),
        stop_callback=None,
        torch_module=_FakeTorchModule,
        torch_dtype=_FakeTorchModule.bfloat16,
        training_state=training_state,
        progress_callback=None,
    )

    assert any("GRPO OOM detected. Retrying with lower-memory preset" in note for note in notes)
    assert any("GRPO stage complete (low_memory_retry" in note for note in notes)
    assert len(_FakeGRPOTrainer.init_records) >= 2
    assert _FakeGRPOTrainer.init_records[0]["per_device_train_batch_size"] == 2
    assert _FakeGRPOTrainer.init_records[1]["per_device_train_batch_size"] == 1


def test_train_shared_lora_post_grpo_writes_eval_manifest_and_report(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validate that train shared lora post grpo writes eval manifest and report.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        monkeypatch: Monkeypatch used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_config`, `RolloutEpisode`, `setattr` to keep
        validation, transformation, and state updates aligned.
    """
    config = _config(tmp_path)
    config.rl.rollout.episodes_per_iteration = 1
    config.rl.rollout.eval_episodes = 6
    config.rl.success_win_rate_delta = 0.10

    episode = RolloutEpisode(
        episode_id=1,
        winner="blue",
        turns=7,
        terminal_reason="winner_declared",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[_record(team_id="blue", role="captain")],
        event_log_path="events_1.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )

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
        del config, model, episodes, max_turns, output_dir, stop_event, episode_plan_factory, on_turn_snapshot
        if on_episode_finished is not None:
            on_episode_finished(episode)
        return [episode]

    def fake_run_grpo_backend_if_available(
        *,
        config,
        adapter_dir,
        merged_dir,
        dataset_path,
        stop_event,
        state,
        progress_callback,
        total_updates,
    ):
        """Validate that fake run grpo backend if available.
        
        Args:
            config: Runtime configuration object.
            adapter_dir: Adapter dir used by this routine.
            merged_dir: Merged dir used by this routine.
            dataset_path: Dataset path used by this routine.
            stop_event: Stop event used by this routine.
            state: Mutable state object passed through the workflow.
            progress_callback: Progress callback used by this routine.
            total_updates: Total updates used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del config, dataset_path, stop_event, state, progress_callback, total_updates
        adapter_dir.mkdir(parents=True, exist_ok=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter.safetensors").write_text("stub", encoding="utf-8")
        (merged_dir / "config.json").write_text("{}", encoding="utf-8")
        return ["fake_grpo_complete"]

    eval_call: dict[str, object] = {}

    def fake_evaluate_baseline_vs_candidate(
        *,
        config,
        baseline_model,
        candidate_model,
        episodes,
        output_dir,
    ):
        """Validate that fake evaluate baseline vs candidate.
        
        Args:
            config: Runtime configuration object.
            baseline_model: Baseline model used by this routine.
            candidate_model: Candidate model used by this routine.
            episodes: Episodes used by this routine.
            output_dir: Output dir used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del config, output_dir
        eval_call["baseline_model"] = baseline_model
        eval_call["candidate_model"] = candidate_model
        eval_call["episodes"] = episodes
        return {
            "episodes": episodes,
            "baseline_model": baseline_model,
            "candidate_model": candidate_model,
            "baseline_win_rate": 0.40,
            "candidate_win_rate": 0.58,
            "delta_win_rate": 0.18,
        }

    monkeypatch.setattr(
        trainer_module,
        "collect_selfplay_rollouts",
        fake_collect_selfplay_rollouts,
    )
    monkeypatch.setattr(
        trainer_module,
        "_run_grpo_backend_if_available",
        fake_run_grpo_backend_if_available,
    )
    monkeypatch.setattr(
        trainer_module,
        "evaluate_baseline_vs_candidate",
        fake_evaluate_baseline_vs_candidate,
    )

    progress_stages: list[str] = []

    def on_progress(state: TrainingState) -> None:
        """Validate that on progress.
        
        Args:
            state: Mutable state object passed through the workflow.
        """
        progress_stages.append(state.stage)

    result = train_shared_lora(config=config, progress_callback=on_progress)
    manifest = read_manifest(Path(result.manifest_path))
    report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))

    assert Path(result.manifest_path).exists()
    assert Path(result.report_path).exists()
    assert eval_call["candidate_model"] == str(Path(config.rl.merged_model_dir))
    assert int(eval_call["episodes"]) == config.rl.rollout.eval_episodes
    assert manifest.eval_metrics["passes_gate"] is True
    assert manifest.eval_metrics["delta_win_rate"] == 0.18
    assert report["gate"]["passes"] is True
    assert report["manifest_path"] == result.manifest_path
    assert result.best_win_rate == 0.58
    assert "eval" in progress_stages
    assert "finalize" in progress_stages


def test_train_shared_lora_post_grpo_eval_error_finalizes_with_fallback_metrics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validate that train shared lora post grpo eval error finalizes with fallback metrics.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        monkeypatch: Monkeypatch used by this routine.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `_config`, `RolloutEpisode`, `setattr` to keep
        validation, transformation, and state updates aligned.
    """
    config = _config(tmp_path)
    config.rl.rollout.episodes_per_iteration = 1

    episode = RolloutEpisode(
        episode_id=2,
        winner="blue",
        turns=9,
        terminal_reason="winner_declared",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[_record(team_id="blue", role="captain")],
        event_log_path="events_2.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )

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
        del config, model, episodes, max_turns, output_dir, stop_event, episode_plan_factory, on_turn_snapshot
        if on_episode_finished is not None:
            on_episode_finished(episode)
        return [episode]

    def fake_run_grpo_backend_if_available(
        *,
        config,
        adapter_dir,
        merged_dir,
        dataset_path,
        stop_event,
        state,
        progress_callback,
        total_updates,
    ):
        """Validate that fake run grpo backend if available.
        
        Args:
            config: Runtime configuration object.
            adapter_dir: Adapter dir used by this routine.
            merged_dir: Merged dir used by this routine.
            dataset_path: Dataset path used by this routine.
            stop_event: Stop event used by this routine.
            state: Mutable state object passed through the workflow.
            progress_callback: Progress callback used by this routine.
            total_updates: Total updates used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del config, dataset_path, stop_event, state, progress_callback, total_updates
        adapter_dir.mkdir(parents=True, exist_ok=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter.safetensors").write_text("stub", encoding="utf-8")
        (merged_dir / "config.json").write_text("{}", encoding="utf-8")
        return ["fake_grpo_complete"]

    def fake_evaluate_baseline_vs_candidate(**kwargs):
        """Validate that fake evaluate baseline vs candidate.
        
        Args:
            **kwargs: Additional keyword arguments passed through to the implementation.
        
        Raises:
            RuntimeError: If the routine cannot produce a valid outcome.
        """
        del kwargs
        raise RuntimeError("eval exploded")

    monkeypatch.setattr(
        trainer_module,
        "collect_selfplay_rollouts",
        fake_collect_selfplay_rollouts,
    )
    monkeypatch.setattr(
        trainer_module,
        "_run_grpo_backend_if_available",
        fake_run_grpo_backend_if_available,
    )
    monkeypatch.setattr(
        trainer_module,
        "evaluate_baseline_vs_candidate",
        fake_evaluate_baseline_vs_candidate,
    )

    result = train_shared_lora(config=config)
    manifest = read_manifest(Path(result.manifest_path))
    report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))

    assert manifest.eval_metrics["passes_gate"] is False
    assert manifest.eval_metrics["delta_win_rate"] == 0.0
    assert manifest.eval_metrics["error"] == "eval exploded"
    assert report["gate"]["passes"] is False
    assert any(
        ("Evaluation skipped due runtime error." in note)
        or ("Periodic evaluation error:" in note)
        for note in report["training_notes"]
    )


def test_train_shared_lora_iterative_chunks_collect_and_update(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validate that train shared lora iterative chunks collect and update.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        monkeypatch: Monkeypatch used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_config`, `RolloutEpisode`, `setattr` to keep
        validation, transformation, and state updates aligned.
    """
    config = _config(tmp_path)
    config.rl.rollout.episodes_per_iteration = 1
    config.rl.rollout.eval_every_steps = 16
    config.rl.grpo.steps = 40

    episode = RolloutEpisode(
        episode_id=3,
        winner="blue",
        turns=5,
        terminal_reason="winner_declared",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[_record(team_id="blue", role="captain")],
        event_log_path="events_3.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )

    collect_models: list[str] = []
    backend_calls: list[tuple[str, int]] = []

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
        del config, episodes, max_turns, output_dir, stop_event, episode_plan_factory, on_turn_snapshot
        collect_models.append(str(model))
        if on_episode_finished is not None:
            on_episode_finished(episode)
        return [episode]

    def fake_run_grpo_backend_if_available(
        *,
        config,
        adapter_dir,
        merged_dir,
        dataset_path,
        stop_event,
        state,
        progress_callback,
        total_updates,
    ):
        """Validate that fake run grpo backend if available.
        
        Args:
            config: Runtime configuration object.
            adapter_dir: Adapter dir used by this routine.
            merged_dir: Merged dir used by this routine.
            dataset_path: Dataset path used by this routine.
            stop_event: Stop event used by this routine.
            state: Mutable state object passed through the workflow.
            progress_callback: Progress callback used by this routine.
            total_updates: Total updates used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del dataset_path, stop_event, state, progress_callback, total_updates
        backend_calls.append((str(config.rl.base_model), int(config.rl.grpo.steps)))
        adapter_dir.mkdir(parents=True, exist_ok=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter.safetensors").write_text("stub", encoding="utf-8")
        (merged_dir / "config.json").write_text("{}", encoding="utf-8")
        return [f"iter_steps={config.rl.grpo.steps}"]

    def fake_evaluate_baseline_vs_candidate(**kwargs):
        """Validate that fake evaluate baseline vs candidate.
        
        Args:
            **kwargs: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Computed value produced by the routine.
        """
        del kwargs
        return {
            "episodes": 4,
            "baseline_model": "baseline_model",
            "candidate_model": str(Path(config.rl.merged_model_dir)),
            "baseline_win_rate": 0.1,
            "candidate_win_rate": 0.2,
            "delta_win_rate": 0.1,
        }

    monkeypatch.setattr(
        trainer_module,
        "collect_selfplay_rollouts",
        fake_collect_selfplay_rollouts,
    )
    monkeypatch.setattr(
        trainer_module,
        "_run_grpo_backend_if_available",
        fake_run_grpo_backend_if_available,
    )
    monkeypatch.setattr(
        trainer_module,
        "evaluate_baseline_vs_candidate",
        fake_evaluate_baseline_vs_candidate,
    )

    result = train_shared_lora(config=config)
    report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))

    assert len(collect_models) == 3
    assert collect_models[0] == config.vllm.model
    assert collect_models[1] == config.vllm.model
    assert collect_models[2] == config.vllm.model
    assert [steps for _, steps in backend_calls] == [16, 16, 8]
    assert backend_calls[0][0] == config.vllm.model
    assert backend_calls[1][0] == config.vllm.model
    assert report["iterations"] == 3
    assert report["dataset_examples"] == 3
    log_lines = [
        line
        for line in training_log_path(config).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(log_lines) == 3


def test_train_shared_lora_runtime_lora_switches_next_rollout_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validate that train shared lora runtime lora switches next rollout model.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        monkeypatch: Monkeypatch used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_config`, `RolloutEpisode`, `setattr` to keep
        validation, transformation, and state updates aligned.
    """
    config = _config(tmp_path)
    config.rl.grpo.steps = 2
    config.rl.rollout.eval_every_steps = 1
    config.rl.rollout.episodes_per_iteration = 1
    config.rl.rollout.runtime_lora_enabled = True
    config.rl.rollout.runtime_lora_name = "learner_live"

    episode = RolloutEpisode(
        episode_id=30,
        winner="blue",
        turns=5,
        terminal_reason="winner_declared",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[_record(team_id="blue", role="captain")],
        event_log_path="events_30.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )

    collect_models: list[str] = []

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
        del config, episodes, max_turns, output_dir, stop_event, episode_plan_factory, on_turn_snapshot
        collect_models.append(str(model))
        if on_episode_finished is not None:
            on_episode_finished(episode)
        return [episode]

    def fake_run_grpo_backend_if_available(
        *,
        config,
        adapter_dir,
        merged_dir,
        dataset_path,
        stop_event,
        state,
        progress_callback,
        total_updates,
    ):
        """Validate that fake run grpo backend if available.
        
        Args:
            config: Runtime configuration object.
            adapter_dir: Adapter dir used by this routine.
            merged_dir: Merged dir used by this routine.
            dataset_path: Dataset path used by this routine.
            stop_event: Stop event used by this routine.
            state: Mutable state object passed through the workflow.
            progress_callback: Progress callback used by this routine.
            total_updates: Total updates used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del config, dataset_path, stop_event, state, progress_callback, total_updates
        adapter_dir.mkdir(parents=True, exist_ok=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter.safetensors").write_text("stub", encoding="utf-8")
        (merged_dir / "config.json").write_text("{}", encoding="utf-8")
        return ["fake_grpo_complete"]

    def fake_load_runtime_lora_adapter(**kwargs):
        """Validate that fake load runtime lora adapter.
        
        Args:
            **kwargs: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Computed value produced by the routine.
        """
        del kwargs
        return True, "ok"

    def fake_evaluate_baseline_vs_candidate(**kwargs):
        """Validate that fake evaluate baseline vs candidate.
        
        Args:
            **kwargs: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Computed value produced by the routine.
        """
        del kwargs
        return {
            "episodes": 1,
            "baseline_model": "baseline_model",
            "candidate_model": str(Path(config.rl.merged_model_dir)),
            "baseline_win_rate": 0.1,
            "candidate_win_rate": 0.2,
            "delta_win_rate": 0.1,
        }

    monkeypatch.setattr(
        trainer_module,
        "collect_selfplay_rollouts",
        fake_collect_selfplay_rollouts,
    )
    monkeypatch.setattr(
        trainer_module,
        "_run_grpo_backend_if_available",
        fake_run_grpo_backend_if_available,
    )
    monkeypatch.setattr(
        trainer_module,
        "_load_runtime_lora_adapter",
        fake_load_runtime_lora_adapter,
    )
    monkeypatch.setattr(
        trainer_module,
        "evaluate_baseline_vs_candidate",
        fake_evaluate_baseline_vs_candidate,
    )

    train_shared_lora(config=config)

    assert collect_models[0] == config.vllm.model
    assert collect_models[1] == "learner_live"


def test_train_shared_lora_runtime_lora_failure_raises(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validate that train shared lora runtime lora failure raises.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        monkeypatch: Monkeypatch used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_config`, `RolloutEpisode`, `setattr` to keep
        validation, transformation, and state updates aligned.
    """
    config = _config(tmp_path)
    config.rl.grpo.steps = 1
    config.rl.rollout.eval_every_steps = 1
    config.rl.rollout.episodes_per_iteration = 1
    config.rl.rollout.runtime_lora_enabled = True
    config.rl.rollout.runtime_lora_name = "learner_live"

    episode = RolloutEpisode(
        episode_id=31,
        winner="blue",
        turns=5,
        terminal_reason="winner_declared",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[_record(team_id="blue", role="captain")],
        event_log_path="events_31.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )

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
        del config, model, episodes, max_turns, output_dir, stop_event, episode_plan_factory, on_turn_snapshot
        if on_episode_finished is not None:
            on_episode_finished(episode)
        return [episode]

    def fake_run_grpo_backend_if_available(
        *,
        config,
        adapter_dir,
        merged_dir,
        dataset_path,
        stop_event,
        state,
        progress_callback,
        total_updates,
    ):
        """Validate that fake run grpo backend if available.
        
        Args:
            config: Runtime configuration object.
            adapter_dir: Adapter dir used by this routine.
            merged_dir: Merged dir used by this routine.
            dataset_path: Dataset path used by this routine.
            stop_event: Stop event used by this routine.
            state: Mutable state object passed through the workflow.
            progress_callback: Progress callback used by this routine.
            total_updates: Total updates used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del config, dataset_path, stop_event, state, progress_callback, total_updates
        adapter_dir.mkdir(parents=True, exist_ok=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter.safetensors").write_text("stub", encoding="utf-8")
        (merged_dir / "config.json").write_text("{}", encoding="utf-8")
        return ["fake_grpo_complete"]

    def fake_load_runtime_lora_adapter(**kwargs):
        """Validate that fake load runtime lora adapter.
        
        Args:
            **kwargs: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Computed value produced by the routine.
        """
        del kwargs
        return False, "HTTP 404: not found"

    monkeypatch.setattr(
        trainer_module,
        "collect_selfplay_rollouts",
        fake_collect_selfplay_rollouts,
    )
    monkeypatch.setattr(
        trainer_module,
        "_run_grpo_backend_if_available",
        fake_run_grpo_backend_if_available,
    )
    monkeypatch.setattr(
        trainer_module,
        "_load_runtime_lora_adapter",
        fake_load_runtime_lora_adapter,
    )

    with pytest.raises(RuntimeError, match="Runtime LoRA loading failed"):
        train_shared_lora(config=config)


def test_train_shared_lora_runtime_lora_dev_smoke_two_episodes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validate that train shared lora runtime lora dev smoke two episodes.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        monkeypatch: Monkeypatch used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_config`, `setattr`, `train_shared_lora` to
        keep validation, transformation, and state updates aligned.
    """
    config = _config(tmp_path)
    config.rl.grpo.steps = 2
    config.rl.rollout.eval_every_steps = 1
    config.rl.rollout.episodes_per_iteration = 1
    config.rl.rollout.eval_every_iterations = 1
    config.rl.rollout.eval_episodes = 1
    config.rl.rollout.runtime_lora_enabled = True
    config.rl.rollout.runtime_lora_name = "learner_live"
    config.rl.rollout.runtime_lora_load_inplace = True
    config.rl.rollout.runtime_lora_timeout_s = 15

    collect_models: list[str] = []
    load_calls: list[dict[str, object]] = []
    episode_seq = {"n": 0}

    def _episode(ep_id: int) -> RolloutEpisode:
        """Validate that episode.
        
        Args:
            ep_id: Identifier for the ep entity.
        
        Returns:
            Computed value produced by the routine.
        """
        return RolloutEpisode(
            episode_id=ep_id,
            winner="blue",
            turns=5,
            terminal_reason="winner_declared",
            metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
            records=[_record(team_id="blue", role="captain")],
            event_log_path=f"events_{ep_id}.jsonl",
            learner_team_id="blue",
            opponent_source="baseline",
        )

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
        del config, episodes, max_turns, output_dir, stop_event, episode_plan_factory, on_turn_snapshot
        collect_models.append(str(model))
        episode_seq["n"] += 1
        episode = _episode(episode_seq["n"])
        if on_episode_finished is not None:
            on_episode_finished(episode)
        return [episode]

    def fake_run_grpo_backend_if_available(
        *,
        config,
        adapter_dir,
        merged_dir,
        dataset_path,
        stop_event,
        state,
        progress_callback,
        total_updates,
    ):
        """Validate that fake run grpo backend if available.
        
        Args:
            config: Runtime configuration object.
            adapter_dir: Adapter dir used by this routine.
            merged_dir: Merged dir used by this routine.
            dataset_path: Dataset path used by this routine.
            stop_event: Stop event used by this routine.
            state: Mutable state object passed through the workflow.
            progress_callback: Progress callback used by this routine.
            total_updates: Total updates used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del config, dataset_path, stop_event, state, progress_callback, total_updates
        adapter_dir.mkdir(parents=True, exist_ok=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter.safetensors").write_text("stub", encoding="utf-8")
        (merged_dir / "config.json").write_text("{}", encoding="utf-8")
        return ["fake_grpo_complete"]

    def fake_load_runtime_lora_adapter(
        *,
        config,
        lora_name,
        lora_path,
        load_inplace,
        timeout_s,
    ):
        """Validate that fake load runtime lora adapter.
        
        Args:
            config: Runtime configuration object.
            lora_name: Lora name used by this routine.
            lora_path: Lora path used by this routine.
            load_inplace: Load inplace used by this routine.
            timeout_s: Timeout in seconds before aborting the wait.
        
        Returns:
            Computed value produced by the routine.
        """
        del config
        load_calls.append(
            {
                "lora_name": lora_name,
                "lora_path": str(lora_path),
                "load_inplace": bool(load_inplace),
                "timeout_s": int(timeout_s),
            }
        )
        return True, "ok"

    def fake_evaluate_baseline_vs_candidate(**kwargs):
        """Validate that fake evaluate baseline vs candidate.
        
        Args:
            **kwargs: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Computed value produced by the routine.
        """
        del kwargs
        return {
            "episodes": 1,
            "baseline_model": "baseline_model",
            "candidate_model": "learner_live",
            "baseline_win_rate": 0.1,
            "candidate_win_rate": 0.2,
            "delta_win_rate": 0.1,
        }

    monkeypatch.setattr(
        trainer_module,
        "collect_selfplay_rollouts",
        fake_collect_selfplay_rollouts,
    )
    monkeypatch.setattr(
        trainer_module,
        "_run_grpo_backend_if_available",
        fake_run_grpo_backend_if_available,
    )
    monkeypatch.setattr(
        trainer_module,
        "_load_runtime_lora_adapter",
        fake_load_runtime_lora_adapter,
    )
    monkeypatch.setattr(
        trainer_module,
        "evaluate_baseline_vs_candidate",
        fake_evaluate_baseline_vs_candidate,
    )

    result = train_shared_lora(config=config)
    report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))

    assert report["iterations"] == 2
    assert len(report["bootstrap_episodes"]) == 2
    assert collect_models == [config.vllm.model, "learner_live"]
    assert len(load_calls) == 2
    assert all(call["lora_name"] == "learner_live" for call in load_calls)
    assert all(call["load_inplace"] is True for call in load_calls)
    assert all(int(call["timeout_s"]) == 15 for call in load_calls)


def test_train_shared_lora_periodic_eval_and_early_stop(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validate that train shared lora periodic eval and early stop.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        monkeypatch: Monkeypatch used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_config`, `RolloutEpisode`, `setattr` to keep
        validation, transformation, and state updates aligned.
    """
    config = _config(tmp_path)
    config.rl.rollout.episodes_per_iteration = 1
    config.rl.rollout.eval_every_steps = 1
    config.rl.rollout.eval_every_iterations = 10
    config.rl.rollout.early_stop_patience_evals = 1
    config.rl.grpo.steps = 25

    episode = RolloutEpisode(
        episode_id=4,
        winner="blue",
        turns=6,
        terminal_reason="winner_declared",
        metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
        records=[_record(team_id="blue", role="captain")],
        event_log_path="events_4.jsonl",
        learner_team_id="blue",
        opponent_source="baseline",
    )

    backend_steps: list[int] = []
    eval_calls: list[int] = []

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
        del config, model, episodes, max_turns, output_dir, stop_event, episode_plan_factory, on_turn_snapshot
        if on_episode_finished is not None:
            on_episode_finished(episode)
        return [episode]

    def fake_run_grpo_backend_if_available(
        *,
        config,
        adapter_dir,
        merged_dir,
        dataset_path,
        stop_event,
        state,
        progress_callback,
        total_updates,
    ):
        """Validate that fake run grpo backend if available.
        
        Args:
            config: Runtime configuration object.
            adapter_dir: Adapter dir used by this routine.
            merged_dir: Merged dir used by this routine.
            dataset_path: Dataset path used by this routine.
            stop_event: Stop event used by this routine.
            state: Mutable state object passed through the workflow.
            progress_callback: Progress callback used by this routine.
            total_updates: Total updates used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del dataset_path, stop_event, state, progress_callback, total_updates
        backend_steps.append(int(config.rl.grpo.steps))
        adapter_dir.mkdir(parents=True, exist_ok=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter.safetensors").write_text("stub", encoding="utf-8")
        (merged_dir / "config.json").write_text("{}", encoding="utf-8")
        return ["fake_grpo_complete"]

    def fake_evaluate_baseline_vs_candidate(
        *,
        config,
        baseline_model,
        candidate_model,
        episodes,
        output_dir,
    ):
        """Validate that fake evaluate baseline vs candidate.
        
        Args:
            config: Runtime configuration object.
            baseline_model: Baseline model used by this routine.
            candidate_model: Candidate model used by this routine.
            episodes: Episodes used by this routine.
            output_dir: Output dir used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del config, baseline_model, candidate_model, output_dir
        eval_calls.append(int(episodes))
        # No improvement across periodic evaluations -> triggers early stop.
        return {
            "episodes": episodes,
            "baseline_model": "baseline",
            "candidate_model": "candidate",
            "baseline_win_rate": 0.3,
            "candidate_win_rate": 0.3,
            "delta_win_rate": 0.0,
        }

    monkeypatch.setattr(
        trainer_module,
        "collect_selfplay_rollouts",
        fake_collect_selfplay_rollouts,
    )
    monkeypatch.setattr(
        trainer_module,
        "_run_grpo_backend_if_available",
        fake_run_grpo_backend_if_available,
    )
    monkeypatch.setattr(
        trainer_module,
        "evaluate_baseline_vs_candidate",
        fake_evaluate_baseline_vs_candidate,
    )

    result = train_shared_lora(config=config)
    report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))

    assert len(backend_steps) == 20
    assert all(step == 1 for step in backend_steps)
    assert len(eval_calls) == 2
    assert eval_calls[0] == config.rl.rollout.eval_episodes
    assert report["iterations"] == 20
    assert len(report["periodic_eval"]) == 2
    assert any(
        "Early stopping triggered" in note for note in report["training_notes"]
    )


def test_snapshot_current_model_to_pool_adapts_cadence_for_short_runs(
    tmp_path: Path,
) -> None:
    """Validate that snapshot current model to pool adapts cadence for short runs.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    config = _config(tmp_path)
    config.rl.opponent_pool.snapshot_every_updates = 500
    merged_model_dir = Path(config.rl.merged_model_dir)
    merged_model_dir.mkdir(parents=True, exist_ok=True)

    notes = _snapshot_current_model_to_pool(
        config=config,
        merged_model_path=merged_model_dir,
        total_updates=64,
    )

    pool_dir = Path(config.rl.artifacts_dir) / "opponent_pool"
    snapshots = sorted([path.name for path in pool_dir.iterdir() if path.is_dir() or path.is_symlink()])
    assert snapshots[-1] == "step_0000064"
    assert any("Adaptive opponent snapshot cadence enabled" in note for note in notes)


def test_opponent_sampler_older_pool_is_recency_biased() -> None:
    """Validate that opponent sampler older pool is recency biased.
    """
    sampler = _OpponentSampler(
        learner_model="learner",
        baseline_model="baseline",
        latest_previous_model=None,
        older_models=["older_1", "older_2", "older_3"],
        latest_weight=0.0,
        older_weight=1.0,
        baseline_weight=0.0,
        seed=13,
    )

    counts = {"older_1": 0, "older_2": 0, "older_3": 0}
    for _ in range(600):
        model, source = sampler._sample_opponent_model()
        assert source == "older"
        counts[model] += 1
    assert counts["older_3"] > counts["older_1"]


def test_opponent_sampler_ignores_local_manifest_model_path(tmp_path: Path) -> None:
    """Validate that opponent sampler ignores local manifest model path.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    previous_merged = tmp_path / "prev_merged"
    previous_merged.mkdir(parents=True, exist_ok=True)
    config = _config(
        tmp_path,
        opponent_pool=RLOpponentPoolConfig(
            latest_weight=1.0,
            older_weight=0.0,
            baseline_weight=0.0,
            snapshot_every_updates=500,
            max_checkpoints=12,
        ),
    )
    manifest = RLArtifactManifest(
        base_model="base",
        adapter_path=str(tmp_path / "adapter"),
        merged_model_path=str(previous_merged),
        algorithm="grpo",
        created_at="2026-02-17T00:00:00+00:00",
        config_hash="abc123",
        git_commit=None,
        eval_metrics={},
        notes=[],
    )
    write_manifest(Path(config.rl.artifacts_dir) / "manifest.json", manifest)

    sampler = _OpponentSampler.build(config=config, learner_model=config.rl.base_model)
    plan = sampler.plan_for_episode(0)
    assert plan.opponent_source == "mirror_fallback"


def test_train_shared_lora_replay_buffer_mixes_previous_examples(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Validate that train shared lora replay buffer mixes previous examples.
    
    Args:
        tmp_path: Filesystem path for tmp path.
        monkeypatch: Monkeypatch used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_config`, `setattr`, `train_shared_lora` to
        keep validation, transformation, and state updates aligned.
    """
    config = _config(tmp_path)
    config.rl.grpo.steps = 2
    config.rl.rollout.eval_every_steps = 1
    config.rl.rollout.episodes_per_iteration = 2
    config.rl.rollout.replay_mix_ratio = 0.5
    config.rl.rollout.replay_buffer_size = 16

    def mk_episode(ep_id: int) -> RolloutEpisode:
        """Validate that mk episode.
        
        Args:
            ep_id: Identifier for the ep entity.
        
        Returns:
            Computed value produced by the routine.
        """
        return RolloutEpisode(
            episode_id=ep_id,
            winner="blue",
            turns=5,
            terminal_reason="winner_declared",
            metrics={"illegal_proposals_by_role": {}, "arbiter_intervention_rate": 0.0},
            records=[_record(team_id="blue", role="captain")],
            event_log_path=f"events_{ep_id}.jsonl",
            learner_team_id="blue",
            opponent_source="baseline",
        )

    call_index = {"n": 0}
    dataset_sizes: list[int] = []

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
        del config, model, episodes, max_turns, output_dir, stop_event, episode_plan_factory, on_turn_snapshot
        call_index["n"] += 1
        episodes_out = [mk_episode(call_index["n"] * 10 + 1), mk_episode(call_index["n"] * 10 + 2)]
        if on_episode_finished is not None:
            for episode in episodes_out:
                on_episode_finished(episode)
        return episodes_out

    def fake_run_grpo_backend_if_available(
        *,
        config,
        adapter_dir,
        merged_dir,
        dataset_path,
        stop_event,
        state,
        progress_callback,
        total_updates,
    ):
        """Validate that fake run grpo backend if available.
        
        Args:
            config: Runtime configuration object.
            adapter_dir: Adapter dir used by this routine.
            merged_dir: Merged dir used by this routine.
            dataset_path: Dataset path used by this routine.
            stop_event: Stop event used by this routine.
            state: Mutable state object passed through the workflow.
            progress_callback: Progress callback used by this routine.
            total_updates: Total updates used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del config, stop_event, state, progress_callback, total_updates
        dataset_sizes.append(
            len(
                [
                    line
                    for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            )
        )
        adapter_dir.mkdir(parents=True, exist_ok=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter.safetensors").write_text("stub", encoding="utf-8")
        (merged_dir / "config.json").write_text("{}", encoding="utf-8")
        return ["fake_grpo_complete"]

    def fake_evaluate_baseline_vs_candidate(**kwargs):
        """Validate that fake evaluate baseline vs candidate.
        
        Args:
            **kwargs: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Computed value produced by the routine.
        """
        del kwargs
        return {
            "episodes": 2,
            "baseline_model": "baseline",
            "candidate_model": "candidate",
            "baseline_win_rate": 0.1,
            "candidate_win_rate": 0.2,
            "delta_win_rate": 0.1,
        }

    monkeypatch.setattr(
        trainer_module,
        "collect_selfplay_rollouts",
        fake_collect_selfplay_rollouts,
    )
    monkeypatch.setattr(
        trainer_module,
        "_run_grpo_backend_if_available",
        fake_run_grpo_backend_if_available,
    )
    monkeypatch.setattr(
        trainer_module,
        "evaluate_baseline_vs_candidate",
        fake_evaluate_baseline_vs_candidate,
    )

    train_shared_lora(config=config)
    assert len(dataset_sizes) == 2
    assert dataset_sizes[0] == 2
    assert dataset_sizes[1] > dataset_sizes[0]

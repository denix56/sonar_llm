"""Test coverage for rl service behavior.
"""

from __future__ import annotations

import time

import pytest

from sonar_llm.cli.config import (
    ExperimentConfig,
    GameConfig,
    LoggingConfig,
    RLConfig,
    RunConfig,
    SamplingConfig,
    VLLMConfig,
)
import sonar_llm.rl.service as service_module
from sonar_llm.rl.schemas import RLArtifactManifest, TrainingResult, TrainingState, TrainingStatus
from sonar_llm.rl.service import RLTrainingService


def _test_config() -> RunConfig:
    """Validate that config.
    
    Returns:
        Computed value produced by the routine.
    """
    return RunConfig(
        vllm=VLLMConfig(base_url="http://127.0.0.1:8000", model="dummy-model"),
        sampling=SamplingConfig(temperature=0.0, max_tokens=64, top_p=1.0, seed=1),
        game=GameConfig(width=8, height=8, islands=[], max_turns=10),
        experiment=ExperimentConfig(episodes=1, seed=7),
        logging=LoggingConfig(output_dir="artifacts"),
        rl=RLConfig(),
    )


def _result(*, manifest_path: str, best_win_rate: float | None) -> TrainingResult:
    """Validate that result.
    
    Args:
        manifest_path: Manifest path used by this routine.
        best_win_rate: Best win rate used by this routine.
    
    Returns:
        Computed value produced by the routine.
    """
    return TrainingResult(
        manifest=RLArtifactManifest(
            base_model="base",
            adapter_path="adapter",
            merged_model_path="merged",
            algorithm="grpo",
            created_at="2026-02-18T00:00:00+00:00",
            config_hash="cfg",
            git_commit=None,
            eval_metrics={},
            notes=[],
        ),
        manifest_path=manifest_path,
        report_path="report.md",
        training_log_path="training.jsonl",
        best_win_rate=best_win_rate,
    )


def _wait_until_stopped(service: RLTrainingService, *, timeout_s: float = 2.0) -> None:
    """Validate that wait until stopped.
    
    Args:
        service: Background service coordinating RL training.
        timeout_s: Timeout in seconds before aborting the wait.
    """
    deadline = time.monotonic() + timeout_s
    while service.is_running() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not service.is_running()


def test_training_service_success_path_updates_snapshot(monkeypatch) -> None:
    """Validate that training service success path updates snapshot.
    
    Args:
        monkeypatch: Monkeypatch used by this routine.
    
    Notes:
        Important flow: this routine coordinates `setattr`, `RLTrainingService`, `start` to keep
        validation, transformation, and state updates aligned.
    """
    emitted: list[dict[str, object]] = []

    def fake_train_shared_lora(
        *,
        config,
        stop_event,
        progress_callback,
        rollout_snapshot_callback,
    ):
        """Validate that fake train shared lora.
        
        Args:
            config: Runtime configuration object.
            stop_event: Stop event used by this routine.
            progress_callback: Progress callback used by this routine.
            rollout_snapshot_callback: Rollout snapshot callback used by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        del config, stop_event
        progress_callback(
            TrainingState(
                status=TrainingStatus.RUNNING,
                step=2,
                max_steps=5,
                stage="collect",
                stage_step=1,
                stage_max_steps=2,
                episodes_collected=1,
            )
        )
        rollout_snapshot_callback({"status": "running", "turn_index": 1})
        return _result(manifest_path="artifacts/rl/manifest.json", best_win_rate=0.61)

    monkeypatch.setattr(service_module, "train_shared_lora", fake_train_shared_lora)
    service = RLTrainingService(config=_test_config())

    started, reason = service.start(rollout_snapshot_callback=emitted.append)
    assert (started, reason) == (True, "started")
    _wait_until_stopped(service)

    snapshot = service.snapshot()
    assert snapshot["status"] == "finished"
    assert snapshot["artifact_path"] == "artifacts/rl/manifest.json"
    assert snapshot["best_win_rate"] == pytest.approx(0.61)
    assert snapshot["last_result"]["manifest_path"] == "artifacts/rl/manifest.json"
    assert emitted == [{"status": "running", "turn_index": 1}]


def test_training_service_start_reentry_and_stop_cancel(monkeypatch) -> None:
    """Validate that training service start reentry and stop cancel.
    
    Args:
        monkeypatch: Monkeypatch used by this routine.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `setattr`, `RLTrainingService`, `start` to keep
        validation, transformation, and state updates aligned.
    """
    def fake_train_shared_lora(
        *,
        config,
        stop_event,
        progress_callback,
        rollout_snapshot_callback,
    ):
        """Validate that fake train shared lora.
        
        Args:
            config: Runtime configuration object.
            stop_event: Stop event used by this routine.
            progress_callback: Progress callback used by this routine.
            rollout_snapshot_callback: Rollout snapshot callback used by this routine.
        
        Raises:
            RuntimeError: If the routine cannot produce a valid outcome.
        """
        del config, progress_callback, rollout_snapshot_callback
        stop_event.wait(timeout=1.0)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(service_module, "train_shared_lora", fake_train_shared_lora)
    service = RLTrainingService(config=_test_config())

    started, reason = service.start()
    assert (started, reason) == (True, "started")
    assert service.start() == (False, "already_running")

    stopped = service.stop(wait_s=1.0)
    assert stopped is True
    _wait_until_stopped(service)

    snapshot = service.snapshot()
    assert snapshot["status"] == "cancelled"
    assert snapshot["error"] == "Training cancelled by request."
    assert "last_result" not in snapshot


def test_training_service_marks_error_on_exception(monkeypatch) -> None:
    """Validate that training service marks error on exception.
    
    Args:
        monkeypatch: Monkeypatch used by this routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    
    Notes:
        Important flow: this routine coordinates `setattr`, `RLTrainingService`, `start` to keep
        validation, transformation, and state updates aligned.
    """
    def fake_train_shared_lora(
        *,
        config,
        stop_event,
        progress_callback,
        rollout_snapshot_callback,
    ):
        """Validate that fake train shared lora.
        
        Args:
            config: Runtime configuration object.
            stop_event: Stop event used by this routine.
            progress_callback: Progress callback used by this routine.
            rollout_snapshot_callback: Rollout snapshot callback used by this routine.
        
        Raises:
            ValueError: If provided values are malformed or out of the accepted range.
        """
        del config, stop_event, progress_callback, rollout_snapshot_callback
        raise ValueError("boom")

    monkeypatch.setattr(service_module, "train_shared_lora", fake_train_shared_lora)
    service = RLTrainingService(config=_test_config())

    started, reason = service.start()
    assert (started, reason) == (True, "started")
    _wait_until_stopped(service)

    snapshot = service.snapshot()
    assert snapshot["status"] == "error"
    assert snapshot["error"] == "boom"
    assert "last_result" not in snapshot
    assert service.stop() is False

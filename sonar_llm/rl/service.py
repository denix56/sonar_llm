"""Application logic for sonar_llm.rl.service.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

from sonar_llm.cli.config import RunConfig
from sonar_llm.rl.schemas import TrainingResult, TrainingState, TrainingStatus
from sonar_llm.rl.trainer import train_shared_lora


class RLTrainingService:
    """Manage rl training lifecycle behavior.
    
    This class concentrates behavior that is reused by multiple callers and keeps related state
    transitions in one place.
    """
    def __init__(self, *, config: RunConfig) -> None:
        """Initialize a RLTrainingService instance.
        
        Args:
            config: Runtime configuration object.
        """
        self._config = config
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._state = TrainingState()
        self._last_result: TrainingResult | None = None
        self._rollout_snapshot_callback: Callable[[dict[str, Any]], None] | None = None

    def start(
        self,
        *,
        rollout_snapshot_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[bool, str]:
        """Start the requested result.
        
        Args:
            rollout_snapshot_callback: Mapping that provides rollout snapshot callback data.
        
        Returns:
            True when the condition holds; otherwise False.
        """
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return False, "already_running"
            self._stop_event = threading.Event()
            self._state = TrainingState(status=TrainingStatus.RUNNING)
            self._last_result = None
            self._rollout_snapshot_callback = rollout_snapshot_callback
            self._worker = threading.Thread(
                target=self._run_training,
                daemon=True,
                name="rl-training",
            )
            self._worker.start()
            return True, "started"

    def stop(self, *, wait_s: float = 0.0) -> bool:
        """Stop the requested result.
        
        Args:
            wait_s: Wait s used by this routine.
        
        Returns:
            True when the condition holds; otherwise False.
        
        Notes:
            Important flow: this routine coordinates `join`, `is_alive`, `set` to keep
            validation, transformation, and state updates aligned.
        """
        with self._lock:
            worker = self._worker
            running = worker is not None and worker.is_alive()
            if running:
                self._stop_event.set()
                self._state.status = TrainingStatus.CANCELLED
                self._state.error = "Training cancelled by request."
                self._state.touch()
            else:
                self._rollout_snapshot_callback = None
        if running and wait_s > 0 and worker is not None:
            worker.join(timeout=wait_s)
        return running

    def is_running(self) -> bool:
        """Return whether running.
        
        Returns:
            True when the condition holds; otherwise False.
        """
        with self._lock:
            return self._worker is not None and self._worker.is_alive()

    def snapshot(self) -> dict[str, Any]:
        """Snapshot the requested result.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        with self._lock:
            payload = self._state.to_dict()
            if self._last_result is not None:
                payload["last_result"] = self._last_result.to_dict()
            return payload

    def _run_training(self) -> None:
        """Run training.
        
        Notes:
            Important flow: this routine coordinates `train_shared_lora`, `touch`, `is_set` to
            keep validation, transformation, and state updates aligned.
        """
        try:
            result = train_shared_lora(
                config=self._config,
                stop_event=self._stop_event,
                progress_callback=self._on_progress,
                rollout_snapshot_callback=self._on_rollout_snapshot,
            )
            with self._lock:
                self._last_result = result
                self._state.status = TrainingStatus.FINISHED
                self._state.artifact_path = result.manifest_path
                self._state.best_win_rate = result.best_win_rate
                self._state.error = None
                self._state.touch()
                self._rollout_snapshot_callback = None
        except Exception as exc:  # pragma: no cover - defensive path
            with self._lock:
                if self._stop_event.is_set():
                    self._state.status = TrainingStatus.CANCELLED
                    self._state.error = "Training cancelled by request."
                else:
                    self._state.status = TrainingStatus.ERROR
                    self._state.error = str(exc)
                self._state.touch()
                self._rollout_snapshot_callback = None

    def _on_progress(self, state: TrainingState) -> None:
        """Handle on progress.
        
        Args:
            state: Mutable state object passed through the workflow.
        """
        with self._lock:
            self._state = TrainingState(
                status=state.status,
                step=state.step,
                max_steps=state.max_steps,
                stage=state.stage,
                stage_step=state.stage_step,
                stage_max_steps=state.stage_max_steps,
                stage_message=state.stage_message,
                episodes_collected=state.episodes_collected,
                loss=state.loss,
                best_win_rate=state.best_win_rate,
                episode_winners=list(state.episode_winners),
                artifact_path=state.artifact_path,
                error=state.error,
                updated_at=state.updated_at,
            )

    def _on_rollout_snapshot(self, payload: dict[str, Any]) -> None:
        """Handle on rollout snapshot.
        
        Args:
            payload: Structured payload consumed by this routine.
        """
        callback: Callable[[dict[str, Any]], None] | None
        with self._lock:
            callback = self._rollout_snapshot_callback
        if callback is None:
            return
        callback(payload)

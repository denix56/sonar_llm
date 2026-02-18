"""Application logic for sonar_llm.rl.schemas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any


class ExperimentMode(str, Enum):
    """Represent experiment mode.
    """
    NO_RL = "no_rl"
    TRAIN_RL = "train_rl"
    RUN_TRAINED = "run_trained"

    @classmethod
    def parse(cls, raw: str | None, *, fallback: "ExperimentMode" = NO_RL) -> "ExperimentMode":
        """Parse the requested result.
        
        Args:
            raw: Raw input value that must be normalized.
            fallback: Fallback value used when primary parsing fails.
        
        Returns:
            Computed value produced by the routine.
        
        Notes:
            Important flow: this routine coordinates `lower`, `strip` to keep validation,
            transformation, and state updates aligned.
        """
        if raw is None:
            return fallback
        normalized = raw.strip().lower()
        for mode in cls:
            if mode.value == normalized:
                return mode
        return fallback

    @property
    def label(self) -> str:
        """Handle label.
        
        Returns:
            Computed value produced by the routine.
        """
        return {
            ExperimentMode.NO_RL: "No RL",
            ExperimentMode.TRAIN_RL: "Train RL",
            ExperimentMode.RUN_TRAINED: "Run Trained",
        }[self]


class JobType(str, Enum):
    """Represent job type.
    """
    NONE = "none"
    MATCH = "match"
    TRAINING = "training"


class TrainingStatus(str, Enum):
    """Represent training status.
    """
    IDLE = "idle"
    RUNNING = "running"
    FINISHED = "finished"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class TrainingState:
    """Represent state for training.
    
    Attributes:
        status: Status used by this routine.
        step: Step used by this routine.
        max_steps: Max steps used by this routine.
        stage: Stage used by this routine.
        stage_step: Stage step used by this routine.
        stage_max_steps: Stage max steps used by this routine.
        stage_message: Stage message used by this routine.
        episodes_collected: Episodes collected used by this routine.
        loss: Loss used by this routine.
        best_win_rate: Best win rate used by this routine.
    """
    status: TrainingStatus = TrainingStatus.IDLE
    step: int = 0
    max_steps: int = 0
    stage: str = "idle"
    stage_step: int = 0
    stage_max_steps: int = 0
    stage_message: str | None = None
    episodes_collected: int = 0
    loss: float | None = None
    best_win_rate: float | None = None
    episode_winners: list[str] = field(default_factory=list)
    artifact_path: str | None = None
    error: str | None = None
    updated_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    def touch(self) -> None:
        """Handle touch.
        """
        self.updated_at = datetime.now(UTC).isoformat(timespec="seconds")

    def to_dict(self) -> dict[str, Any]:
        """Handle to dict.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        payload = asdict(self)
        payload["status"] = self.status.value
        return payload


@dataclass
class RLArtifactManifest:
    """Represent rl artifact manifest.
    
    Attributes:
        base_model: Base model used by this routine.
        adapter_path: Adapter path used by this routine.
        merged_model_path: Merged model path used by this routine.
        algorithm: Algorithm used by this routine.
        created_at: Created at used by this routine.
        config_hash: Config hash used by this routine.
        git_commit: Git commit used by this routine.
        eval_metrics: Mapping that provides eval metrics data.
        notes: Collection of notes values.
    """
    base_model: str
    adapter_path: str
    merged_model_path: str
    algorithm: str
    created_at: str
    config_hash: str
    git_commit: str | None = None
    eval_metrics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Handle to dict.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RLArtifactManifest":
        """Handle from dict.
        
        Args:
            payload: Structured payload consumed by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        return cls(
            base_model=str(payload.get("base_model", "")),
            adapter_path=str(payload.get("adapter_path", "")),
            merged_model_path=str(payload.get("merged_model_path", "")),
            algorithm=str(payload.get("algorithm", "grpo")),
            created_at=str(payload.get("created_at", "")),
            config_hash=str(payload.get("config_hash", "")),
            git_commit=(
                str(payload["git_commit"])
                if payload.get("git_commit") is not None
                else None
            ),
            eval_metrics=dict(payload.get("eval_metrics", {})),
            notes=[str(note) for note in payload.get("notes", [])],
        )


@dataclass
class TrainingResult:
    """Capture training outcome data.
    
    Attributes:
        manifest: Artifact manifest to serialize or validate.
        manifest_path: Manifest path used by this routine.
        report_path: Report path used by this routine.
        training_log_path: Training log path used by this routine.
        best_win_rate: Best win rate used by this routine.
    """
    manifest: RLArtifactManifest
    manifest_path: str
    report_path: str
    training_log_path: str
    best_win_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Handle to dict.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return {
            "manifest": self.manifest.to_dict(),
            "manifest_path": self.manifest_path,
            "report_path": self.report_path,
            "training_log_path": self.training_log_path,
            "best_win_rate": self.best_win_rate,
        }

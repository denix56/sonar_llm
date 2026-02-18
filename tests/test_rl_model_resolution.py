"""Test coverage for rl model resolution behavior.
"""

from __future__ import annotations

from pathlib import Path

from sonar_llm.cli.config import (
    ExperimentConfig,
    GameConfig,
    LoggingConfig,
    RLConfig,
    RunConfig,
    SamplingConfig,
    VLLMConfig,
)
from sonar_llm.rl.artifacts import write_manifest
from sonar_llm.rl.model_resolution import resolve_run_trained_model
from sonar_llm.rl.schemas import RLArtifactManifest


class _FakeClient:
    """Client wrapper for fake.
    """
    def __init__(self, *, served_models: list[str], probe_ok_for: set[str] | None = None) -> None:
        """Initialize a _FakeClient instance.
        
        Args:
            served_models: Collection of served models values.
            probe_ok_for: Probe ok for used by this routine.
        """
        self._served_models = served_models
        self._probe_ok_for = probe_ok_for or set()

    def list_models(self) -> list[str]:
        """Validate that list models.
        
        Returns:
            Ordered collection produced by this routine.
        """
        return list(self._served_models)

    def chat(self, *, model: str, **_: object) -> str:
        """Validate that chat.
        
        Args:
            model: Model identifier to use for inference.
            **_: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Computed value produced by the routine.
        
        Raises:
            RuntimeError: If the routine cannot produce a valid outcome.
        """
        if model in self._probe_ok_for:
            return "ok"
        raise RuntimeError("model not available")


def _config(tmp_path: Path) -> RunConfig:
    """Validate that config.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    
    Returns:
        Computed value produced by the routine.
    """
    rl = RLConfig(
        artifacts_dir=str(tmp_path / "artifacts" / "rl"),
        trained_adapter_dir=str(tmp_path / "artifacts" / "rl" / "adapter"),
        merged_model_dir=str(tmp_path / "artifacts" / "rl" / "merged_model"),
    )
    return RunConfig(
        vllm=VLLMConfig(base_url="http://127.0.0.1:8000", model="baseline-model"),
        sampling=SamplingConfig(seed=11),
        game=GameConfig(),
        experiment=ExperimentConfig(seed=7),
        logging=LoggingConfig(output_dir=str(tmp_path / "artifacts")),
        rl=rl,
    )


def test_resolve_run_trained_model_matches_absolute_served_model(tmp_path, monkeypatch) -> None:
    """Validate that resolve run trained model matches absolute served model.
    
    Args:
        tmp_path: Tmp path used by this routine.
        monkeypatch: Monkeypatch used by this routine.
    """
    monkeypatch.chdir(tmp_path)
    config = _config(tmp_path)
    merged_dir = tmp_path / "artifacts" / "rl" / "merged_model"
    merged_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(
        tmp_path / "artifacts" / "rl" / "manifest.json",
        RLArtifactManifest(
            base_model="base",
            adapter_path="artifacts/rl/adapter",
            merged_model_path="artifacts/rl/merged_model",
            algorithm="grpo",
            created_at="2026-02-18T00:00:00+00:00",
            config_hash="cfg",
            git_commit=None,
            eval_metrics={},
            notes=[],
        ),
    )

    client = _FakeClient(served_models=[str(merged_dir.resolve())])
    model_name, error = resolve_run_trained_model(config=config, client=client, sampling_seed=7)

    assert error is None
    assert model_name == str(merged_dir.resolve())


def test_resolve_run_trained_model_returns_not_served_when_unreachable(tmp_path, monkeypatch) -> None:
    """Validate that resolve run trained model returns not served when unreachable.
    
    Args:
        tmp_path: Tmp path used by this routine.
        monkeypatch: Monkeypatch used by this routine.
    """
    monkeypatch.chdir(tmp_path)
    config = _config(tmp_path)
    (tmp_path / "artifacts" / "rl" / "merged_model").mkdir(parents=True, exist_ok=True)
    write_manifest(
        tmp_path / "artifacts" / "rl" / "manifest.json",
        RLArtifactManifest(
            base_model="base",
            adapter_path="artifacts/rl/adapter",
            merged_model_path="artifacts/rl/merged_model",
            algorithm="grpo",
            created_at="2026-02-18T00:00:00+00:00",
            config_hash="cfg",
            git_commit=None,
            eval_metrics={},
            notes=[],
        ),
    )

    client = _FakeClient(served_models=["baseline-model"], probe_ok_for=set())
    model_name, error = resolve_run_trained_model(config=config, client=client, sampling_seed=7)

    assert model_name == ""
    assert error == "trained_model_not_served"


def test_resolve_run_trained_model_uses_probe_when_model_catalog_unavailable(tmp_path, monkeypatch) -> None:
    """Validate that resolve run trained model uses probe when model catalog unavailable.
    
    Args:
        tmp_path: Tmp path used by this routine.
        monkeypatch: Monkeypatch used by this routine.
    """
    monkeypatch.chdir(tmp_path)
    config = _config(tmp_path)
    (tmp_path / "artifacts" / "rl" / "merged_model").mkdir(parents=True, exist_ok=True)
    write_manifest(
        tmp_path / "artifacts" / "rl" / "manifest.json",
        RLArtifactManifest(
            base_model="base",
            adapter_path="artifacts/rl/adapter",
            merged_model_path="artifacts/rl/merged_model",
            algorithm="grpo",
            created_at="2026-02-18T00:00:00+00:00",
            config_hash="cfg",
            git_commit=None,
            eval_metrics={},
            notes=[],
        ),
    )

    client = _FakeClient(served_models=[], probe_ok_for={"artifacts/rl/merged_model"})
    model_name, error = resolve_run_trained_model(config=config, client=client, sampling_seed=7)

    assert error is None
    assert model_name == "artifacts/rl/merged_model"

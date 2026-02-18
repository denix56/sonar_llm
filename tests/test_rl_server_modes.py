"""Test coverage for rl server modes behavior.
"""

from __future__ import annotations

import copy
from typing import Any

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
from sonar_llm.rl.artifacts import write_manifest
from sonar_llm.rl.schemas import RLArtifactManifest, ExperimentMode
from sonar_llm.server import LiveMatchService, create_app


class _FakeTrainingService:
    """Manage fake training lifecycle behavior.
    
    This class concentrates behavior that is reused by multiple callers and keeps related state
    transitions in one place.
    """
    def __init__(self) -> None:
        """Initialize a _FakeTrainingService instance.
        """
        self._running = False
        self._rollout_snapshot_callback = None
        self._state = {
            "status": "idle",
            "step": 0,
            "max_steps": 20,
            "episodes_collected": 0,
            "loss": None,
            "best_win_rate": None,
            "episode_winners": [],
            "artifact_path": None,
            "error": None,
        }

    def start(
        self,
        *,
        rollout_snapshot_callback=None,
    ) -> tuple[bool, str]:
        """Validate that start.
        
        Args:
            rollout_snapshot_callback: Rollout snapshot callback used by this routine.
        
        Returns:
            True when the condition holds; otherwise False.
        """
        if self._running:
            return False, "already_running"
        self._running = True
        self._state["status"] = "running"
        self._rollout_snapshot_callback = rollout_snapshot_callback
        return True, "started"

    def stop(self, *, wait_s: float = 0.0) -> bool:
        """Validate that stop.
        
        Args:
            wait_s: Wait s used by this routine.
        
        Returns:
            True when the condition holds; otherwise False.
        """
        del wait_s
        was_running = self._running
        self._running = False
        self._state["status"] = "cancelled"
        self._rollout_snapshot_callback = None
        return was_running

    def is_running(self) -> bool:
        """Validate that is running.
        
        Returns:
            True when the condition holds; otherwise False.
        """
        return self._running

    def snapshot(self) -> dict[str, Any]:
        """Validate that snapshot.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return dict(self._state)

    def emit_rollout_snapshot(self, payload: dict[str, Any]) -> None:
        """Validate that emit rollout snapshot.
        
        Args:
            payload: Structured payload consumed by this routine.
        """
        callback = self._rollout_snapshot_callback
        if callback is None:
            return
        callback(copy.deepcopy(payload))


def _test_config() -> RunConfig:
    """Validate that config.
    
    Returns:
        Computed value produced by the routine.
    """
    return RunConfig(
        vllm=VLLMConfig(base_url="http://127.0.0.1:8000", model="dummy-model"),
        sampling=SamplingConfig(temperature=0.0, max_tokens=128, top_p=1.0, seed=3),
        game=GameConfig(width=8, height=8, islands=[], max_turns=10),
        experiment=ExperimentConfig(episodes=1, seed=5),
        logging=LoggingConfig(output_dir="artifacts"),
        rl=RLConfig(),
    )


@pytest.fixture()
def client():
    """Validate that client.
    
    Yields:
        Values yielded incrementally by this generator.
    """
    try:
        from fastapi.testclient import TestClient
    except ImportError as exc:
        pytest.skip(f"FastAPI TestClient unavailable: {exc}")
    service = LiveMatchService(config=_test_config(), turn_delay_s=0.0, history_size=64)
    fake_training = _FakeTrainingService()
    service._training = fake_training  # type: ignore[assignment]
    app = create_app(service)
    with TestClient(app) as test_client:
        yield test_client, service, fake_training


def test_experiment_start_rejects_invalid_mode(client) -> None:
    """Validate that experiment start rejects invalid mode.
    
    Args:
        client: Client used by this routine.
    """
    test_client, _, _ = client
    response = test_client.post("/api/experiment/start", json={"mode": "bad_mode"})
    assert response.status_code == 422
    payload = response.json()
    assert payload["started"] is False
    assert payload["reason"] == "invalid_mode"


def test_experiment_start_rejects_invalid_run_profile(client) -> None:
    """Validate that experiment start rejects invalid run profile.
    
    Args:
        client: Client used by this routine.
    """
    test_client, _, _ = client
    response = test_client.post(
        "/api/experiment/start",
        json={"mode": "run_trained", "run_profile": "bad_profile"},
    )
    assert response.status_code == 422
    payload = response.json()
    assert payload["started"] is False
    assert payload["reason"] == "invalid_run_profile"


def test_experiment_start_train_mode_sets_training_state(client) -> None:
    """Validate that experiment start train mode sets training state.
    
    Args:
        client: Client used by this routine.
    
    Notes:
        Important flow: this routine coordinates `post`, `json`, `get` to keep validation,
        transformation, and state updates aligned.
    """
    test_client, _, fake_training = client
    response = test_client.post("/api/experiment/start", json={"mode": "train_rl"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["started"] is True
    assert payload["mode"] == "train_rl"
    assert payload["job_type"] == "training"
    assert payload["match_id"] is None

    state = test_client.get("/api/spectator/state").json()
    assert state["mode"] == "train_rl"
    assert state["job_type"] == "training"
    assert state["training_state"]["status"] == "running"

    fake_training._running = False
    fake_training._state["status"] = "finished"
    settled = test_client.get("/api/spectator/state").json()
    assert settled["job_type"] == "none"
    assert settled["terminal_reason"] == "training_finished"


def test_experiment_start_run_trained_requires_manifest(client) -> None:
    """Validate that experiment start run trained requires manifest.
    
    Args:
        client: Client used by this routine.
    """
    test_client, _, _ = client
    response = test_client.post("/api/experiment/start", json={"mode": "run_trained"})
    assert response.status_code == 409
    payload = response.json()
    assert payload["started"] is False
    assert payload["reason"] == "trained_model_missing"


def test_run_trained_model_resolution_rejects_unserved_manifest_model(tmp_path) -> None:
    """Validate that run trained model resolution rejects unserved manifest model.
    
    Args:
        tmp_path: Tmp path used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_test_config`, `str`, `LiveMatchService` to
        keep validation, transformation, and state updates aligned.
    """
    config = _test_config()
    config.rl.artifacts_dir = str(tmp_path / "artifacts" / "rl")
    service = LiveMatchService(config=config, turn_delay_s=0.0, history_size=64)

    manifest = RLArtifactManifest(
        base_model="base",
        adapter_path=str(tmp_path / "adapter"),
        merged_model_path="artifacts/rl/merged_model",
        algorithm="grpo",
        created_at="2026-02-18T00:00:00+00:00",
        config_hash="cfg",
        git_commit=None,
        eval_metrics={},
        notes=[],
    )
    write_manifest(tmp_path / "artifacts" / "rl" / "manifest.json", manifest)
    (tmp_path / "artifacts" / "rl" / "merged_model").mkdir(parents=True, exist_ok=True)

    service._trained_client.list_models = lambda: ["baseline-model"]  # type: ignore[method-assign]
    service._trained_client.chat = lambda **_: (_ for _ in ()).throw(RuntimeError("404"))  # type: ignore[method-assign]

    team_plan, error = service._team_plan_for_mode(
        mode=ExperimentMode.RUN_TRAINED,
        run_profile="mirror_self_play",
        match_id=1,
    )
    assert team_plan == {}
    assert error == "trained_model_not_served"


def test_run_trained_vs_no_rl_assigns_one_team_to_baseline(tmp_path) -> None:
    """Validate that run trained vs no rl assigns one team to baseline.
    
    Args:
        tmp_path: Tmp path used by this routine.
    
    Notes:
        Important flow: this routine coordinates `_test_config`, `str`, `LiveMatchService` to
        keep validation, transformation, and state updates aligned.
    """
    config = _test_config()
    config.rl.artifacts_dir = str(tmp_path / "artifacts" / "rl")
    service = LiveMatchService(config=config, turn_delay_s=0.0, history_size=64)

    manifest = RLArtifactManifest(
        base_model="base",
        adapter_path=str(tmp_path / "adapter"),
        merged_model_path="trained-model-id",
        algorithm="grpo",
        created_at="2026-02-18T00:00:00+00:00",
        config_hash="cfg",
        git_commit=None,
        eval_metrics={},
        notes=[],
    )
    write_manifest(tmp_path / "artifacts" / "rl" / "manifest.json", manifest)

    service._trained_client.list_models = lambda: ["dummy-model", "trained-model-id"]  # type: ignore[method-assign]
    team_plan, error = service._team_plan_for_mode(
        mode=ExperimentMode.RUN_TRAINED,
        run_profile="trained_vs_no_rl",
        match_id=1,
    )
    team_models = team_plan["model_by_team"]
    team_routes = team_plan["model_route_by_team"]

    assert error is None
    assert set(team_models.keys()) == {"blue", "red"}
    assert sorted(team_models.values()) == ["dummy-model", "trained-model-id"]
    assert sorted(team_routes.values()) == ["baseline", "trained"]


def test_run_trained_uses_trained_endpoint_explicit_model(tmp_path) -> None:
    """Validate that run trained uses trained endpoint explicit model.
    
    Args:
        tmp_path: Tmp path used by this routine.
    """
    config = _test_config()
    config.vllm = VLLMConfig(
        base_url="http://127.0.0.1:8000",
        model="dummy-model",
        trained_base_url="http://127.0.0.1:8001",
        trained_model="trained-model-id",
    )
    config.rl.artifacts_dir = str(tmp_path / "artifacts" / "rl")
    service = LiveMatchService(config=config, turn_delay_s=0.0, history_size=64)

    service._trained_client.list_models = lambda: ["trained-model-id"]  # type: ignore[method-assign]
    team_plan, error = service._team_plan_for_mode(
        mode=ExperimentMode.RUN_TRAINED,
        run_profile="mirror_self_play",
        match_id=1,
    )
    assert error is None
    assert team_plan["model_by_team"] == {
        "blue": "trained-model-id",
        "red": "trained-model-id",
    }
    assert team_plan["model_route_by_team"] == {
        "blue": "trained",
        "red": "trained",
    }


def test_training_mode_accepts_live_rollout_snapshots(client) -> None:
    """Validate that training mode accepts live rollout snapshots.
    
    Args:
        client: Client used by this routine.
    
    Notes:
        Important flow: this routine coordinates `post`, `emit_rollout_snapshot`, `json` to keep
        validation, transformation, and state updates aligned.
    """
    test_client, _, fake_training = client
    response = test_client.post("/api/experiment/start", json={"mode": "train_rl"})
    assert response.status_code == 200

    fake_training.emit_rollout_snapshot(
        {
            "status": "running",
            "match_id": None,
            "turn_index": 5,
            "active_team_id": "red",
            "winner": None,
            "terminal_reason": None,
            "max_turns": 120,
            "board_state": {
                "turn_index": 5,
                "active_team_id": "red",
                "team_boat_names": {"blue": "Blue Learner", "red": "Red Opponent"},
                "teams": {
                    "blue": {"boat_name": "Blue Learner", "health": 4},
                    "red": {"boat_name": "Red Opponent", "health": 4},
                },
            },
            "cards": {"blue": {"captain": {"role": "captain"}}},
            "last_turn": {"turn_index": 4, "team_id": "red"},
            "history": [{"turn_index": 4, "team_id": "red"}],
        }
    )

    state = test_client.get("/api/spectator/state").json()
    assert state["job_type"] == "training"
    assert state["turn_index"] == 5
    assert state["active_team_id"] == "red"
    assert state["cards"]["blue"]["captain"]["role"] == "captain"
    assert state["history"][0]["team_id"] == "red"

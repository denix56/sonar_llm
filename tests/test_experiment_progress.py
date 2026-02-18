"""Test coverage for experiment progress behavior.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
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
from sonar_llm.game.engine import ROLES, TEAM_IDS
from sonar_llm.server import LiveMatchService, create_app
from sonar_llm.types import ActionSpec, ActionType, Role, RoleObservation, RoleProposal


def _first_legal_direction(legal_hints: dict[str, Any]) -> str | None:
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
            candidate = direction.upper()
            if candidate in {"N", "S", "E", "W"}:
                return candidate
        if isinstance(direction, list):
            for item in direction:
                candidate = str(item).upper()
                if candidate in {"N", "S", "E", "W"}:
                    return candidate
    return None


def _first_charge_system(legal_hints: dict[str, Any]) -> str | None:
    """Validate that first charge system.
    
    Args:
        legal_hints: Precomputed legal-action hints for the acting team.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `get`, `isinstance` to keep validation,
        transformation, and state updates aligned.
    """
    first_mate_hints = legal_hints.get("first_mate", {})
    actions = first_mate_hints.get("actions", [])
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


def _first_engineer_track(
    legal_hints: dict[str, Any],
    direction: str,
) -> str | None:
    """Validate that first engineer track.
    
    Args:
        legal_hints: Precomputed legal-action hints for the acting team.
        direction: Cardinal direction used for movement or panel selection.
    
    Returns:
        Computed value produced by the routine.
    """
    engineer_hints = legal_hints.get("engineer", {})
    available = engineer_hints.get("available_tracks_by_direction", {})
    if not isinstance(available, dict):
        return None
    tracks = available.get(direction)
    if not isinstance(tracks, list) or not tracks:
        return None
    track = tracks[0]
    return str(track) if track is not None else None


@dataclass
class _DeterministicAgent:
    """Represent deterministic agent.
    
    Attributes:
        role: Role identifier used to select prompts or routing behavior.
    """
    role: Role

    def propose(self, observation: RoleObservation) -> RoleProposal:
        """Validate that propose.
        
        Args:
            observation: Role-specific observation payload for decision making.
        
        Returns:
            Computed value produced by the routine.
        
        Notes:
            Important flow: this routine coordinates `ActionSpec`, `RoleProposal`,
            `_first_legal_direction` to keep validation, transformation, and state updates
            aligned.
        """
        legal_hints = observation.legal_hints
        if self.role == Role.CAPTAIN:
            direction = _first_legal_direction(legal_hints)
            if direction is None:
                action = ActionSpec(
                    role=Role.CAPTAIN,
                    action_type=ActionType.SURFACE,
                    payload={},
                )
            else:
                action = ActionSpec(
                    role=Role.CAPTAIN,
                    action_type=ActionType.MOVE,
                    payload={"direction": direction},
                )
            return RoleProposal(
                role=self.role,
                action=action,
                outgoing_messages=[],
                raw_text="{}",
            )

        if self.role == Role.ENGINEER:
            direction = _first_legal_direction(legal_hints)
            if direction is None:
                action = ActionSpec(
                    role=Role.ENGINEER,
                    action_type=ActionType.NOOP,
                    payload={},
                )
            else:
                track = _first_engineer_track(legal_hints, direction)
                if track is None:
                    action = ActionSpec(
                        role=Role.ENGINEER,
                        action_type=ActionType.NOOP,
                        payload={},
                    )
                else:
                    action = ActionSpec(
                        role=Role.ENGINEER,
                        action_type=ActionType.MARK_BREAKDOWN,
                        payload={"track": track},
                    )
            return RoleProposal(
                role=self.role,
                action=action,
                outgoing_messages=[],
                raw_text="{}",
            )

        if self.role == Role.FIRST_MATE:
            system = _first_charge_system(legal_hints)
            if system is None:
                action = ActionSpec(
                    role=Role.FIRST_MATE,
                    action_type=ActionType.NOOP,
                    payload={},
                )
            else:
                action = ActionSpec(
                    role=Role.FIRST_MATE,
                    action_type=ActionType.CHARGE_SYSTEM,
                    payload={"system": system},
                )
            return RoleProposal(
                role=self.role,
                action=action,
                outgoing_messages=[],
                raw_text="{}",
            )

        action = ActionSpec(
            role=Role.RADIO_OPERATOR,
            action_type=ActionType.TRACK_ENEMY,
            payload={},
        )
        return RoleProposal(
            role=self.role,
            action=action,
            outgoing_messages=[],
            raw_text="{}",
        )

    def resolve_conflicts(self, **kwargs: object) -> list[ActionSpec]:
        """Validate that resolve conflicts.
        
        Args:
            **kwargs: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Ordered collection produced by this routine.
        """
        legal_hints = kwargs.get("legal_hints")
        if not isinstance(legal_hints, dict):
            return [ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={})]

        direction = _first_legal_direction(legal_hints)
        captain_action = (
            ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={})
            if direction is None
            else ActionSpec(
                role=Role.CAPTAIN,
                action_type=ActionType.MOVE,
                payload={"direction": direction},
            )
        )

        track = _first_engineer_track(legal_hints, direction) if direction else None
        engineer_action = (
            ActionSpec(role=Role.ENGINEER, action_type=ActionType.NOOP, payload={})
            if track is None
            else ActionSpec(
                role=Role.ENGINEER,
                action_type=ActionType.MARK_BREAKDOWN,
                payload={"track": track},
            )
        )

        charge_system = _first_charge_system(legal_hints)
        first_mate_action = (
            ActionSpec(role=Role.FIRST_MATE, action_type=ActionType.NOOP, payload={})
            if charge_system is None
            else ActionSpec(
                role=Role.FIRST_MATE,
                action_type=ActionType.CHARGE_SYSTEM,
                payload={"system": charge_system},
            )
        )

        return [
            captain_action,
            first_mate_action,
            engineer_action,
            ActionSpec(
                role=Role.RADIO_OPERATOR,
                action_type=ActionType.TRACK_ENEMY,
                payload={},
            ),
        ]


class _DeterministicLiveMatchService(LiveMatchService):
    """Manage deterministic live match lifecycle behavior.
    """
    def _build_team_agents(
        self,
        *,
        team_models: dict[str, str],
        team_routes: dict[str, str],
    ) -> dict[str, dict[Role, _DeterministicAgent]]:
        """Validate that build team agents.
        
        Args:
            team_models: Mapping from team IDs to resolved model identifiers.
            team_routes: Mapping that provides team routes data.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        del team_models, team_routes
        return {
            team_id: {role: _DeterministicAgent(role=role) for role in ROLES}
            for team_id in TEAM_IDS
        }

    def _generate_team_boat_names(self, *, match_id: int) -> dict[str, str]:
        """Validate that generate team boat names.
        
        Args:
            match_id: Identifier for the live match.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return {
            "blue": f"Blue Test Boat {match_id}",
            "red": f"Red Test Boat {match_id}",
        }


def _test_config() -> RunConfig:
    """Validate that config.
    
    Returns:
        Computed value produced by the routine.
    """
    return RunConfig(
        vllm=VLLMConfig(base_url="http://localhost:8000", model="dummy"),
        sampling=SamplingConfig(temperature=0.0, max_tokens=128, top_p=1.0, seed=0),
        game=GameConfig(width=8, height=8, islands=[], max_turns=18),
        experiment=ExperimentConfig(episodes=1, seed=9),
        logging=LoggingConfig(output_dir="artifacts"),
        rl=RLConfig(),
    )


def test_live_experiment_progress_and_role_responsibilities() -> None:
    """Validate that live experiment progress and role responsibilities.
    
    Notes:
        Important flow: this routine coordinates `_DeterministicLiveMatchService`,
        `start_match`, `get` to keep validation, transformation, and state updates aligned.
    """
    service = _DeterministicLiveMatchService(
        config=_test_config(),
        turn_delay_s=0.0,
        history_size=256,
    )
    try:
        started, reason, _ = service.start_match()
        assert started, reason

        deadline = time.monotonic() + 10.0
        snapshot: dict[str, Any] = {}
        while time.monotonic() < deadline:
            snapshot = service.snapshot()
            status = str(snapshot.get("status", ""))
            if status in {"finished", "error"}:
                break
            time.sleep(0.02)
        else:
            pytest.fail(f"Experiment did not finish within timeout: {snapshot}")

        if snapshot.get("status") == "error":
            pytest.fail(f"Experiment crashed: {snapshot.get('error')}")

        assert snapshot.get("status") == "finished"
        assert int(snapshot.get("turn_index", 0)) > 0
        team_boat_names = snapshot.get("board_state", {}).get("team_boat_names", {})
        assert team_boat_names.get("blue") == "Blue Test Boat 1"
        assert team_boat_names.get("red") == "Red Test Boat 1"

        history = snapshot.get("history")
        assert isinstance(history, list) and history

        role_actions: dict[str, dict[str, set[str]]] = {
            team_id: {
                role.value: set() for role in ROLES
            }
            for team_id in TEAM_IDS
        }
        move_events_by_team: dict[str, int] = {team_id: 0 for team_id in TEAM_IDS}

        for turn in history:
            if not isinstance(turn, dict):
                continue
            team_id = str(turn.get("team_id"))
            decision = turn.get("decision", {})
            if not isinstance(decision, dict):
                continue

            assert decision.get("resolution_source") == "direct"

            actions = decision.get("actions", [])
            if isinstance(actions, list):
                for action in actions:
                    if not isinstance(action, dict):
                        continue
                    role = str(action.get("role"))
                    action_type = str(action.get("action_type"))
                    if team_id in role_actions and role in role_actions[team_id]:
                        role_actions[team_id][role].add(action_type)

            outcome_events = turn.get("outcome_events", [])
            if isinstance(outcome_events, list):
                if any(
                    isinstance(event, dict) and event.get("type") == "move"
                    for event in outcome_events
                ):
                    move_events_by_team[team_id] = move_events_by_team.get(team_id, 0) + 1

        for team_id in TEAM_IDS:
            assert role_actions[team_id][Role.CAPTAIN.value] & {"move", "surface"}
            assert "charge_system" in role_actions[team_id][Role.FIRST_MATE.value]
            assert "mark_breakdown" in role_actions[team_id][Role.ENGINEER.value]
            assert "track_enemy" in role_actions[team_id][Role.RADIO_OPERATOR.value]
            assert move_events_by_team[team_id] > 0
    finally:
        service.stop_match(wait_s=2.0)


def test_experiment_start_api_runs_and_progresses() -> None:
    """Validate that experiment start api runs and progresses.
    
    Notes:
        Important flow: this routine coordinates `_DeterministicLiveMatchService`, `create_app`,
        `TestClient` to keep validation, transformation, and state updates aligned.
    """
    try:
        from fastapi.testclient import TestClient
    except ImportError as exc:
        pytest.skip(f"FastAPI TestClient unavailable: {exc}")

    service = _DeterministicLiveMatchService(
        config=_test_config(),
        turn_delay_s=0.0,
        history_size=256,
    )
    app = create_app(service)

    with TestClient(app) as client:
        start_response = client.post("/api/experiment/start")
        assert start_response.status_code == 200, start_response.text
        start_payload = start_response.json()
        assert start_payload.get("started") is True
        assert start_payload.get("mode") == "no_rl"
        assert start_payload.get("job_type") in {"match", "none"}

        deadline = time.monotonic() + 8.0
        saw_progress = False
        final_state: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            response = client.get("/api/experiment/state")
            assert response.status_code == 200, response.text
            state = response.json()
            status = state.get("status")
            if status == "error":
                pytest.fail(f"Experiment crashed via API: {state.get('error')}")
            if int(state.get("turn_index", 0)) > 0:
                saw_progress = True
            if status == "finished":
                final_state = state
                break
            time.sleep(0.02)

        assert saw_progress
        assert final_state is not None
        assert (
            final_state.get("board_state", {})
            .get("team_boat_names", {})
            .get("blue")
            == "Blue Test Boat 1"
        )
        history = final_state.get("history")
        assert isinstance(history, list) and history

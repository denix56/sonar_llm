"""Application logic for sonar_llm.server.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import threading
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from sonar_llm.agents import RoleAgent, VLLMClient
from sonar_llm.agents.vllm_client import SamplingParams
from sonar_llm.cli import RunConfig, load_run_config
from sonar_llm.comms import MessageBus
from sonar_llm.game.engine import ROLES, TEAM_IDS, GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.game.state import ENGINEER_DIRECTIONS
from sonar_llm.game.visibility import build_role_observation
from sonar_llm.orchestrator.arbiter import Arbiter, ArbiterDecision
from sonar_llm.orchestrator.turn_graph import TurnGraphExecutor
from sonar_llm.rl.model_resolution import resolve_run_trained_model
from sonar_llm.rl.schemas import ExperimentMode, JobType
from sonar_llm.rl.service import RLTrainingService
from sonar_llm.types import ActionSpec, Role, RoleProposal


def parse_args() -> argparse.Namespace:
    """Parse args.
    
    Returns:
        Computed value produced by the routine.
    """
    parser = argparse.ArgumentParser(
        description="Run a remote spectator API for Captain Sonar LLM self-play."
    )
    parser.add_argument("--config", required=True, help="Path to YAML run config.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address.")
    parser.add_argument("--port", type=int, default=8787, help="Bind port.")
    parser.add_argument(
        "--turn-delay-ms",
        type=int,
        default=0,
        help="Delay between applied turns to make UI spectating easier.",
    )
    parser.add_argument(
        "--history-size",
        type=int,
        default=250,
        help="How many recent turns to keep in in-memory spectator history.",
    )
    parser.add_argument(
        "--auto-start",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Start a match immediately on boot (enable with --auto-start).",
    )
    return parser.parse_args()


_BOAT_NAME_MAX_CHARS = 28
_BOAT_NAME_RETRIES = 2
_BOAT_NAME_TIMEOUT_S = 8
_RUN_PROFILES: tuple[str, ...] = ("mirror_self_play", "trained_vs_no_rl")
_MODEL_ROUTE_BASELINE = "baseline"
_MODEL_ROUTE_TRAINED = "trained"
_BOAT_NAME_ADJECTIVES: tuple[str, ...] = (
    "Crimson",
    "Azure",
    "Turbo",
    "Disco",
    "Sneaky",
    "Cosmic",
    "Rusty",
    "Quantum",
    "Neon",
    "Wavy",
)
_BOAT_NAME_NOUNS: tuple[str, ...] = (
    "Barracuda",
    "Kraken",
    "Otter",
    "Piranha",
    "Comet",
    "Tuna",
    "Manta",
    "Walrus",
    "Nautilus",
    "Stingray",
)


def _resolve_api_key(api_key_env: str | None) -> str | None:
    """Resolve api key.
    
    Args:
        api_key_env: Name of the environment variable that stores the API key.
    
    Returns:
        Computed value produced by the routine.
    """
    if not api_key_env:
        return None
    return os.getenv(api_key_env, api_key_env)


def _build_vllm_client(
    *,
    base_url: str,
    api_key_env: str | None,
    timeout_s: int = 60,
    enable_tool_calling: bool = False,
) -> VLLMClient:
    """Build vllm client.
    
    Args:
        base_url: Base URL for the model or service endpoint.
        api_key_env: Name of the environment variable that stores the API key.
        timeout_s: Timeout in seconds before aborting the wait.
    
    Returns:
        Computed value produced by the routine.
    """
    return VLLMClient(
        base_url=base_url,
        api_key=_resolve_api_key(api_key_env),
        timeout_s=timeout_s,
        enable_tool_calling=enable_tool_calling,
    )


class LiveMatchService:
    """Coordinate live matches, training jobs, and spectator snapshots.

    This service owns long-lived runtime state, background worker lifecycle, and
    model routing choices used by the HTTP API layer.
    """
    def __init__(
        self,
        *,
        config: RunConfig,
        turn_delay_s: float,
        history_size: int,
    ) -> None:
        """Initialize a LiveMatchService instance.
        
        Args:
            config: Runtime configuration object.
            turn_delay_s: Turn delay s used by this routine.
            history_size: History size used by this routine.
        
        Notes:
            Important flow: this routine coordinates `max`, `_build_vllm_client`,
            `SamplingParams` to keep validation, transformation, and state updates aligned.
        """
        self._config = config
        self._turn_delay_s = max(0.0, turn_delay_s)
        self._history_size = max(10, history_size)

        self._baseline_client = _build_vllm_client(
            base_url=config.vllm.base_url,
            api_key_env=config.vllm.api_key_env,
            enable_tool_calling=config.vllm.enable_tool_calling,
        )
        trained_base_url = config.vllm.trained_base_url or config.vllm.base_url
        trained_api_key_env = config.vllm.trained_api_key_env or config.vllm.api_key_env
        self._trained_client = _build_vllm_client(
            base_url=trained_base_url,
            api_key_env=trained_api_key_env,
            enable_tool_calling=config.vllm.enable_tool_calling,
        )
        self._naming_client = _build_vllm_client(
            base_url=config.vllm.base_url,
            api_key_env=config.vllm.api_key_env,
            timeout_s=_BOAT_NAME_TIMEOUT_S,
            enable_tool_calling=config.vllm.enable_tool_calling,
        )
        self._clients_by_route: dict[str, VLLMClient] = {
            _MODEL_ROUTE_BASELINE: self._baseline_client,
            _MODEL_ROUTE_TRAINED: self._trained_client,
        }
        self._sampling = SamplingParams(
            temperature=config.sampling.temperature,
            max_tokens=config.sampling.max_tokens,
            top_p=config.sampling.top_p,
            seed=config.sampling.seed,
        )
        self._training = RLTrainingService(config=config)
        self._team_boat_names = _fallback_team_boat_names(
            match_id=0,
            seed=self._config.experiment.seed,
        )
        self._mode = ExperimentMode.parse(
            config.rl.mode_default,
            fallback=ExperimentMode.NO_RL,
        )
        self._run_profile = _resolve_run_profile(
            run_profile=config.rl.run_profile_default,
            fallback="mirror_self_play",
        )
        self._job_type = JobType.NONE
        self._active_model = config.vllm.model
        self._active_team_models: dict[str, str] = {
            team_id: config.vllm.model for team_id in TEAM_IDS
        }
        self._active_team_routes: dict[str, str] = {
            team_id: _MODEL_ROUTE_BASELINE for team_id in TEAM_IDS
        }

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._match_id = 0
        self._snapshot: dict[str, Any] = {
            "status": "idle",
            "match_id": None,
            "turn_index": 0,
            "active_team_id": TEAM_IDS[0],
            "winner": None,
            "terminal_reason": None,
            "max_turns": self._config.game.max_turns,
            "mode": self._mode.value,
            "run_profile": self._run_profile,
            "job_type": self._job_type.value,
            "model": self._active_model,
            "model_by_team": dict(self._active_team_models),
            "model_route_by_team": dict(self._active_team_routes),
            "training_state": self._training.snapshot(),
            "board_state": _initial_board_state(self._team_boat_names),
            "cards": {},
            "last_turn": None,
            "history": [],
        }

    def start_match(
        self,
        *,
        mode: str | None = None,
        run_profile: str | None = None,
    ) -> tuple[bool, str, int | None]:
        """Start either a training job or a live self-play match.

        Args:
            mode: Optional experiment mode override for this start request.
            run_profile: Optional model-routing profile for match mode.

        Returns:
            Tuple `(started, reason, match_id)` describing launch result. `match_id`
            is populated only for live matches.

        Notes:
            Important flow: resolve mode/profile, start RL training directly for
            training mode, or build per-team model routes and spawn a match worker
            thread for non-training modes.
        """
        with self._lock:
            if (self._worker is not None and self._worker.is_alive()) or self._training.is_running():
                return False, "already_running", self._match_id

            try:
                resolved_mode = _resolve_mode(
                    mode=mode,
                    fallback=ExperimentMode.parse(
                        self._config.rl.mode_default,
                        fallback=ExperimentMode.NO_RL,
                    ),
                )
                resolved_run_profile = _resolve_run_profile(
                    run_profile=run_profile,
                    fallback=_resolve_run_profile(
                        run_profile=self._config.rl.run_profile_default,
                        fallback="mirror_self_play",
                    ),
                )
            except ValueError as exc:
                return False, str(exc), None
            self._mode = resolved_mode
            self._run_profile = resolved_run_profile

            if resolved_mode == ExperimentMode.TRAIN_RL:
                self._job_type = JobType.TRAINING
                self._snapshot = {
                    "status": "running",
                    "match_id": None,
                    "turn_index": 0,
                    "active_team_id": TEAM_IDS[0],
                    "winner": None,
                    "terminal_reason": None,
                    "max_turns": self._config.game.max_turns,
                    "mode": self._mode.value,
                    "run_profile": self._run_profile,
                    "job_type": self._job_type.value,
                    "model": self._active_model,
                    "model_by_team": dict(self._active_team_models),
                    "model_route_by_team": dict(self._active_team_routes),
                    "training_state": self._training.snapshot(),
                    "board_state": _initial_board_state(self._team_boat_names),
                    "cards": {},
                    "last_turn": None,
                    "history": [],
                }
                started, reason = self._training.start(
                    rollout_snapshot_callback=self._publish_training_rollout_snapshot,
                )
                self._snapshot["training_state"] = self._training.snapshot()
                if not started:
                    self._job_type = JobType.NONE
                    self._snapshot["status"] = "idle"
                    self._snapshot["job_type"] = self._job_type.value
                    return False, reason, self._match_id
                return True, "started", None

            next_match_id = self._match_id + 1
            team_plan, model_error = self._team_plan_for_mode(
                mode=self._mode,
                run_profile=self._run_profile,
                match_id=next_match_id,
            )
            if model_error is not None:
                return False, model_error, None
            team_models = team_plan["model_by_team"]
            team_routes = team_plan["model_route_by_team"]
            self._active_team_models = dict(team_models)
            self._active_team_routes = dict(team_routes)
            self._active_model = _summarize_team_models(team_models)
            self._job_type = JobType.MATCH
            self._match_id = next_match_id
            match_id = next_match_id
            self._stop_event = threading.Event()
            self._team_boat_names = self._generate_team_boat_names(match_id=match_id)
            labeled_names = _display_team_boat_names(
                team_boat_names=self._team_boat_names,
                team_routes=self._active_team_routes,
                mode=self._mode,
                run_profile=self._run_profile,
            )
            self._snapshot = {
                "status": "starting",
                "match_id": match_id,
                "turn_index": 0,
                "active_team_id": TEAM_IDS[0],
                "winner": None,
                "terminal_reason": None,
                "max_turns": self._config.game.max_turns,
                "mode": self._mode.value,
                "run_profile": self._run_profile,
                "job_type": self._job_type.value,
                "model": self._active_model,
                "model_by_team": dict(self._active_team_models),
                "model_route_by_team": dict(self._active_team_routes),
                "training_state": self._training.snapshot(),
                "board_state": _initial_board_state(labeled_names),
                "cards": {},
                "last_turn": None,
                "history": [],
            }

            self._worker = threading.Thread(
                target=self._run_match,
                args=(
                    match_id,
                    dict(self._team_boat_names),
                    dict(self._active_team_models),
                    dict(self._active_team_routes),
                ),
                daemon=True,
                name=f"live-match-{match_id}",
            )
            self._worker.start()
            return True, "started", match_id

    def stop_match(self, *, wait_s: float = 0.0) -> bool:
        """Request stop for the active match or training job.

        Args:
            wait_s: Optional join timeout for the background match worker.

        Returns:
            True when any job was running and a stop request was issued.

        Notes:
            Important flow: signal the match worker event, stop RL training if
            active, update snapshot terminal metadata, and optionally join the
            worker thread for bounded waiting.
        """
        with self._lock:
            worker = self._worker
            match_running = worker is not None and worker.is_alive()
            training_running = self._training.is_running()
            running = match_running or training_running
            if match_running:
                self._stop_event.set()
            if training_running:
                self._training.stop(wait_s=wait_s)
                self._job_type = JobType.NONE
                self._snapshot["status"] = "stopped"
                self._snapshot["terminal_reason"] = "stopped_by_request"
                self._snapshot["job_type"] = self._job_type.value
                self._snapshot["training_state"] = self._training.snapshot()
        if running and wait_s > 0 and worker is not None:
            worker.join(timeout=wait_s)
        return running

    def snapshot(self) -> dict[str, Any]:
        """Return a deep-copied service snapshot suitable for API responses.

        Returns:
            Snapshot payload with status, routing metadata, board state, and
            current training progress.
        """
        with self._lock:
            self._sync_training_state_locked()
            payload = copy.deepcopy(self._snapshot)
            payload["mode"] = self._mode.value
            payload["run_profile"] = self._run_profile
            payload["job_type"] = self._job_type.value
            payload["training_state"] = self._training.snapshot()
            return payload

    def _run_match(
        self,
        match_id: int,
        team_boat_names: dict[str, str],
        team_models: dict[str, str],
        team_routes: dict[str, str],
    ) -> None:
        """Execute the full match loop inside the background worker thread.

        Args:
            match_id: Identifier for the live match.
            team_boat_names: Per-team display names for spectator rendering.
            team_models: Mapping from team IDs to resolved model identifiers.
            team_routes: Mapping from team IDs to model route labels.

        Notes:
            Important flow: build game/agent orchestration objects, publish
            incremental snapshots each turn, stop on worker signal or terminal
            outcome, and persist final status to the shared snapshot.
        """
        try:
            game_map = GameMap.from_config(
                width=self._config.game.width,
                height=self._config.game.height,
                islands=self._config.game.islands,
            )
            engine = GameEngine(
                game_map=game_map,
                seed=self._config.experiment.seed,
                team_ids=TEAM_IDS,
            )
            agents_by_team = self._build_team_agents(
                team_models=team_models,
                team_routes=team_routes,
            )
            bus = MessageBus()
            arbiter = Arbiter()
            turn_executor = TurnGraphExecutor(
                engine=engine,
                agents_by_team=agents_by_team,
                bus=bus,
                arbiter=arbiter,
            )
            history: list[dict[str, Any]] = []

            self._publish_snapshot(
                match_id=match_id,
                status="running",
                engine=engine,
                bus=bus,
                team_boat_names=team_boat_names,
                team_models=team_models,
                team_routes=team_routes,
                history=history,
                last_turn=None,
                terminal_reason=None,
            )

            for _ in range(self._config.game.max_turns):
                if self._stop_event.is_set() or engine.state.winner is not None:
                    break

                turn_state = turn_executor.run_turn()
                team_id = turn_state["team_id"]
                proposals = turn_state["proposals"]
                decision = turn_state["decision"]
                outcome_events = turn_state["outcome_events"]

                turn_event = _turn_event(
                    team_id=team_id,
                    turn_index=engine.state.turn_index - 1,
                    proposals=proposals,
                    decision=decision,
                    outcome=outcome_events,
                    winner=engine.state.winner,
                )
                history.append(turn_event)
                if len(history) > self._history_size:
                    history[:] = history[-self._history_size :]

                self._publish_snapshot(
                    match_id=match_id,
                    status="running",
                    engine=engine,
                    bus=bus,
                    team_boat_names=team_boat_names,
                    team_models=team_models,
                    team_routes=team_routes,
                    history=history,
                    last_turn=turn_event,
                    terminal_reason=None,
                )

                if self._turn_delay_s > 0 and self._stop_event.wait(self._turn_delay_s):
                    break

            terminal_reason = engine.state.terminal_reason
            if self._stop_event.is_set() and engine.state.winner is None and terminal_reason is None:
                terminal_reason = "stopped_by_request"
            if terminal_reason is None:
                terminal_reason = "max_turns_reached" if engine.state.winner is None else "winner_declared"

            final_status = "stopped" if terminal_reason == "stopped_by_request" else "finished"
            self._publish_snapshot(
                match_id=match_id,
                status=final_status,
                engine=engine,
                bus=bus,
                team_boat_names=team_boat_names,
                team_models=team_models,
                team_routes=team_routes,
                history=history,
                last_turn=history[-1] if history else None,
                terminal_reason=terminal_reason,
            )
        except Exception as exc:  # pragma: no cover - defensive path
            self._publish_error(match_id=match_id, exc=exc)

    def _build_team_agents(
        self,
        *,
        team_models: dict[str, str],
        team_routes: dict[str, str],
    ) -> dict[str, dict[Role, RoleAgent]]:
        """Build team agents.
        
        Args:
            team_models: Mapping from team IDs to resolved model identifiers.
            team_routes: Mapping that provides team routes data.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return {
            team_id: {
                role: RoleAgent(
                    team_id=team_id,
                    role=role,
                    model=str(team_models.get(team_id, self._config.vllm.model)),
                    client=self._client_for_route(team_routes.get(team_id)),
                    sampling=self._sampling,
                )
                for role in ROLES
            }
            for team_id in TEAM_IDS
        }

    def _team_plan_for_mode(
        self,
        *,
        mode: ExperimentMode,
        run_profile: str,
        match_id: int,
    ) -> tuple[dict[str, dict[str, str]], str | None]:
        """Handle team plan for mode.
        
        Args:
            mode: Mode used by this routine.
            run_profile: Run profile used by this routine.
            match_id: Identifier for the live match.
        
        Returns:
            Mapping that contains the computed result payload.
        
        Notes:
            Important flow: this routine coordinates `_resolve_explicit_trained_model`,
            `resolve_run_trained_model`, `len` to keep validation, transformation, and state
            updates aligned.
        """
        if mode == ExperimentMode.NO_RL:
            baseline = self._config.vllm.model
            return {
                "model_by_team": {team_id: baseline for team_id in TEAM_IDS},
                "model_route_by_team": {
                    team_id: _MODEL_ROUTE_BASELINE for team_id in TEAM_IDS
                },
            }, None
        if mode == ExperimentMode.RUN_TRAINED:
            if self._config.vllm.trained_model:
                model_name, error = self._resolve_explicit_trained_model(
                    self._config.vllm.trained_model
                )
            else:
                model_name, error = resolve_run_trained_model(
                    config=self._config,
                    client=self._trained_client,
                    sampling_seed=self._sampling.seed,
                )
            if error is not None:
                return {}, error
            if run_profile == "mirror_self_play":
                return {
                    "model_by_team": {team_id: model_name for team_id in TEAM_IDS},
                    "model_route_by_team": {
                        team_id: _MODEL_ROUTE_TRAINED for team_id in TEAM_IDS
                    },
                }, None
            if run_profile == "trained_vs_no_rl":
                baseline = self._config.vllm.model
                trained_team = TEAM_IDS[(match_id + 1) % len(TEAM_IDS)]
                models = {team_id: baseline for team_id in TEAM_IDS}
                routes = {team_id: _MODEL_ROUTE_BASELINE for team_id in TEAM_IDS}
                models[trained_team] = model_name
                routes[trained_team] = _MODEL_ROUTE_TRAINED
                return {
                    "model_by_team": models,
                    "model_route_by_team": routes,
                }, None
            return {}, "invalid_run_profile"
        return {}, f"unsupported_mode:{mode.value}"

    def _resolve_explicit_trained_model(self, model_name: str) -> tuple[str, str | None]:
        """Resolve explicit trained model.
        
        Args:
            model_name: Configured model name from input or routing.
        
        Returns:
            Tuple with structured values produced by this routine.
        """
        candidate = str(model_name).strip()
        if not candidate:
            return "", "trained_model_not_served"
        if _model_is_accessible(
            client=self._trained_client,
            model_name=candidate,
            sampling_seed=self._sampling.seed,
        ):
            return candidate, None
        return "", "trained_model_not_served"

    def _client_for_route(self, route: str | None) -> VLLMClient:
        """Handle client for route.
        
        Args:
            route: Optional route key used for client selection.
        
        Returns:
            Computed value produced by the routine.
        """
        normalized = str(route or _MODEL_ROUTE_BASELINE).strip().lower()
        return self._clients_by_route.get(normalized, self._baseline_client)

    def _generate_team_boat_names(self, *, match_id: int) -> dict[str, str]:
        """Generate team boat names.
        
        Args:
            match_id: Identifier for the live match.
        
        Returns:
            Mapping that contains the computed result payload.
        
        Notes:
            Important flow: this routine coordinates `_fallback_team_boat_names`,
            `SamplingParams`, `range` to keep validation, transformation, and state updates
            aligned.
        """
        fallback = _fallback_team_boat_names(
            match_id=match_id,
            seed=self._config.experiment.seed,
        )
        seed = None
        if self._sampling.seed is not None:
            seed = self._sampling.seed + match_id
        sampling = SamplingParams(
            temperature=max(0.85, self._sampling.temperature),
            max_tokens=96,
            top_p=max(0.9, self._sampling.top_p),
            seed=seed,
        )
        prompt = (
            "Generate exactly two funny submarine names for a Captain Sonar match.\n"
            "Return strict JSON only in this schema:\n"
            '{"blue":"<name>", "red":"<name>"}\n'
            "Rules: 2-4 words, no profanity, avoid duplicates."
        )
        for _ in range(_BOAT_NAME_RETRIES):
            try:
                raw = self._naming_client.chat(
                    model=self._config.vllm.model,
                    messages=[
                        {"role": "system", "content": "You generate short creative vessel names."},
                        {"role": "user", "content": prompt},
                    ],
                    sampling=sampling,
                )
            except Exception:
                continue
            parsed = _parse_team_boat_names(raw, fallback=fallback)
            if parsed is not None:
                return parsed
        return fallback

    def _publish_snapshot(
        self,
        *,
        match_id: int,
        status: str,
        engine: GameEngine,
        bus: MessageBus,
        team_boat_names: dict[str, str],
        team_models: dict[str, str],
        team_routes: dict[str, str],
        history: list[dict[str, Any]],
        last_turn: dict[str, Any] | None,
        terminal_reason: str | None,
    ) -> None:
        """Publish snapshot.
        
        Args:
            match_id: Identifier for the live match.
            status: Status used by this routine.
            engine: Game engine instance that owns mutable game state.
            bus: Message bus instance used to read and publish role messages.
            team_boat_names: Mapping that provides team boat names data.
            team_models: Mapping from team IDs to resolved model identifiers.
            team_routes: Mapping that provides team routes data.
            history: Collection of history values.
            last_turn: Mapping that provides last turn data.
            terminal_reason: Terminal reason used by this routine.
        """
        labeled_names = _display_team_boat_names(
            team_boat_names=team_boat_names,
            team_routes=team_routes,
            mode=self._mode,
            run_profile=self._run_profile,
        )
        snapshot = {
            "status": status,
            "match_id": match_id,
            "turn_index": engine.state.turn_index,
            "active_team_id": engine.active_team_id,
            "winner": engine.state.winner,
            "terminal_reason": terminal_reason,
            "max_turns": self._config.game.max_turns,
            "mode": self._mode.value,
            "run_profile": self._run_profile,
            "job_type": self._job_type.value,
            "model": _summarize_team_models(team_models),
            "model_by_team": dict(team_models),
            "model_route_by_team": dict(team_routes),
            "training_state": self._training.snapshot(),
            "board_state": _board_state(engine, team_boat_names=labeled_names),
            "cards": build_spectator_cards(engine=engine, bus=bus),
            "last_turn": last_turn,
            "history": copy.deepcopy(history),
        }
        with self._lock:
            if self._match_id == match_id:
                self._snapshot = snapshot

    def _publish_error(self, *, match_id: int, exc: Exception) -> None:
        """Publish error.
        
        Args:
            match_id: Identifier for the live match.
            exc: Raised exception instance to inspect.
        """
        labeled_names = _display_team_boat_names(
            team_boat_names=self._team_boat_names,
            team_routes=self._active_team_routes,
            mode=self._mode,
            run_profile=self._run_profile,
        )
        board_state = _initial_board_state(labeled_names)
        payload = {
            "status": "error",
            "match_id": match_id,
            "turn_index": 0,
            "active_team_id": TEAM_IDS[0],
            "winner": None,
            "terminal_reason": "server_error",
            "max_turns": self._config.game.max_turns,
            "mode": self._mode.value,
            "run_profile": self._run_profile,
            "job_type": self._job_type.value,
            "model": self._active_model,
            "model_by_team": dict(self._active_team_models),
            "model_route_by_team": dict(self._active_team_routes),
            "training_state": self._training.snapshot(),
            "board_state": board_state,
            "cards": {},
            "last_turn": None,
            "history": [],
            "error": {
                "type": exc.__class__.__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        }
        with self._lock:
            if self._match_id == match_id:
                self._snapshot = payload

    def _publish_training_rollout_snapshot(self, payload: dict[str, Any]) -> None:
        """Publish training rollout snapshot.
        
        Args:
            payload: Structured payload consumed by this routine.
        
        Notes:
            Important flow: this routine coordinates `get`, `isinstance`, `len` to keep
            validation, transformation, and state updates aligned.
        """
        history = payload.get("history")
        if not isinstance(history, list):
            history = []
        if len(history) > self._history_size:
            history = history[-self._history_size :]
        board_state = payload.get("board_state")
        if not isinstance(board_state, dict):
            board_state = _initial_board_state(self._team_boat_names)
        cards = payload.get("cards")
        if not isinstance(cards, dict):
            cards = {}
        with self._lock:
            if self._job_type != JobType.TRAINING:
                return
            self._snapshot = {
                "status": str(payload.get("status", "running")),
                "match_id": payload.get("match_id"),
                "turn_index": int(payload.get("turn_index", 0)),
                "active_team_id": str(payload.get("active_team_id", TEAM_IDS[0])),
                "winner": payload.get("winner"),
                "terminal_reason": payload.get("terminal_reason"),
                "max_turns": int(payload.get("max_turns", self._config.game.max_turns)),
                "mode": self._mode.value,
                "run_profile": self._run_profile,
                "job_type": self._job_type.value,
                "model": self._config.rl.base_model or self._config.vllm.model,
                "model_by_team": {
                    team_id: self._config.rl.base_model or self._config.vllm.model
                    for team_id in TEAM_IDS
                },
                "model_route_by_team": {
                    team_id: _MODEL_ROUTE_BASELINE for team_id in TEAM_IDS
                },
                "training_state": self._training.snapshot(),
                "board_state": copy.deepcopy(board_state),
                "cards": copy.deepcopy(cards),
                "last_turn": copy.deepcopy(payload.get("last_turn")),
                "history": copy.deepcopy(history),
            }

    def _sync_training_state_locked(self) -> None:
        """Handle sync training state locked.
        
        Notes:
            Important flow: this routine coordinates `snapshot`, `is_running`, `lower` to keep
            validation, transformation, and state updates aligned.
        """
        if self._job_type != JobType.TRAINING:
            if self._job_type == JobType.MATCH and (
                self._worker is None or not self._worker.is_alive()
            ):
                self._job_type = JobType.NONE
                self._snapshot["job_type"] = self._job_type.value
            return
        training_state = self._training.snapshot()
        self._snapshot["training_state"] = training_state
        if self._training.is_running():
            return

        status = str(training_state.get("status", "idle")).lower()
        self._job_type = JobType.NONE
        self._snapshot["job_type"] = self._job_type.value
        if status == "finished":
            self._snapshot["status"] = "finished"
            self._snapshot["terminal_reason"] = "training_finished"
        elif status == "cancelled":
            self._snapshot["status"] = "stopped"
            self._snapshot["terminal_reason"] = "training_cancelled"
        elif status == "error":
            self._snapshot["status"] = "error"
            self._snapshot["terminal_reason"] = "training_error"
        else:
            self._snapshot["status"] = "idle"
            self._snapshot["terminal_reason"] = None


def _initial_board_state(team_boat_names: dict[str, str]) -> dict[str, Any]:
    """Handle initial board state.
    
    Args:
        team_boat_names: Mapping that provides team boat names data.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    names = _sanitize_team_boat_names(team_boat_names, fallback=team_boat_names)
    return {
        "turn_index": 0,
        "active_team_id": TEAM_IDS[0],
        "forced_turn_team_id": None,
        "forced_turns_remaining": 0,
        "first_contact_turn": None,
        "team_boat_names": names,
        "teams": {
            team_id: {"boat_name": names[team_id]}
            for team_id in TEAM_IDS
        },
    }


def _display_team_boat_names(
    *,
    team_boat_names: dict[str, str],
    team_routes: dict[str, str] | None,
    mode: ExperimentMode,
    run_profile: str,
) -> dict[str, str]:
    """Handle display team boat names.
    
    Args:
        team_boat_names: Mapping that provides team boat names data.
        team_routes: Mapping that provides team routes data.
        mode: Mode used by this routine.
        run_profile: Run profile used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `_sanitize_team_boat_names`, `lower`, `get` to
        keep validation, transformation, and state updates aligned.
    """
    names = _sanitize_team_boat_names(team_boat_names, fallback=team_boat_names)
    if mode != ExperimentMode.RUN_TRAINED:
        return names
    if str(run_profile).strip().lower() != "trained_vs_no_rl":
        return names

    routes = team_routes or {}
    labeled: dict[str, str] = {}
    for team_id in TEAM_IDS:
        base = names.get(team_id, f"{team_id.title()} Boat")
        route = str(routes.get(team_id, _MODEL_ROUTE_BASELINE)).strip().lower()
        suffix = "RL" if route == _MODEL_ROUTE_TRAINED else "No RL"
        labeled[team_id] = _sanitize_boat_name(f"{base} - {suffix}", fallback=base)
    return _sanitize_team_boat_names(labeled, fallback=names)


def _fallback_team_boat_names(*, match_id: int, seed: int) -> dict[str, str]:
    """Handle fallback team boat names.
    
    Args:
        match_id: Identifier for the live match.
        seed: Seed value used for deterministic randomization.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `Random`, `set`, `range` to keep validation,
        transformation, and state updates aligned.
    """
    import random

    rng = random.Random((seed * 7919) + (match_id * 104729) + 17)
    picked: set[str] = set()
    names: dict[str, str] = {}
    for team_id in TEAM_IDS:
        for _ in range(16):
            candidate = f"{rng.choice(_BOAT_NAME_ADJECTIVES)} {rng.choice(_BOAT_NAME_NOUNS)}"
            if candidate.lower() in picked:
                continue
            picked.add(candidate.lower())
            names[team_id] = candidate
            break
        else:
            names[team_id] = f"{team_id.title()} Boat {match_id}"
    return names


def _parse_team_boat_names(raw_text: str, *, fallback: dict[str, str]) -> dict[str, str] | None:
    """Parse team boat names.
    
    Args:
        raw_text: Raw text to parse into structured values.
        fallback: Fallback value used when primary parsing fails.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `strip`, `startswith`, `find` to keep
        validation, transformation, and state updates aligned.
    """
    stripped = raw_text.strip()
    if not stripped:
        return None
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()

    candidates = [stripped]
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        extracted = _extract_team_boat_names(payload)
        if extracted is None:
            continue
        return _sanitize_team_boat_names(extracted, fallback=fallback)
    return None


def _extract_team_boat_names(payload: Any) -> dict[str, str] | None:
    """Extract team boat names.
    
    Args:
        payload: Structured payload consumed by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Notes:
        Important flow: this routine coordinates `isinstance`, `all`, `get` to keep validation,
        transformation, and state updates aligned.
    """
    if not isinstance(payload, dict):
        return None

    blobs: list[dict[str, Any]] = [payload]
    if isinstance(payload.get("team_boat_names"), dict):
        blobs.append(payload["team_boat_names"])
    if isinstance(payload.get("teams"), dict):
        blobs.append(payload["teams"])

    out: dict[str, str] = {}
    for team_id in TEAM_IDS:
        value: Any = None
        for blob in blobs:
            for key in (team_id, team_id.upper(), team_id.capitalize()):
                if key in blob:
                    value = blob[key]
                    break
            if value is not None:
                break
        if value is None:
            continue
        if isinstance(value, str):
            out[team_id] = value
            continue
        if isinstance(value, dict):
            for key in ("boat_name", "name", "vessel_name"):
                nested = value.get(key)
                if isinstance(nested, str):
                    out[team_id] = nested
                    break
    if all(team_id in out for team_id in TEAM_IDS):
        return out
    return None


def _sanitize_team_boat_names(
    names: dict[str, str],
    *,
    fallback: dict[str, str],
) -> dict[str, str]:
    """Sanitize team boat names.
    
    Args:
        names: Mapping that provides names data.
        fallback: Fallback value used when primary parsing fails.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    normalized = {
        team_id: _sanitize_boat_name(
            names.get(team_id),
            fallback=fallback.get(team_id, f"{team_id.title()} Boat"),
        )
        for team_id in TEAM_IDS
    }
    if normalized["blue"].casefold() == normalized["red"].casefold():
        normalized["red"] = _sanitize_boat_name(
            f"{normalized['red']} II",
            fallback=fallback.get("red", "Red Boat"),
        )
    return normalized


def _sanitize_boat_name(raw_name: Any, *, fallback: str) -> str:
    """Sanitize boat name.
    
    Args:
        raw_name: Raw name used by this routine.
        fallback: Fallback value used when primary parsing fails.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `replace`, `sub`, `strip` to keep validation,
        transformation, and state updates aligned.
    """
    if not isinstance(raw_name, str):
        return fallback
    text = raw_name.strip().strip("\"'").replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^A-Za-z0-9 '#-]", "", text).strip()
    if not text:
        return fallback
    if len(text) > _BOAT_NAME_MAX_CHARS:
        text = text[:_BOAT_NAME_MAX_CHARS].rstrip(" -'")
    return text or fallback


def _board_state(engine: GameEngine, *, team_boat_names: dict[str, str]) -> dict[str, Any]:
    """Handle board state.
    
    Args:
        engine: Game engine instance that owns mutable game state.
        team_boat_names: Mapping that provides team boat names data.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    names = _sanitize_team_boat_names(team_boat_names, fallback=team_boat_names)
    teams: dict[str, Any] = {}
    for team_id, team in engine.state.teams.items():
        teams[team_id] = {
            "boat_name": names.get(team_id, f"{team_id.title()} Boat"),
            "position": {"x": team.position.x, "y": team.position.y},
            "trail": [{"x": p.x, "y": p.y} for p in team.trail],
            "health": team.health,
            "systems": dict(team.systems),
            "mines": [{"x": pos.x, "y": pos.y} for pos in sorted(team.mines, key=lambda p: (p.y, p.x))],
            "intel": list(team.intel),
            "surfaced_last_turn": team.surfaced_last_turn,
            "move_history": list(team.move_history),
            "engineer_panels": {
                direction: sorted(list(team.engineer_panels.get(direction, set())))
                for direction in ENGINEER_DIRECTIONS
            },
            "engineer_blocked_systems": sorted(list(team.engineer_blocked_systems)),
        }
    return {
        "turn_index": engine.state.turn_index,
        "active_team_id": engine.active_team_id,
        "forced_turn_team_id": engine.state.forced_turn_team_id,
        "forced_turns_remaining": engine.state.forced_turns_remaining,
        "first_contact_turn": engine.state.first_contact_turn,
        "team_boat_names": names,
        "teams": teams,
    }


def build_spectator_cards(*, engine: GameEngine, bus: MessageBus) -> dict[str, dict[str, dict[str, Any]]]:
    """Build spectator cards.
    
    Args:
        engine: Game engine instance that owns mutable game state.
        bus: Message bus instance used to read and publish role messages.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    payload: dict[str, dict[str, dict[str, Any]]] = {}
    for team_id in TEAM_IDS:
        role_cards: dict[str, dict[str, Any]] = {}
        for role in ROLES:
            observation = build_role_observation(
                game_state=engine.state,
                team_id=team_id,
                role=role,
                message_inbox=bus.peek_inbox(team_id=team_id, role=role),
            )
            role_cards[role.value] = {
                "team_id": team_id,
                "role": role.value,
                "card_template": role.value,
                "turn": observation.turn,
                "visible_state": observation.visible_state,
                "message_inbox": observation.message_inbox,
                "legal_hints": observation.legal_hints.get(role.value, {}),
            }
        payload[team_id] = role_cards
    return payload


def _turn_event(
    *,
    team_id: str,
    turn_index: int,
    proposals: list[RoleProposal],
    decision: ArbiterDecision,
    outcome: list[dict[str, Any]],
    winner: str | None,
) -> dict[str, Any]:
    """Handle turn event.
    
    Args:
        team_id: Identifier of the team this operation targets.
        turn_index: Current turn index used for temporal filtering.
        proposals: Role proposals considered for arbitration.
        decision: Decision used by this routine.
        outcome: Collection of outcome values.
        winner: Winning team identifier, or None for a draw.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    return {
        "turn_index": turn_index,
        "team_id": team_id,
        "proposals": [
            {
                "role": proposal.role.value,
                "action": {
                    "action_type": proposal.action.action_type.value,
                    "payload": proposal.action.payload,
                },
                "outgoing_messages": [
                    {
                        "to_role": message.to_role.value,
                        "kind": message.kind,
                        "content": message.content,
                    }
                    for message in proposal.outgoing_messages
                ],
                "parse_error": proposal.parse_error,
            }
            for proposal in proposals
        ],
        "decision": {
            "resolution_source": decision.resolution_source,
            "initial_errors": decision.initial_errors,
            "final_errors": decision.final_errors,
            "actions": [_action_to_dict(action) for action in decision.actions],
        },
        "outcome_events": outcome,
        "winner": winner,
    }


def _action_to_dict(action: ActionSpec) -> dict[str, Any]:
    """Handle action to dict.
    
    Args:
        action: Action payload for the current operation.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    return {
        "role": action.role.value,
        "action_type": action.action_type.value,
        "payload": dict(action.payload),
    }


def _resolve_mode(*, mode: str | None, fallback: ExperimentMode) -> ExperimentMode:
    """Resolve mode.
    
    Args:
        mode: Mode used by this routine.
        fallback: Fallback value used when primary parsing fails.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    
    Notes:
        Important flow: this routine coordinates `lower`, `ValueError`, `strip` to keep
        validation, transformation, and state updates aligned.
    """
    if mode is None:
        return fallback
    normalized = mode.strip().lower()
    for candidate in ExperimentMode:
        if candidate.value == normalized:
            return candidate
    raise ValueError("invalid_mode")


def _resolve_run_profile(*, run_profile: str | None, fallback: str) -> str:
    """Resolve run profile.
    
    Args:
        run_profile: Run profile used by this routine.
        fallback: Fallback value used when primary parsing fails.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    """
    if run_profile is None:
        candidate = fallback
    else:
        candidate = run_profile
    normalized = str(candidate).strip().lower()
    if normalized in _RUN_PROFILES:
        return normalized
    raise ValueError("invalid_run_profile")


def _mode_from_payload(payload: dict[str, Any] | None) -> str | None:
    """Handle mode from payload.
    
    Args:
        payload: Structured payload consumed by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `get`, `isinstance`, `str` to keep validation,
        transformation, and state updates aligned.
    """
    if not isinstance(payload, dict):
        return None
    raw = payload.get("mode")
    if raw is None:
        return None
    if isinstance(raw, str):
        value = raw.strip()
        return value or None
    return str(raw)


def _run_profile_from_payload(payload: dict[str, Any] | None) -> str | None:
    """Run profile from payload.
    
    Args:
        payload: Structured payload consumed by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `get`, `isinstance`, `str` to keep validation,
        transformation, and state updates aligned.
    """
    if not isinstance(payload, dict):
        return None
    raw = payload.get("run_profile")
    if raw is None:
        return None
    if isinstance(raw, str):
        value = raw.strip()
        return value or None
    return str(raw)


def _summarize_team_models(team_models: dict[str, str]) -> str:
    """Summarize team models.
    
    Args:
        team_models: Mapping from team IDs to resolved model identifiers.
    
    Returns:
        Computed value produced by the routine.
    """
    values = [str(team_models.get(team_id, "")).strip() for team_id in TEAM_IDS]
    unique_values = sorted({value for value in values if value})
    if len(unique_values) == 1:
        return unique_values[0]
    return "mixed"


def _model_is_accessible(
    *,
    client: VLLMClient,
    model_name: str,
    sampling_seed: int | None,
) -> bool:
    """Handle model is accessible.
    
    Args:
        client: Client used by this routine.
        model_name: Configured model name from input or routing.
        sampling_seed: Sampling seed used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    
    Notes:
        Important flow: this routine coordinates `strip`, `list_models`, `chat` to keep
        validation, transformation, and state updates aligned.
    """
    candidate = str(model_name).strip()
    if not candidate:
        return False
    try:
        models = client.list_models()
    except Exception:
        models = []
    if candidate in {str(model).strip() for model in models if str(model).strip()}:
        return True
    try:
        client.chat(
            model=candidate,
            messages=[
                {"role": "system", "content": "Health probe."},
                {"role": "user", "content": "ok"},
            ],
            sampling=SamplingParams(
                temperature=0.0,
                max_tokens=8,
                top_p=1.0,
                seed=sampling_seed,
            ),
        )
        return True
    except Exception:
        return False


def create_app(service: LiveMatchService) -> Any:
    """Create app.
    
    Args:
        service: Background service coordinating RL training.
    
    Returns:
        Computed value produced by the routine.
    
    Yields:
        Values yielded incrementally by this generator.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `FastAPI`, `add_middleware`, `get` to keep
        validation, transformation, and state updates aligned.
    """
    try:
        from fastapi import Body, FastAPI, status
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "FastAPI backend requires 'fastapi' to be installed. "
            "Install project dependencies and retry."
        ) from exc

    @asynccontextmanager
    async def _lifespan(_: Any):
        """Handle lifespan.
        
        Args:
            _:   used by this routine.
        
        Yields:
            Values yielded incrementally by this generator.
        """
        try:
            yield
        finally:
            service.stop_match(wait_s=2.0)

    app = FastAPI(title="sonar-llm-spectator", version="0.1", lifespan=_lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        """Handle healthz.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        snapshot = service.snapshot()
        return {"ok": True, "status": snapshot.get("status")}

    @app.get("/api/spectator/state")
    async def spectator_state() -> dict[str, Any]:
        """Handle spectator state.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return service.snapshot()

    @app.get("/api/experiment/state")
    async def experiment_state() -> dict[str, Any]:
        """Handle experiment state.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return service.snapshot()

    @app.get("/api/spectator/cards")
    async def spectator_cards() -> dict[str, Any]:
        """Handle spectator cards.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        snapshot = service.snapshot()
        return {
            "status": snapshot.get("status"),
            "match_id": snapshot.get("match_id"),
            "turn_index": snapshot.get("turn_index"),
            "cards": snapshot.get("cards", {}),
        }

    def _start_payload(
        mode: str | None = None,
        run_profile: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Start payload.
        
        Args:
            mode: Mode used by this routine.
            run_profile: Run profile used by this routine.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        started, reason, match_id = service.start_match(
            mode=mode,
            run_profile=run_profile,
        )
        code = status.HTTP_200_OK if started else status.HTTP_409_CONFLICT
        if reason in {"invalid_mode", "invalid_run_profile"}:
            code = status.HTTP_422_UNPROCESSABLE_CONTENT
        snapshot = service.snapshot()
        return code, {
            "started": started,
            "reason": reason,
            "match_id": match_id,
            "mode": snapshot.get("mode"),
            "run_profile": snapshot.get("run_profile"),
            "job_type": snapshot.get("job_type"),
        }

    @app.post("/api/match/start")
    async def match_start(
        payload: dict[str, Any] | None = Body(default=None),
    ) -> Any:
        """Handle match start.
        
        Args:
            payload: Structured payload consumed by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        code, response_payload = _start_payload(
            _mode_from_payload(payload),
            _run_profile_from_payload(payload),
        )
        return JSONResponse(status_code=code, content=response_payload)

    @app.post("/api/experiment/start")
    async def experiment_start(
        payload: dict[str, Any] | None = Body(default=None),
    ) -> Any:
        """Handle experiment start.
        
        Args:
            payload: Structured payload consumed by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        code, response_payload = _start_payload(
            _mode_from_payload(payload),
            _run_profile_from_payload(payload),
        )
        return JSONResponse(status_code=code, content=response_payload)

    def _stop_payload() -> dict[str, Any]:
        """Stop payload.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        stopped = service.stop_match(wait_s=2.0)
        snapshot = service.snapshot()
        return {
            "stop_requested": stopped,
            "mode": snapshot.get("mode"),
            "run_profile": snapshot.get("run_profile"),
            "job_type": snapshot.get("job_type"),
        }

    @app.post("/api/match/stop")
    async def match_stop() -> dict[str, Any]:
        """Handle match stop.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return _stop_payload()

    @app.post("/api/experiment/stop")
    async def experiment_stop() -> dict[str, Any]:
        """Handle experiment stop.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return _stop_payload()

    def _restart_payload(
        mode: str | None = None,
        run_profile: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Handle restart payload.
        
        Args:
            mode: Mode used by this routine.
            run_profile: Run profile used by this routine.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        service.stop_match(wait_s=2.0)
        started, reason, match_id = service.start_match(
            mode=mode,
            run_profile=run_profile,
        )
        code = status.HTTP_200_OK if started else status.HTTP_409_CONFLICT
        if reason in {"invalid_mode", "invalid_run_profile"}:
            code = status.HTTP_422_UNPROCESSABLE_CONTENT
        snapshot = service.snapshot()
        return code, {
            "started": started,
            "reason": reason,
            "match_id": match_id,
            "mode": snapshot.get("mode"),
            "run_profile": snapshot.get("run_profile"),
            "job_type": snapshot.get("job_type"),
        }

    @app.post("/api/match/restart")
    async def match_restart(
        payload: dict[str, Any] | None = Body(default=None),
    ) -> Any:
        """Handle match restart.
        
        Args:
            payload: Structured payload consumed by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        code, response_payload = _restart_payload(
            _mode_from_payload(payload),
            _run_profile_from_payload(payload),
        )
        return JSONResponse(status_code=code, content=response_payload)

    @app.post("/api/experiment/restart")
    async def experiment_restart(
        payload: dict[str, Any] | None = Body(default=None),
    ) -> Any:
        """Handle experiment restart.
        
        Args:
            payload: Structured payload consumed by this routine.
        
        Returns:
            Computed value produced by the routine.
        """
        code, response_payload = _restart_payload(
            _mode_from_payload(payload),
            _run_profile_from_payload(payload),
        )
        return JSONResponse(status_code=code, content=response_payload)

    return app


def main() -> None:
    """Handle main.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `parse_args`, `load_run_config`,
        `LiveMatchService` to keep validation, transformation, and state updates aligned.
    """
    args = parse_args()
    config = load_run_config(args.config)
    service = LiveMatchService(
        config=config,
        turn_delay_s=args.turn_delay_ms / 1000.0,
        history_size=args.history_size,
    )
    if args.auto_start:
        started, reason, match_id = service.start_match()
        if not started:
            raise RuntimeError(f"Unable to auto-start match: {reason} ({match_id})")

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "FastAPI backend requires 'uvicorn' to run. Install project dependencies and retry."
        ) from exc

    app = create_app(service)
    print(f"Spectator API listening on http://{args.host}:{args.port}")
    print(
        "Endpoints: /healthz, /api/spectator/state, /api/spectator/cards, "
        "/api/match/start, /api/experiment/start"
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

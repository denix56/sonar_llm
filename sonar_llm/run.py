"""Application logic for sonar_llm.run.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sonar_llm.agents import RoleAgent, VLLMClient
from sonar_llm.agents.vllm_client import SamplingParams
from sonar_llm.cli import load_run_config
from sonar_llm.eval.tracker import summarize_run
from sonar_llm.game.engine import ROLES, TEAM_IDS, GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.orchestrator.runner import EpisodeResult, EpisodeRunner
from sonar_llm.rl.model_resolution import resolve_run_trained_model
from sonar_llm.rl.schemas import ExperimentMode
from sonar_llm.rl.trainer import train_shared_lora
from sonar_llm.types import Role


_MODEL_ROUTE_BASELINE = "baseline"
_MODEL_ROUTE_TRAINED = "trained"


def parse_args() -> argparse.Namespace:
    """Parse args.
    
    Returns:
        Computed value produced by the routine.
    """
    parser = argparse.ArgumentParser(description="Captain Sonar multi-agent self-play runner.")
    parser.add_argument("--config", required=True, help="Path to YAML run config.")
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in ExperimentMode],
        default=None,
        help="Execution mode: no_rl | train_rl | run_trained.",
    )
    parser.add_argument(
        "--run-profile",
        choices=["mirror_self_play", "trained_vs_no_rl"],
        default=None,
        help=(
            "Matchup profile for run_trained mode: "
            "mirror_self_play | trained_vs_no_rl."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Handle main.
    
    Notes:
        Important flow: this routine coordinates `parse_args`, `load_run_config`, `parse` to
        keep validation, transformation, and state updates aligned.
    """
    args = parse_args()
    config = load_run_config(args.config)
    requested_mode = ExperimentMode.parse(args.mode, fallback=ExperimentMode.NO_RL)
    mode = requested_mode if args.mode else ExperimentMode.parse(
        config.rl.mode_default,
        fallback=ExperimentMode.NO_RL,
    )
    run_profile = (
        str(args.run_profile).strip().lower()
        if args.run_profile
        else str(config.rl.run_profile_default).strip().lower()
    )

    if mode == ExperimentMode.TRAIN_RL:
        result = train_shared_lora(config=config)
        print(json.dumps(result.to_dict(), indent=2))
        print(f"RL training complete. Manifest: {result.manifest_path}")
        return

    baseline_client = _build_vllm_client(
        base_url=config.vllm.base_url,
        api_key_env=config.vllm.api_key_env,
        enable_tool_calling=config.vllm.enable_tool_calling,
    )
    trained_client = _build_vllm_client(
        base_url=config.vllm.trained_base_url or config.vllm.base_url,
        api_key_env=config.vllm.trained_api_key_env or config.vllm.api_key_env,
        enable_tool_calling=config.vllm.enable_tool_calling,
    )
    clients_by_route: dict[str, VLLMClient] = {
        _MODEL_ROUTE_BASELINE: baseline_client,
        _MODEL_ROUTE_TRAINED: trained_client,
    }
    sampling = SamplingParams(
        temperature=config.sampling.temperature,
        max_tokens=config.sampling.max_tokens,
        top_p=config.sampling.top_p,
        seed=config.sampling.seed,
    )
    trained_model_name = _model_for_mode(
        config=config,
        mode=mode,
        trained_client=trained_client,
        sampling_seed=sampling.seed,
    )
    mode_model_summary = _summarize_team_models(
        {
            team_id: _team_bindings_for_episode(
                mode=mode,
                run_profile=run_profile,
                episode_index=0,
                base_model=config.vllm.model,
                trained_model=trained_model_name,
            )[team_id]["model"]
            for team_id in TEAM_IDS
        }
    )

    run_dir = _create_run_directory(Path(config.logging.output_dir))
    results: list[EpisodeResult] = []

    for episode_idx in range(config.experiment.episodes):
        game_map = GameMap.from_config(
            width=config.game.width,
            height=config.game.height,
            islands=config.game.islands,
        )
        engine = GameEngine(
            game_map=game_map,
            seed=config.experiment.seed + episode_idx,
            team_ids=TEAM_IDS,
        )
        team_bindings = _team_bindings_for_episode(
            mode=mode,
            run_profile=run_profile,
            episode_index=episode_idx,
            base_model=config.vllm.model,
            trained_model=trained_model_name,
        )
        agents_by_team = {
            team_id: _build_team_agents(
                team_id=team_id,
                model=team_bindings[team_id]["model"],
                client=clients_by_route.get(
                    team_bindings[team_id]["route"],
                    baseline_client,
                ),
                sampling=sampling,
            )
            for team_id in TEAM_IDS
        }

        runner = EpisodeRunner(
            engine=engine,
            agents_by_team=agents_by_team,
            output_dir=run_dir,
            max_turns=config.game.max_turns,
        )
        result = runner.run_episode(episode_id=episode_idx + 1)
        results.append(result)

    summary = summarize_run([result.metrics for result in results], list(TEAM_IDS))
    summary_path = run_dir / "summary.json"
    episodes_path = run_dir / "episodes.json"
    mode_path = run_dir / "mode.json"
    summary_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
    episodes_path.write_text(
        json.dumps(
            [
                {
                    "episode_id": result.episode_id,
                    "winner": result.winner,
                    "turns": result.turns,
                    "terminal_reason": result.terminal_reason,
                    "artifacts": result.artifacts,
                    "metrics": result.metrics.to_dict(),
                }
                for result in results
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    mode_path.write_text(
        json.dumps(
            {
                "mode": mode.value,
                "model": mode_model_summary,
                "run_profile": run_profile,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Run complete: {run_dir}")
    print(f"Summary: {summary_path}")
    print(f"Mode: {mode.value}")
    print(f"Run profile: {run_profile}")
    print(json.dumps(summary.to_dict(), indent=2))


def _build_team_agents(
    *,
    team_id: str,
    model: str,
    client: VLLMClient,
    sampling: SamplingParams,
) -> dict[Role, RoleAgent]:
    """Build team agents.
    
    Args:
        team_id: Identifier of the team this operation targets.
        model: Model identifier to use for inference.
        client: Client used by this routine.
        sampling: Sampling used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    return {
        role: RoleAgent(
            team_id=team_id,
            role=role,
            model=model,
            client=client,
            sampling=sampling,
        )
        for role in ROLES
    }


def _create_run_directory(root: Path) -> Path:
    """Create run directory.
    
    Args:
        root: Filesystem path for root.
    
    Returns:
        Path pointing to the resolved or generated filesystem resource.
    """
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _model_for_mode(
    *,
    config: Any,
    mode: ExperimentMode,
    trained_client: VLLMClient,
    sampling_seed: int | None,
) -> str:
    """Handle model for mode.
    
    Args:
        config: Runtime configuration object.
        mode: Mode used by this routine.
        trained_client: Trained client used by this routine.
        sampling_seed: Sampling seed used by this routine.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `RuntimeError`, `str`, `strip` to keep
        validation, transformation, and state updates aligned.
    """
    if mode != ExperimentMode.RUN_TRAINED:
        return str(config.vllm.model)
    if mode == ExperimentMode.RUN_TRAINED:
        explicit_trained_model = str(getattr(config.vllm, "trained_model", "") or "").strip()
        if explicit_trained_model:
            if _model_is_accessible(
                client=trained_client,
                model_name=explicit_trained_model,
                sampling_seed=sampling_seed,
            ):
                return explicit_trained_model
            raise RuntimeError("trained_model_not_served")
        model_name, error = resolve_run_trained_model(
            config=config,
            client=trained_client,
            sampling_seed=sampling_seed,
        )
        if error is not None:
            raise RuntimeError(error)
        return model_name
    raise RuntimeError(f"Unsupported mode for experiment execution: {mode.value}")


def _team_bindings_for_episode(
    *,
    mode: ExperimentMode,
    run_profile: str,
    episode_index: int,
    base_model: str,
    trained_model: str,
) -> dict[str, dict[str, str]]:
    """Handle team bindings for episode.
    
    Args:
        mode: Mode used by this routine.
        run_profile: Run profile used by this routine.
        episode_index: Episode index used by this routine.
        base_model: Base model used by this routine.
        trained_model: Trained model used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    
    Raises:
        RuntimeError: If the routine cannot produce a valid outcome.
    
    Notes:
        Important flow: this routine coordinates `RuntimeError`, `len` to keep validation,
        transformation, and state updates aligned.
    """
    if mode != ExperimentMode.RUN_TRAINED:
        return {
            team_id: {"model": base_model, "route": _MODEL_ROUTE_BASELINE}
            for team_id in TEAM_IDS
        }
    if run_profile == "mirror_self_play":
        return {
            team_id: {"model": trained_model, "route": _MODEL_ROUTE_TRAINED}
            for team_id in TEAM_IDS
        }
    if run_profile == "trained_vs_no_rl":
        trained_team = TEAM_IDS[episode_index % len(TEAM_IDS)]
        bindings = {
            team_id: {"model": base_model, "route": _MODEL_ROUTE_BASELINE}
            for team_id in TEAM_IDS
        }
        bindings[trained_team] = {
            "model": trained_model,
            "route": _MODEL_ROUTE_TRAINED,
        }
        return bindings
    raise RuntimeError(f"invalid_run_profile: {run_profile}")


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
    enable_tool_calling: bool = False,
) -> VLLMClient:
    """Build vllm client.
    
    Args:
        base_url: Base URL for the model or service endpoint.
        api_key_env: Name of the environment variable that stores the API key.
    
    Returns:
        Computed value produced by the routine.
    """
    return VLLMClient(
        base_url=base_url,
        api_key=_resolve_api_key(api_key_env),
        enable_tool_calling=enable_tool_calling,
    )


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


if __name__ == "__main__":
    main()

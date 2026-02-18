"""Application logic for sonar_llm.rl.rollout.
"""

from __future__ import annotations

import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
from typing import Any, Callable

from sonar_llm.agents import RoleAgent, VLLMClient
from sonar_llm.agents.vllm_client import SamplingParams
from sonar_llm.cli.config import RunConfig
from sonar_llm.comms import MessageBus
from sonar_llm.eval.tracker import EpisodeTracker
from sonar_llm.game.engine import ROLES, TEAM_IDS, GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.game.rules import legal_hints_for_team
from sonar_llm.game.visibility import build_role_observation
from sonar_llm.orchestrator.arbiter import Arbiter
from sonar_llm.rl.prompts import action_completion_json, build_training_messages, messages_to_text
from sonar_llm.types import ActionSpec, ActionType, Role


@dataclass
class RolloutRecord:
    """Represent rollout record.
    
    Attributes:
        episode_id: Numeric identifier for the episode.
        turn_index: Current turn index used for temporal filtering.
        team_id: Identifier of the team this operation targets.
        role: Role identifier used to select prompts or routing behavior.
        prompt: Prompt used by this routine.
        completion: Completion used by this routine.
        resolution_source: Resolution source used by this routine.
        parse_error: Parse error used by this routine.
        outcome_events: Collection of outcome events values.
        metadata: Mapping that provides metadata data.
    """
    episode_id: int
    turn_index: int
    team_id: str
    role: str
    prompt: str
    completion: str
    resolution_source: str
    parse_error: str | None
    outcome_events: list[dict[str, Any]]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Handle to dict.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return asdict(self)


@dataclass
class RolloutEpisode:
    """Represent rollout episode.
    
    Attributes:
        episode_id: Numeric identifier for the episode.
        winner: Winning team identifier, or None for a draw.
        turns: Turns used by this routine.
        terminal_reason: Terminal reason used by this routine.
        metrics: Mapping that provides metrics data.
        records: Collection of records values.
        event_log_path: Event log path used by this routine.
        learner_team_id: Identifier for the learner team entity.
        team_models: Mapping from team IDs to resolved model identifiers.
        opponent_source: Opponent source used by this routine.
    """
    episode_id: int
    winner: str | None
    turns: int
    terminal_reason: str
    metrics: dict[str, Any]
    records: list[RolloutRecord]
    event_log_path: str
    learner_team_id: str | None = None
    team_models: dict[str, str] | None = None
    opponent_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Handle to dict.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return {
            "episode_id": self.episode_id,
            "winner": self.winner,
            "turns": self.turns,
            "terminal_reason": self.terminal_reason,
            "metrics": self.metrics,
            "records": [record.to_dict() for record in self.records],
            "event_log_path": self.event_log_path,
            "learner_team_id": self.learner_team_id,
            "team_models": self.team_models or {},
            "opponent_source": self.opponent_source,
        }


@dataclass(frozen=True)
class RolloutEpisodePlan:
    """Represent rollout episode plan.
    
    Attributes:
        learner_team_id: Identifier for the learner team entity.
        team_models: Mapping from team IDs to resolved model identifiers.
        opponent_source: Opponent source used by this routine.
    """
    learner_team_id: str
    team_models: dict[str, str]
    opponent_source: str = "mirror"


def collect_selfplay_rollouts(
    *,
    config: RunConfig,
    model: str,
    episodes: int,
    max_turns: int,
    output_dir: Path,
    stop_event: Event | None = None,
    on_episode_finished: Callable[[RolloutEpisode], None] | None = None,
    episode_plan_factory: Callable[[int], RolloutEpisodePlan] | None = None,
    on_turn_snapshot: Callable[[dict[str, Any]], None] | None = None,
) -> list[RolloutEpisode]:
    """Collect selfplay rollouts.
    
    Args:
        config: Runtime configuration object.
        model: Model identifier to use for inference.
        episodes: Episodes used by this routine.
        max_turns: Max turns used by this routine.
        output_dir: Filesystem path for output dir.
        stop_event: Stop event used by this routine.
        on_episode_finished: On episode finished used by this routine.
        episode_plan_factory: Episode plan factory used by this routine.
        on_turn_snapshot: Mapping that provides on turn snapshot data.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `mkdir`, `VLLMClient`, `SamplingParams` to keep
        validation, transformation, and state updates aligned.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    api_key = None
    if config.vllm.api_key_env:
        api_key = os.getenv(config.vllm.api_key_env, config.vllm.api_key_env)
    client = VLLMClient(
        base_url=config.vllm.base_url,
        api_key=api_key,
        enable_tool_calling=config.vllm.enable_tool_calling,
    )
    sampling = SamplingParams(
        temperature=config.sampling.temperature,
        max_tokens=config.sampling.max_tokens,
        top_p=config.sampling.top_p,
        seed=config.sampling.seed,
    )

    results: list[RolloutEpisode] = []
    for episode_offset in range(episodes):
        if stop_event is not None and stop_event.is_set():
            break

        episode_id = episode_offset + 1
        game_map = GameMap.from_config(
            width=config.game.width,
            height=config.game.height,
            islands=config.game.islands,
        )
        engine = GameEngine(
            game_map=game_map,
            seed=config.experiment.seed + episode_offset,
            team_ids=TEAM_IDS,
        )
        episode_plan = (
            episode_plan_factory(episode_offset)
            if episode_plan_factory is not None
            else RolloutEpisodePlan(
                learner_team_id=TEAM_IDS[0],
                team_models={team_id: model for team_id in TEAM_IDS},
                opponent_source="mirror",
            )
        )
        team_models = {
            team_id: str(episode_plan.team_models.get(team_id, model))
            for team_id in TEAM_IDS
        }
        agents_by_team = {
            team_id: {
                role: RoleAgent(
                    team_id=team_id,
                    role=role,
                    model=team_models[team_id],
                    client=client,
                    sampling=sampling,
                )
                for role in ROLES
            }
            for team_id in TEAM_IDS
        }

        arbiter = Arbiter()
        bus = MessageBus()
        tracker = EpisodeTracker(episode_id=episode_id)
        records: list[RolloutRecord] = []
        event_log_path = output_dir / f"episode_{episode_id:03d}_events.jsonl"
        history: list[dict[str, Any]] = []
        team_boat_names = _rollout_team_boat_names(
            episode_plan=episode_plan,
        )

        _emit_rollout_snapshot(
            callback=on_turn_snapshot,
            payload=_build_rollout_snapshot(
                status="running",
                episode_id=episode_id,
                engine=engine,
                bus=bus,
                max_turns=max_turns,
                team_boat_names=team_boat_names,
                team_models=team_models,
                learner_team_id=episode_plan.learner_team_id,
                opponent_source=episode_plan.opponent_source,
                history=history,
                last_turn=None,
                terminal_reason=None,
            ),
        )

        with event_log_path.open("w", encoding="utf-8") as log_file:
            for _ in range(max_turns):
                if engine.state.winner is not None:
                    break
                if stop_event is not None and stop_event.is_set():
                    break

                team_id = engine.active_team_id
                team_agents = agents_by_team[team_id]
                inbox_by_role = {
                    role: bus.drain_inbox(team_id=team_id, role=role)
                    for role in ROLES
                }
                observations: dict[Role, Any] = {}
                captain_observation = build_role_observation(
                    game_state=engine.state,
                    team_id=team_id,
                    role=Role.CAPTAIN,
                    message_inbox=list(inbox_by_role.get(Role.CAPTAIN, [])),
                )
                observations[Role.CAPTAIN] = captain_observation
                captain_proposal = team_agents[Role.CAPTAIN].propose(captain_observation)

                engineer_inbox = list(inbox_by_role.get(Role.ENGINEER, []))
                engineer_inbox.append(
                    _role_intent_message(
                        from_role=Role.CAPTAIN,
                        to_role=Role.ENGINEER,
                        proposal=captain_proposal,
                        kind="captain_intent",
                    )
                )
                engineer_observation = build_role_observation(
                    game_state=engine.state,
                    team_id=team_id,
                    role=Role.ENGINEER,
                    message_inbox=engineer_inbox,
                )
                observations[Role.ENGINEER] = engineer_observation
                engineer_proposal = team_agents[Role.ENGINEER].propose(engineer_observation)

                parallel_roles = [Role.FIRST_MATE, Role.RADIO_OPERATOR]
                for role in parallel_roles:
                    role_inbox = list(inbox_by_role.get(role, []))
                    role_inbox.append(
                        _role_intent_message(
                            from_role=Role.CAPTAIN,
                            to_role=role,
                            proposal=captain_proposal,
                            kind="captain_intent",
                        )
                    )
                    role_inbox.append(
                        _role_intent_message(
                            from_role=Role.ENGINEER,
                            to_role=role,
                            proposal=engineer_proposal,
                            kind="engineer_intent",
                        )
                    )
                    observations[role] = build_role_observation(
                        game_state=engine.state,
                        team_id=team_id,
                        role=role,
                        message_inbox=role_inbox,
                    )

                with ThreadPoolExecutor(max_workers=len(parallel_roles)) as executor:
                    future_by_role = {
                        role: executor.submit(team_agents[role].propose, observations[role])
                        for role in parallel_roles
                    }

                proposals_by_role: dict[Role, RoleProposal] = {
                    Role.CAPTAIN: captain_proposal,
                    Role.ENGINEER: engineer_proposal,
                }
                for role in parallel_roles:
                    proposals_by_role[role] = future_by_role[role].result()
                proposals = [proposals_by_role[role] for role in ROLES]
                decision = arbiter.resolve_turn(
                    game_state=engine.state,
                    team_id=team_id,
                    proposals=proposals,
                    captain_agent=team_agents[Role.CAPTAIN],
                    legal_hints=legal_hints_for_team(engine.state, team_id),
                )
                accepted_by_role = {
                    action.role: action
                    for action in decision.actions
                }

                for proposal in proposals:
                    bus.stage_outgoing(
                        team_id=team_id,
                        from_role=proposal.role,
                        messages=proposal.outgoing_messages,
                    )
                outcome = engine.apply_team_turn(team_id=team_id, actions=decision.actions)
                bus.advance_team_turn(team_id)

                tracker.record_turn(
                    proposals=proposals,
                    decision=decision,
                    state_first_contact_turn=engine.state.first_contact_turn,
                )

                turn_event = {
                    "turn_index": engine.state.turn_index - 1,
                    "team_id": team_id,
                    "proposals": [
                        {
                            "role": proposal.role.value,
                            "action": {
                                "action_type": proposal.action.action_type.value,
                                "payload": dict(proposal.action.payload),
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
                        "actions": [
                            {
                                "role": action.role.value,
                                "action_type": action.action_type.value,
                                "payload": dict(action.payload),
                            }
                            for action in decision.actions
                        ],
                    },
                    "outcome_events": outcome.events,
                    "winner": outcome.winner,
                }
                log_file.write(json.dumps(turn_event) + "\n")
                history.append(turn_event)

                _emit_rollout_snapshot(
                    callback=on_turn_snapshot,
                    payload=_build_rollout_snapshot(
                        status="running",
                        episode_id=episode_id,
                        engine=engine,
                        bus=bus,
                        max_turns=max_turns,
                        team_boat_names=team_boat_names,
                        team_models=team_models,
                        learner_team_id=episode_plan.learner_team_id,
                        opponent_source=episode_plan.opponent_source,
                        history=history,
                        last_turn=turn_event,
                        terminal_reason=None,
                    ),
                )

                for role in ROLES:
                    obs = observations[role]
                    accepted_action = accepted_by_role.get(
                        role,
                        ActionSpec(
                            role=role,
                            action_type=ActionType.NOOP,
                            payload={},
                        ),
                    )
                    prompt_messages = build_training_messages(role=role, observation=obs)
                    records.append(
                        RolloutRecord(
                            episode_id=episode_id,
                            turn_index=turn_event["turn_index"],
                            team_id=team_id,
                            role=role.value,
                            prompt=messages_to_text(prompt_messages),
                            completion=action_completion_json(
                                accepted_action.action_type.value,
                                dict(accepted_action.payload),
                            ),
                            resolution_source=decision.resolution_source,
                            parse_error=next(
                                (
                                    proposal.parse_error
                                    for proposal in proposals
                                    if proposal.role == role
                                ),
                                None,
                            ),
                            outcome_events=list(outcome.events),
                            metadata={
                                "winner": outcome.winner,
                                "model": team_models.get(team_id, model),
                            },
                        )
                    )

        terminal_reason = engine.state.terminal_reason
        if stop_event is not None and stop_event.is_set() and engine.state.winner is None:
            terminal_reason = terminal_reason or "stopped_by_request"
        if terminal_reason is None:
            terminal_reason = "max_turns_reached" if engine.state.winner is None else "winner_declared"
        final_status = "stopped" if terminal_reason == "stopped_by_request" else "finished"
        _emit_rollout_snapshot(
            callback=on_turn_snapshot,
            payload=_build_rollout_snapshot(
                status=final_status,
                episode_id=episode_id,
                engine=engine,
                bus=bus,
                max_turns=max_turns,
                team_boat_names=team_boat_names,
                team_models=team_models,
                learner_team_id=episode_plan.learner_team_id,
                opponent_source=episode_plan.opponent_source,
                history=history,
                last_turn=history[-1] if history else None,
                terminal_reason=terminal_reason,
            ),
        )

        metrics = tracker.finalize(winner=engine.state.winner)
        rollout_episode = RolloutEpisode(
            episode_id=episode_id,
            winner=engine.state.winner,
            turns=engine.state.turn_index,
            terminal_reason=terminal_reason,
            metrics=metrics.to_dict(),
            records=records,
            event_log_path=str(event_log_path),
            learner_team_id=episode_plan.learner_team_id,
            team_models=dict(team_models),
            opponent_source=episode_plan.opponent_source,
        )
        results.append(rollout_episode)
        if on_episode_finished is not None:
            on_episode_finished(rollout_episode)

    return results


def _emit_rollout_snapshot(
    *,
    callback: Callable[[dict[str, Any]], None] | None,
    payload: dict[str, Any],
) -> None:
    """Emit rollout snapshot.
    
    Args:
        callback: Mapping that provides callback data.
        payload: Structured payload consumed by this routine.
    """
    if callback is None:
        return
    try:
        callback(payload)
    except Exception:
        # UI streaming must not break training rollouts.
        return


def _role_intent_message(
    *,
    from_role: Role,
    to_role: Role,
    proposal: RoleProposal,
    kind: str,
) -> dict[str, Any]:
    """Build a same-turn role-intent message for teammate observations.

    Args:
        from_role: Sender role for this synthetic inbox message.
        to_role: Receiver role for this synthetic inbox message.
        proposal: Proposal used to derive intent payload.
        kind: Message kind label for downstream intent parsing.

    Returns:
        Mapping payload aligned with message-bus inbox format.
    """
    intent_payload = {
        "action_type": proposal.action.action_type.value,
        "payload": dict(proposal.action.payload),
    }
    return {
        "from_role": from_role.value,
        "to_role": to_role.value,
        "kind": kind,
        "content": json.dumps(intent_payload, separators=(",", ":"), sort_keys=True),
    }


def _build_rollout_snapshot(
    *,
    status: str,
    episode_id: int,
    engine: GameEngine,
    bus: MessageBus,
    max_turns: int,
    team_boat_names: dict[str, str],
    team_models: dict[str, str],
    learner_team_id: str | None,
    opponent_source: str | None,
    history: list[dict[str, Any]],
    last_turn: dict[str, Any] | None,
    terminal_reason: str | None,
) -> dict[str, Any]:
    """Build rollout snapshot.
    
    Args:
        status: Status used by this routine.
        episode_id: Numeric identifier for the episode.
        engine: Game engine instance that owns mutable game state.
        bus: Message bus instance used to read and publish role messages.
        max_turns: Max turns used by this routine.
        team_boat_names: Mapping that provides team boat names data.
        team_models: Mapping from team IDs to resolved model identifiers.
        learner_team_id: Identifier for the learner team entity.
        opponent_source: Opponent source used by this routine.
        history: Collection of history values.
        last_turn: Mapping that provides last turn data.
        terminal_reason: Terminal reason used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    return {
        "status": status,
        "match_id": None,
        "episode_id": episode_id,
        "turn_index": engine.state.turn_index,
        "active_team_id": engine.active_team_id,
        "winner": engine.state.winner,
        "terminal_reason": terminal_reason,
        "max_turns": max_turns,
        "board_state": _rollout_board_state(
            engine=engine,
            team_boat_names=team_boat_names,
        ),
        "cards": _rollout_spectator_cards(engine=engine, bus=bus),
        "last_turn": copy.deepcopy(last_turn),
        "history": copy.deepcopy(history),
        "rollout_meta": {
            "episode_id": episode_id,
            "learner_team_id": learner_team_id,
            "opponent_source": opponent_source,
            "team_models": dict(team_models),
        },
    }


def _rollout_team_boat_names(
    *,
    episode_plan: RolloutEpisodePlan,
) -> dict[str, str]:
    """Handle rollout team boat names.
    
    Args:
        episode_plan: Episode plan used by this routine.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    names: dict[str, str] = {}
    for team_id in TEAM_IDS:
        if team_id == episode_plan.learner_team_id:
            names[team_id] = f"{team_id.title()} Learner"
            continue
        source = episode_plan.opponent_source.replace("_", " ").title()
        names[team_id] = f"{team_id.title()} Opponent ({source})"
    return names


def _rollout_board_state(
    *,
    engine: GameEngine,
    team_boat_names: dict[str, str],
) -> dict[str, Any]:
    """Handle rollout board state.
    
    Args:
        engine: Game engine instance that owns mutable game state.
        team_boat_names: Mapping that provides team boat names data.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    teams: dict[str, Any] = {}
    for team_id, team in engine.state.teams.items():
        teams[team_id] = {
            "boat_name": team_boat_names.get(team_id, f"{team_id.title()} Boat"),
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
                for direction in ("W", "N", "S", "E")
            },
            "engineer_blocked_systems": sorted(list(team.engineer_blocked_systems)),
        }
    return {
        "turn_index": engine.state.turn_index,
        "active_team_id": engine.active_team_id,
        "forced_turn_team_id": engine.state.forced_turn_team_id,
        "forced_turns_remaining": engine.state.forced_turns_remaining,
        "first_contact_turn": engine.state.first_contact_turn,
        "team_boat_names": dict(team_boat_names),
        "teams": teams,
    }


def _rollout_spectator_cards(
    *,
    engine: GameEngine,
    bus: MessageBus,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Handle rollout spectator cards.
    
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

"""Application logic for sonar_llm.orchestrator.runner.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sonar_llm.agents.role_agent import RoleAgent
from sonar_llm.comms import MessageBus
from sonar_llm.eval.tracker import EpisodeMetrics, EpisodeTracker
from sonar_llm.game.engine import GameEngine
from sonar_llm.orchestrator.arbiter import Arbiter, ArbiterDecision
from sonar_llm.orchestrator.turn_graph import TurnGraphExecutor
from sonar_llm.types import Role, RoleProposal


@dataclass
class EpisodeResult:
    """Capture episode outcome data.
    
    Attributes:
        episode_id: Numeric identifier for the episode.
        winner: Winning team identifier, or None for a draw.
        turns: Turns used by this routine.
        terminal_reason: Terminal reason used by this routine.
        metrics: Metrics used by this routine.
        artifacts: Mapping that provides artifacts data.
    """
    episode_id: int
    winner: str | None
    turns: int
    terminal_reason: str
    metrics: EpisodeMetrics
    artifacts: dict[str, str]


class EpisodeRunner:
    """Represent episode runner.
    """
    def __init__(
        self,
        *,
        engine: GameEngine,
        agents_by_team: dict[str, dict[Role, RoleAgent]],
        output_dir: Path,
        max_turns: int,
        arbiter: Arbiter | None = None,
    ) -> None:
        """Initialize a EpisodeRunner instance.
        
        Args:
            engine: Game engine instance that owns mutable game state.
            agents_by_team: Mapping that provides agents by team data.
            output_dir: Filesystem path for output dir.
            max_turns: Max turns used by this routine.
            arbiter: Arbiter used by this routine.
        """
        self._engine = engine
        self._agents_by_team = agents_by_team
        self._output_dir = output_dir
        self._max_turns = max_turns
        self._arbiter = arbiter or Arbiter()

    def run_episode(self, episode_id: int) -> EpisodeResult:
        """Run episode.
        
        Args:
            episode_id: Numeric identifier for the episode.
        
        Returns:
            Computed value produced by the routine.
        
        Notes:
            Important flow: this routine coordinates `EpisodeTracker`, `MessageBus`, `mkdir` to
            keep validation, transformation, and state updates aligned.
        """
        tracker = EpisodeTracker(episode_id=episode_id)
        bus = MessageBus()

        episode_dir = self._output_dir / f"episode_{episode_id:03d}"
        episode_dir.mkdir(parents=True, exist_ok=True)
        log_path = episode_dir / "events.jsonl"

        with log_path.open("w", encoding="utf-8") as log_file:
            turn_executor = TurnGraphExecutor(
                engine=self._engine,
                agents_by_team=self._agents_by_team,
                bus=bus,
                arbiter=self._arbiter,
            )
            for _ in range(self._max_turns):
                if self._engine.state.winner is not None:
                    break

                turn_state = turn_executor.run_turn()
                team_id = turn_state["team_id"]
                proposals = turn_state["proposals"]
                decision = turn_state["decision"]
                outcome_events = turn_state["outcome_events"]

                tracker.record_turn(
                    proposals=proposals,
                    decision=decision,
                    state_first_contact_turn=self._engine.state.first_contact_turn,
                )
                log_file.write(
                    json.dumps(
                        _turn_event(
                            team_id=team_id,
                            turn_index=self._engine.state.turn_index - 1,
                            proposals=proposals,
                            decision=decision,
                            outcome=outcome_events,
                            winner=self._engine.state.winner,
                        )
                    )
                    + "\n"
                )

        winner = self._engine.state.winner
        terminal_reason = self._engine.state.terminal_reason or "max_turns_reached"
        metrics = tracker.finalize(winner=winner)
        metrics_path = episode_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")
        return EpisodeResult(
            episode_id=episode_id,
            winner=winner,
            turns=self._engine.state.turn_index,
            terminal_reason=terminal_reason,
            metrics=metrics,
            artifacts={"events_jsonl": str(log_path), "metrics_json": str(metrics_path)},
        )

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
            "actions": [
                {
                    "role": action.role.value,
                    "action_type": action.action_type.value,
                    "payload": action.payload,
                }
                for action in decision.actions
            ],
        },
        "outcome_events": outcome,
        "winner": winner,
    }

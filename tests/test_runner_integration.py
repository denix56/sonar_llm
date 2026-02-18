"""Test coverage for runner integration behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sonar_llm.game.engine import ROLES, TEAM_IDS, GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.orchestrator.runner import EpisodeRunner
from sonar_llm.types import ActionSpec, ActionType, Role, RoleObservation, RoleProposal


@dataclass
class _FakeAgent:
    """Represent fake agent.
    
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
        """
        if self.role == Role.CAPTAIN:
            action = ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={})
        else:
            action = ActionSpec(role=self.role, action_type=ActionType.NOOP, payload={})
        return RoleProposal(role=self.role, action=action, outgoing_messages=[], raw_text="{}")

    def resolve_conflicts(self, **_: object) -> list[ActionSpec]:
        """Validate that resolve conflicts.
        
        Args:
            **_: Additional keyword arguments passed through to the implementation.
        
        Returns:
            Ordered collection produced by this routine.
        """
        return [ActionSpec(role=Role.CAPTAIN, action_type=ActionType.SURFACE, payload={})]


def _agent_team() -> dict[Role, _FakeAgent]:
    """Validate that agent team.
    
    Returns:
        Mapping that contains the computed result payload.
    """
    return {role: _FakeAgent(role=role) for role in ROLES}


def test_episode_runner_completes_and_writes_artifacts(tmp_path: Path) -> None:
    """Validate that episode runner completes and writes artifacts.
    
    Args:
        tmp_path: Filesystem path for tmp path.
    """
    engine = GameEngine(game_map=GameMap.from_config(8, 8, []), seed=5)
    agents_by_team = {team_id: _agent_team() for team_id in TEAM_IDS}
    runner = EpisodeRunner(
        engine=engine,
        agents_by_team=agents_by_team,  # type: ignore[arg-type]
        output_dir=tmp_path,
        max_turns=4,
    )

    result = runner.run_episode(episode_id=1)

    assert result.turns == 4
    assert result.terminal_reason == "max_turns_reached"
    assert Path(result.artifacts["events_jsonl"]).exists()
    assert Path(result.artifacts["metrics_json"]).exists()


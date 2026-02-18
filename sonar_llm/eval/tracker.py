"""Application logic for sonar_llm.eval.tracker.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Any

from sonar_llm.orchestrator.arbiter import ArbiterDecision
from sonar_llm.types import Role, RoleProposal


@dataclass
class EpisodeMetrics:
    """Represent episode metrics.
    
    Attributes:
        episode_id: Numeric identifier for the episode.
        winner: Winning team identifier, or None for a draw.
        turns: Turns used by this routine.
        illegal_proposals_by_role: Mapping that provides illegal proposals by role data.
        arbiter_intervention_rate: Arbiter intervention rate used by this routine.
        captain_tiebreak_rate: Captain tiebreak rate used by this routine.
        message_volume_by_role: Mapping that provides message volume by role data.
        message_consistency_score: Message consistency score used by this routine.
        first_contact_turn: First contact turn used by this routine.
    """
    episode_id: int
    winner: str | None
    turns: int
    illegal_proposals_by_role: dict[str, int]
    arbiter_intervention_rate: float
    captain_tiebreak_rate: float
    message_volume_by_role: dict[str, int]
    message_consistency_score: float
    first_contact_turn: int | None

    def to_dict(self) -> dict[str, Any]:
        """Handle to dict.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return asdict(self)


@dataclass
class EpisodeTracker:
    """Represent episode tracker.
    
    Attributes:
        episode_id: Numeric identifier for the episode.
        total_turns: Total turns used by this routine.
        intervention_turns: Intervention turns used by this routine.
        captain_tiebreak_turns: Captain tiebreak turns used by this routine.
        illegal_proposals_by_role: Illegal proposals by role used by this routine.
        message_volume_by_role: Message volume by role used by this routine.
        consistency_hits: Consistency hits used by this routine.
        consistency_total: Consistency total used by this routine.
        first_contact_turn: First contact turn used by this routine.
    """
    episode_id: int
    total_turns: int = 0
    intervention_turns: int = 0
    captain_tiebreak_turns: int = 0
    illegal_proposals_by_role: Counter[str] = field(default_factory=Counter)
    message_volume_by_role: Counter[str] = field(default_factory=Counter)
    consistency_hits: int = 0
    consistency_total: int = 0
    first_contact_turn: int | None = None

    def record_turn(
        self,
        proposals: list[RoleProposal],
        decision: ArbiterDecision,
        state_first_contact_turn: int | None,
    ) -> None:
        """Handle record turn.
        
        Args:
            proposals: Role proposals considered for arbitration.
            decision: Decision used by this routine.
            state_first_contact_turn: State first contact turn used by this routine.
        
        Notes:
            Important flow: this routine coordinates `len`, `_proposal_consistent`, `get` to
            keep validation, transformation, and state updates aligned.
        """
        self.total_turns += 1
        if decision.resolution_source != "direct":
            self.intervention_turns += 1
        if decision.resolution_source in {"captain_tiebreak", "fallback"}:
            self.captain_tiebreak_turns += 1

        accepted_by_role = {
            action.role.value: (action.action_type.value, dict(action.payload))
            for action in decision.actions
        }
        for proposal in proposals:
            self.message_volume_by_role[proposal.role.value] += len(proposal.outgoing_messages)
            self.consistency_total += 1
            if _proposal_consistent(proposal):
                self.consistency_hits += 1

            accepted = accepted_by_role.get(proposal.role.value)
            proposed = (proposal.action.action_type.value, dict(proposal.action.payload))
            if proposal.parse_error or accepted != proposed:
                self.illegal_proposals_by_role[proposal.role.value] += 1

        if self.first_contact_turn is None and state_first_contact_turn is not None:
            self.first_contact_turn = state_first_contact_turn

    def finalize(self, winner: str | None) -> EpisodeMetrics:
        """Finalize the requested result.
        
        Args:
            winner: Winning team identifier, or None for a draw.
        
        Returns:
            Computed value produced by the routine.
        """
        turns = max(self.total_turns, 1)
        consistency_score = (
            self.consistency_hits / self.consistency_total if self.consistency_total else 1.0
        )
        return EpisodeMetrics(
            episode_id=self.episode_id,
            winner=winner,
            turns=self.total_turns,
            illegal_proposals_by_role=dict(self.illegal_proposals_by_role),
            arbiter_intervention_rate=self.intervention_turns / turns,
            captain_tiebreak_rate=self.captain_tiebreak_turns / turns,
            message_volume_by_role=dict(self.message_volume_by_role),
            message_consistency_score=consistency_score,
            first_contact_turn=self.first_contact_turn,
        )


def _proposal_consistent(proposal: RoleProposal) -> bool:
    """Handle proposal consistent.
    
    Args:
        proposal: Proposal used by this routine.
    
    Returns:
        True when the condition holds; otherwise False.
    """
    if not proposal.outgoing_messages:
        return True
    action_key = proposal.action.action_type.value
    merged = " ".join(message.content.lower() for message in proposal.outgoing_messages)
    return action_key in merged or action_key == "noop"


@dataclass
class RunSummary:
    """Represent run summary.
    
    Attributes:
        episodes: Episodes used by this routine.
        win_rate_by_team: Mapping that provides win rate by team data.
        mean_turns_to_terminal: Mean turns to terminal used by this routine.
        illegal_proposal_rate_by_role: Mapping that provides illegal proposal rate by role data.
        mean_arbiter_intervention_rate: Mean arbiter intervention rate used by this routine.
        mean_captain_tiebreak_rate: Mean captain tiebreak rate used by this routine.
        mean_message_consistency_score: Mean message consistency score used by this routine.
        mean_first_contact_turn: Mean first contact turn used by this routine.
    """
    episodes: int
    win_rate_by_team: dict[str, float]
    mean_turns_to_terminal: float
    illegal_proposal_rate_by_role: dict[str, float]
    mean_arbiter_intervention_rate: float
    mean_captain_tiebreak_rate: float
    mean_message_consistency_score: float
    mean_first_contact_turn: float | None

    def to_dict(self) -> dict[str, Any]:
        """Handle to dict.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return asdict(self)


def summarize_run(episode_metrics: list[EpisodeMetrics], team_ids: list[str]) -> RunSummary:
    """Summarize run.
    
    Args:
        episode_metrics: Collection of episode metrics values.
        team_ids: Identifiers for team values.
    
    Returns:
        Computed value produced by the routine.
    
    Raises:
        ValueError: If provided values are malformed or out of the accepted range.
    
    Notes:
        Important flow: this routine coordinates `len`, `Counter`, `sum` to keep validation,
        transformation, and state updates aligned.
    """
    episodes = len(episode_metrics)
    if episodes == 0:
        raise ValueError("No episode metrics provided.")

    wins = Counter(metric.winner for metric in episode_metrics if metric.winner is not None)
    total_turns = sum(metric.turns for metric in episode_metrics)
    per_role_illegal = Counter[str]()
    for metric in episode_metrics:
        per_role_illegal.update(metric.illegal_proposals_by_role)

    win_rate_by_team = {team_id: wins[team_id] / episodes for team_id in team_ids}
    illegal_proposal_rate_by_role = {
        role.value: per_role_illegal[role.value] / max(total_turns, 1)
        for role in Role
    }

    contacts = [metric.first_contact_turn for metric in episode_metrics if metric.first_contact_turn is not None]
    mean_first_contact_turn = mean(contacts) if contacts else None

    return RunSummary(
        episodes=episodes,
        win_rate_by_team=win_rate_by_team,
        mean_turns_to_terminal=mean(metric.turns for metric in episode_metrics),
        illegal_proposal_rate_by_role=illegal_proposal_rate_by_role,
        mean_arbiter_intervention_rate=mean(metric.arbiter_intervention_rate for metric in episode_metrics),
        mean_captain_tiebreak_rate=mean(metric.captain_tiebreak_rate for metric in episode_metrics),
        mean_message_consistency_score=mean(metric.message_consistency_score for metric in episode_metrics),
        mean_first_contact_turn=mean_first_contact_turn,
    )

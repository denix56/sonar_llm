"""Application logic for sonar_llm.orchestrator.turn_graph.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from uuid import uuid4
from typing import Any, TypedDict, cast

from langgraph.graph import END, START, StateGraph

from sonar_llm.agents.role_agent import RoleAgent
from sonar_llm.comms import MessageBus
from sonar_llm.game.engine import ROLES, GameEngine
from sonar_llm.game.rules import legal_hints_for_team
from sonar_llm.game.visibility import build_role_observation
from sonar_llm.orchestrator.arbiter import Arbiter, ArbiterDecision
from sonar_llm.types import Role, RoleProposal


class TurnGraphState(TypedDict, total=False):
    """Represent state for turn graph.
    
    Attributes:
        team_id: Identifier of the team this operation targets.
        proposals: Role proposals considered for arbitration.
        decision: Decision used by this routine.
        outcome_events: Collection of outcome events values.
        winner: Winning team identifier, or None for a draw.
        turn_memory: Collection of turn memory values.
        graph_turn_index: Graph turn index used by this routine.
    """
    team_id: str
    proposals: list[RoleProposal]
    decision: ArbiterDecision
    outcome_events: list[dict[str, Any]]
    winner: str | None
    turn_memory: list[dict[str, Any]]
    graph_turn_index: int


class TurnGraphExecutor:
    """Represent turn graph executor.
    
    This class concentrates behavior that is reused by multiple callers and keeps related state
    transitions in one place.
    """
    def __init__(
        self,
        *,
        engine: GameEngine,
        agents_by_team: dict[str, dict[Role, RoleAgent]],
        bus: MessageBus,
        arbiter: Arbiter,
        graph_thread_id: str | None = None,
        memory_limit: int = 24,
    ) -> None:
        """Initialize a TurnGraphExecutor instance.
        
        Args:
            engine: Game engine instance that owns mutable game state.
            agents_by_team: Mapping that provides agents by team data.
            bus: Message bus instance used to read and publish role messages.
            arbiter: Arbiter used by this routine.
            graph_thread_id: Identifier for the graph thread entity.
            memory_limit: Memory limit used by this routine.
        """
        self._engine = engine
        self._agents_by_team = agents_by_team
        self._bus = bus
        self._arbiter = arbiter
        self._graph_thread_id = graph_thread_id or f"match-{uuid4().hex}"
        self._memory_limit = max(1, int(memory_limit))
        self._graph = self._build_graph()

    def run_turn(self) -> TurnGraphState:
        """Run turn.
        
        Returns:
            Computed value produced by the routine.
        """
        result = self._graph.invoke(
            {},
            config={"configurable": {"thread_id": self._graph_thread_id}},
        )
        return cast(TurnGraphState, result)

    def _build_graph(self) -> Any:
        """Build graph.
        
        Returns:
            Computed value produced by the routine.
        """
        graph = StateGraph(TurnGraphState)
        graph.add_node("collect_proposals", self._node_collect_proposals)
        graph.add_node("resolve_turn", self._node_resolve_turn)
        graph.add_node("apply_turn", self._node_apply_turn)

        graph.add_edge(START, "collect_proposals")
        graph.add_edge("collect_proposals", "resolve_turn")
        graph.add_edge("resolve_turn", "apply_turn")
        graph.add_edge("apply_turn", END)
        try:
            from langgraph.checkpoint.memory import MemorySaver

            return graph.compile(checkpointer=MemorySaver())
        except Exception:
            return graph.compile()

    def _node_collect_proposals(self, state: TurnGraphState) -> TurnGraphState:
        """Handle node collect proposals.
        
        Args:
            state: Mutable state object passed through the workflow.
        
        Returns:
            Computed value produced by the routine.
        """
        team_id = self._engine.active_team_id
        agents = self._agents_by_team[team_id]
        turn_memory = list(state.get("turn_memory", []))
        inbox_by_role = {
            role: self._bus.drain_inbox(team_id=team_id, role=role)
            for role in ROLES
        }
        observations: dict[Role, Any] = {}
        captain_observation = build_role_observation(
            game_state=self._engine.state,
            team_id=team_id,
            role=Role.CAPTAIN,
            message_inbox=list(inbox_by_role.get(Role.CAPTAIN, [])),
        )
        observations[Role.CAPTAIN] = captain_observation
        captain_proposal = agents[Role.CAPTAIN].propose(captain_observation)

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
            game_state=self._engine.state,
            team_id=team_id,
            role=Role.ENGINEER,
            message_inbox=engineer_inbox,
        )
        observations[Role.ENGINEER] = engineer_observation
        engineer_proposal = agents[Role.ENGINEER].propose(engineer_observation)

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
                game_state=self._engine.state,
                team_id=team_id,
                role=role,
                message_inbox=role_inbox,
            )

        with ThreadPoolExecutor(max_workers=len(parallel_roles)) as executor:
            future_by_role = {
                role: executor.submit(agents[role].propose, observations[role])
                for role in parallel_roles
            }

        proposals_by_role: dict[Role, RoleProposal] = {
            Role.CAPTAIN: captain_proposal,
            Role.ENGINEER: engineer_proposal,
        }
        for role in parallel_roles:
            proposals_by_role[role] = future_by_role[role].result()
        proposals = [proposals_by_role[role] for role in ROLES]
        return {
            "team_id": team_id,
            "proposals": proposals,
            "turn_memory": turn_memory,
            "graph_turn_index": int(state.get("graph_turn_index", 0)),
        }

    def _node_resolve_turn(self, state: TurnGraphState) -> TurnGraphState:
        """Handle node resolve turn.
        
        Args:
            state: Mutable state object passed through the workflow.
        
        Returns:
            Computed value produced by the routine.
        """
        team_id = state["team_id"]
        proposals = state["proposals"]
        legal_hints = legal_hints_for_team(self._engine.state, team_id)
        team_agents = self._agents_by_team[team_id]
        decision = self._arbiter.resolve_turn(
            game_state=self._engine.state,
            team_id=team_id,
            proposals=proposals,
            captain_agent=team_agents[Role.CAPTAIN],
            legal_hints=legal_hints,
        )
        return {"decision": decision}

    def _node_apply_turn(self, state: TurnGraphState) -> TurnGraphState:
        """Handle node apply turn.
        
        Args:
            state: Mutable state object passed through the workflow.
        
        Returns:
            Computed value produced by the routine.
        
        Notes:
            Important flow: this routine coordinates `apply_team_turn`, `advance_team_turn`,
            `opposing_team_id` to keep validation, transformation, and state updates aligned.
        """
        team_id = state["team_id"]
        proposals = state["proposals"]
        decision = state["decision"]

        for proposal in proposals:
            self._bus.stage_outgoing(
                team_id=team_id,
                from_role=proposal.role,
                messages=proposal.outgoing_messages,
            )

        outcome = self._engine.apply_team_turn(team_id=team_id, actions=decision.actions)
        self._bus.advance_team_turn(team_id)
        enemy_team_id = self._engine.state.opposing_team_id(team_id)
        for notification in _enemy_notifications(events=outcome.events):
            self._bus.broadcast_system_message(
                team_id=enemy_team_id,
                kind=notification["kind"],
                content=notification["content"],
            )
        memory_entry = {
            "team_id": team_id,
            "outcome_events": list(outcome.events),
            "winner": outcome.winner,
            "resolution_source": decision.resolution_source,
        }
        turn_memory = _append_turn_memory(
            prior=state.get("turn_memory"),
            entry=memory_entry,
            limit=self._memory_limit,
        )
        graph_turn_index = int(state.get("graph_turn_index", 0)) + 1
        return {
            "outcome_events": outcome.events,
            "winner": outcome.winner,
            "turn_memory": turn_memory,
            "graph_turn_index": graph_turn_index,
        }


def _role_intent_message(
    *,
    from_role: Role,
    to_role: Role,
    proposal: RoleProposal,
    kind: str,
) -> dict[str, Any]:
    """Build a lightweight role-intent inbox message for same-turn coordination.

    Args:
        from_role: Sender role for this synthetic inbox message.
        to_role: Receiver role for this synthetic inbox message.
        proposal: Proposal used to derive intent payload.
        kind: Message kind label for downstream intent parsing.

    Returns:
        Mapping payload that mirrors message-bus inbox entries.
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


def _enemy_notifications(*, events: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Handle enemy notifications.
    
    Args:
        events: Event stream emitted during turn or episode progression.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `any`, `_self_damage_total`, `append` to keep
        validation, transformation, and state updates aligned.
    """
    notifications: list[dict[str, str]] = []
    if any(str(event.get("type", "")) == "mine_placed" for event in events):
        notifications.append(
            {
                "kind": "enemy_mine_deployed",
                "content": "Enemy deployed a mine.",
            }
        )

    self_damage = _self_damage_total(events=events)
    if self_damage > 0:
        notifications.append(
            {
                "kind": "enemy_self_damage",
                "content": f"Enemy suffered self-inflicted damage (-{self_damage} HP).",
            }
        )
    return notifications


def _self_damage_total(*, events: list[dict[str, Any]]) -> int:
    """Handle self damage total.
    
    Args:
        events: Event stream emitted during turn or episode progression.
    
    Returns:
        Computed value produced by the routine.
    
    Notes:
        Important flow: this routine coordinates `str`, `get`, `max` to keep validation,
        transformation, and state updates aligned.
    """
    total = 0
    for event in events:
        event_type = str(event.get("type", ""))
        if event_type in {"torpedo", "mine_triggered"}:
            try:
                total += max(0, int(event.get("self_damage", 0)))
            except (TypeError, ValueError):
                continue
            continue
        if event_type == "engineer_damage":
            total += 1
    return total


def _append_turn_memory(
    *,
    prior: list[dict[str, Any]] | None,
    entry: dict[str, Any],
    limit: int,
) -> list[dict[str, Any]]:
    """Handle append turn memory.
    
    Args:
        prior: Collection of prior values.
        entry: Mapping that provides entry data.
        limit: Limit used by this routine.
    
    Returns:
        Ordered collection produced by this routine.
    """
    history = list(prior or [])
    history.append(entry)
    max_items = max(1, int(limit))
    if len(history) > max_items:
        history = history[-max_items:]
    return history

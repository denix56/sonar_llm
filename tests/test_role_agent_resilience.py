from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from sonar_llm.agents.role_agent import RoleAgent
from sonar_llm.agents.vllm_client import SamplingParams
from sonar_llm.types import ActionSpec, ActionType, Role, RoleObservation, RoleProposal


@dataclass
class _FailingClient:
    error_message: str = "structured-output-failed"

    def chat(self, **_: Any) -> str:
        raise RuntimeError(self.error_message)


def _observation_for(role: Role) -> RoleObservation:
    return RoleObservation(
        team_id="blue",
        role=role,
        turn=0,
        visible_state={"team": {}},
        message_inbox=[],
        legal_hints={role.value: {"action_types": []}},
    )


def test_propose_returns_noop_when_model_call_fails() -> None:
    agent = RoleAgent(
        team_id="blue",
        role=Role.FIRST_MATE,
        model="dummy-model",
        client=_FailingClient(),
        sampling=SamplingParams(),
    )

    proposal = agent.propose(_observation_for(Role.FIRST_MATE))
    assert proposal.action.action_type == ActionType.NOOP
    assert proposal.parse_error is not None
    assert proposal.parse_error.startswith("proposal_generation_failed:")


def test_resolve_conflicts_returns_noop_when_model_call_fails() -> None:
    agent = RoleAgent(
        team_id="blue",
        role=Role.CAPTAIN,
        model="dummy-model",
        client=_FailingClient(),
        sampling=SamplingParams(),
    )

    actions = agent.resolve_conflicts(
        game_snapshot={},
        candidate_proposals=[],
        validation_errors=["invalid"],
        legal_hints={},
    )
    assert len(actions) == 1
    assert actions[0].role == Role.CAPTAIN
    assert actions[0].action_type == ActionType.NOOP


@dataclass
class _CapturingClient:
    last_messages: list[dict[str, Any]] | None = None

    def chat(self, **kwargs: Any) -> str:
        self.last_messages = kwargs.get("messages")
        return '{"actions":[{"role":"captain","action_type":"move","payload":{"direction":"N"}}]}'


def test_resolve_conflicts_sends_flat_candidate_proposal_shape() -> None:
    client = _CapturingClient()
    agent = RoleAgent(
        team_id="blue",
        role=Role.CAPTAIN,
        model="dummy-model",
        client=client,
        sampling=SamplingParams(),
    )
    candidate = RoleProposal(
        role=Role.FIRST_MATE,
        action=ActionSpec(
            role=Role.FIRST_MATE,
            action_type=ActionType.CHARGE_SYSTEM,
            payload={"system": "torpedo"},
        ),
    )

    actions = agent.resolve_conflicts(
        game_snapshot={},
        candidate_proposals=[candidate],
        validation_errors=[],
        legal_hints={},
    )

    assert actions
    assert client.last_messages is not None
    payload = json.loads(client.last_messages[-1]["content"])
    proposal = payload["candidate_proposals"][0]
    assert proposal["role"] == "first_mate"
    assert proposal["action_type"] == "charge_system"
    assert proposal["payload"] == {"system": "torpedo"}
    assert "action" not in proposal

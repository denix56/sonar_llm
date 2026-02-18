"""Application logic for sonar_llm.agents.schemas.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProposalActionSchema(BaseModel):
    """Represent proposal action schema.
    
    Attributes:
        model_config: Model config used by this routine.
        action_type: Action type used by this routine.
        payload: Structured payload consumed by this routine.
    """
    model_config = ConfigDict(extra="ignore")

    action_type: str
    payload: dict[str, Any] = Field(default_factory=dict)


class ProposalMessageSchema(BaseModel):
    """Represent proposal message schema.
    
    Attributes:
        model_config: Model config used by this routine.
        to_role: To role used by this routine.
        kind: Kind used by this routine.
        content: Content used by this routine.
    """
    model_config = ConfigDict(extra="ignore")

    to_role: str
    kind: str
    content: str


class RoleProposalSchema(BaseModel):
    """Represent role proposal schema.
    
    Attributes:
        model_config: Model config used by this routine.
        action: Action payload for the current operation.
        outgoing_messages: Collection of outgoing messages values.
    """
    model_config = ConfigDict(extra="ignore")

    action: ProposalActionSchema
    outgoing_messages: list[ProposalMessageSchema] = Field(default_factory=list)


class CaptainResolutionActionSchema(BaseModel):
    """Represent captain resolution action schema.
    
    Attributes:
        model_config: Model config used by this routine.
        role: Role identifier used to select prompts or routing behavior.
        action_type: Action type used by this routine.
        payload: Structured payload consumed by this routine.
    """
    model_config = ConfigDict(extra="ignore")

    role: str
    action_type: str
    payload: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalize_nested_action_shape(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        normalized = dict(raw)
        nested_action = normalized.get("action")
        if isinstance(nested_action, dict):
            if "action_type" not in normalized and "action_type" in nested_action:
                normalized["action_type"] = nested_action.get("action_type")
            if "payload" not in normalized and "payload" in nested_action:
                nested_payload = nested_action.get("payload")
                if isinstance(nested_payload, dict):
                    normalized["payload"] = nested_payload
        return normalized


class CaptainResolutionSchema(BaseModel):
    """Represent captain resolution schema.
    
    Attributes:
        model_config: Model config used by this routine.
        actions: Actions involved in this operation.
    """
    model_config = ConfigDict(extra="ignore")

    actions: list[CaptainResolutionActionSchema] = Field(default_factory=list)

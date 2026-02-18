"""Application logic for sonar_llm.rl.dataset.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class SFTExample:
    """Represent sft example.
    
    Attributes:
        episode_id: Numeric identifier for the episode.
        turn_index: Current turn index used for temporal filtering.
        team_id: Identifier of the team this operation targets.
        role: Role identifier used to select prompts or routing behavior.
        prompt: Prompt used by this routine.
        completion: Completion used by this routine.
        reward: Reward used by this routine.
        metadata: Mapping that provides metadata data.
    """
    episode_id: int
    turn_index: int
    team_id: str
    role: str
    prompt: str
    completion: str
    reward: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Handle to dict.
        
        Returns:
            Mapping that contains the computed result payload.
        """
        return asdict(self)


def write_sft_dataset(path: Path, examples: list[SFTExample]) -> None:
    """Write sft dataset.
    
    Args:
        path: Filesystem path for reading or writing artifacts.
        examples: Collection of examples values.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_dict(), ensure_ascii=True) + "\n")


def read_sft_dataset(path: Path) -> list[SFTExample]:
    """Read sft dataset.
    
    Args:
        path: Filesystem path for reading or writing artifacts.
    
    Returns:
        Ordered collection produced by this routine.
    
    Notes:
        Important flow: this routine coordinates `open`, `strip`, `loads` to keep validation,
        transformation, and state updates aligned.
    """
    examples: list[SFTExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                continue
            examples.append(
                SFTExample(
                    episode_id=int(payload.get("episode_id", 0)),
                    turn_index=int(payload.get("turn_index", 0)),
                    team_id=str(payload.get("team_id", "")),
                    role=str(payload.get("role", "")),
                    prompt=str(payload.get("prompt", "")),
                    completion=str(payload.get("completion", "")),
                    reward=float(payload.get("reward", 0.0)),
                    metadata=dict(payload.get("metadata", {})),
                )
            )
    return examples


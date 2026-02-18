"""Test coverage for rl dataset behavior.
"""

from __future__ import annotations

import json

from sonar_llm.rl.dataset import SFTExample, read_sft_dataset, write_sft_dataset


def test_write_and_read_sft_dataset_round_trip(tmp_path) -> None:
    """Validate that write and read sft dataset round trip.
    
    Args:
        tmp_path: Tmp path used by this routine.
    """
    examples = [
        SFTExample(
            episode_id=11,
            turn_index=2,
            team_id="blue",
            role="captain",
            prompt="PROMPT_1",
            completion='{"action":"move"}',
            reward=1.25,
            metadata={"notes": "caf\u00e9", "turn": 2},
        ),
        SFTExample(
            episode_id=11,
            turn_index=3,
            team_id="red",
            role="engineer",
            prompt="PROMPT_2",
            completion='{"action":"mark_breakdown"}',
            reward=-0.5,
            metadata={"errors": 1},
        ),
    ]
    path = tmp_path / "datasets" / "sft.jsonl"

    write_sft_dataset(path, examples)
    loaded = read_sft_dataset(path)

    assert loaded == examples
    raw = path.read_text(encoding="utf-8")
    assert "\\u00e9" in raw


def test_read_sft_dataset_skips_blanks_and_non_object_json(tmp_path) -> None:
    """Validate that read sft dataset skips blanks and non object json.
    
    Args:
        tmp_path: Tmp path used by this routine.
    
    Notes:
        Important flow: this routine coordinates `write_text`, `read_sft_dataset`, `len` to keep
        validation, transformation, and state updates aligned.
    """
    path = tmp_path / "sft.jsonl"
    payload = {
        "episode_id": "2",
        "turn_index": "7",
        "team_id": "blue",
        "role": "captain",
        "prompt": "P",
        "completion": "C",
        "reward": "1.5",
        "metadata": {"seen": True},
    }
    path.write_text(
        "\n"
        + json.dumps([1, 2, 3])
        + "\n"
        + json.dumps(payload)
        + "\n"
        + json.dumps({})
        + "\n",
        encoding="utf-8",
    )

    loaded = read_sft_dataset(path)

    assert len(loaded) == 2
    assert loaded[0].episode_id == 2
    assert loaded[0].turn_index == 7
    assert loaded[0].reward == 1.5
    assert loaded[0].metadata == {"seen": True}
    assert loaded[1] == SFTExample(
        episode_id=0,
        turn_index=0,
        team_id="",
        role="",
        prompt="",
        completion="",
        reward=0.0,
        metadata={},
    )

"""Test coverage for server cards behavior.
"""

from __future__ import annotations

from sonar_llm.comms import MessageBus
from sonar_llm.game.engine import ROLES, TEAM_IDS, GameEngine
from sonar_llm.game.map import GameMap
from sonar_llm.server import build_spectator_cards
from sonar_llm.types import Message, Role


def test_build_spectator_cards_has_all_teams_and_roles() -> None:
    """Validate that build spectator cards has all teams and roles.
    """
    engine = GameEngine(game_map=GameMap.from_config(10, 10, []), seed=5)
    bus = MessageBus()

    cards = build_spectator_cards(engine=engine, bus=bus)

    assert set(cards.keys()) == set(TEAM_IDS)
    expected_roles = {role.value for role in ROLES}
    for team_id in TEAM_IDS:
        assert set(cards[team_id].keys()) == expected_roles
        assert cards[team_id]["first_mate"]["card_template"] == "first_mate"
        assert cards[team_id]["engineer"]["card_template"] == "engineer"


def test_build_spectator_cards_uses_inbox_without_draining() -> None:
    """Validate that build spectator cards uses inbox without draining.
    """
    engine = GameEngine(game_map=GameMap.from_config(10, 10, []), seed=7)
    bus = MessageBus()
    bus.stage_outgoing(
        team_id="blue",
        from_role=Role.CAPTAIN,
        messages=[Message(to_role=Role.ENGINEER, kind="coord", content="watch warnings")],
    )
    bus.advance_team_turn("blue")

    cards = build_spectator_cards(engine=engine, bus=bus)

    assert cards["blue"]["engineer"]["message_inbox"][0]["content"] == "watch warnings"
    assert len(bus.peek_inbox(team_id="blue", role=Role.ENGINEER)) == 1


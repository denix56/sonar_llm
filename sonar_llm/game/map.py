"""Application logic for sonar_llm.game.map.
"""

from __future__ import annotations

from dataclasses import dataclass

from sonar_llm.types import Position


@dataclass(frozen=True)
class GameMap:
    """Represent game map.
    
    Attributes:
        width: Width used by this routine.
        height: Height used by this routine.
        islands: Islands used by this routine.
    """
    width: int
    height: int
    islands: frozenset[Position]

    def in_bounds(self, pos: Position) -> bool:
        """Handle in bounds.
        
        Args:
            pos: Pos used by this routine.
        
        Returns:
            True when the condition holds; otherwise False.
        """
        return 0 <= pos.x < self.width and 0 <= pos.y < self.height

    def blocked(self, pos: Position) -> bool:
        """Handle blocked.
        
        Args:
            pos: Pos used by this routine.
        
        Returns:
            True when the condition holds; otherwise False.
        """
        return pos in self.islands

    @classmethod
    def from_config(
        cls,
        width: int,
        height: int,
        islands: list[list[int]] | None = None,
    ) -> "GameMap":
        """Handle from config.
        
        Args:
            width: Width used by this routine.
            height: Height used by this routine.
            islands: Collection of islands values.
        
        Returns:
            Computed value produced by the routine.
        """
        island_positions = frozenset(Position(x=i[0], y=i[1]) for i in (islands or []))
        return cls(width=width, height=height, islands=island_positions)


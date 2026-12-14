"""Huma: a Sweepstone player for the Computational Intelligence course.
"""

import sweepstone


class Player(sweepstone.Player):
    NAME = "Huma"
    AUTHOR = "Mohammadreza Mousazadeh"
    POLITO_ID = "s356746"

    def __init__(self) -> None:
        super().__init__()

    def game_start(self, status: sweepstone.Status) -> None:
        pass

    def play(self, status: sweepstone.Status) -> int:
        def score(card: int) -> float:
            captured = sweepstone.determine_capture(status.table, card)
            if captured:
                return sum(status.deck[c] for c in captured)
            # The card stays on the table, where the opponent may take it
            value = status.deck[card]
            return -0.5 * value if value > 0 else 0.0

        # `max` keeps the first of equal cards: the smallest one
        return max(sorted(status.hand), key=score)
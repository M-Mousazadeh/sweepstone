"""Huma: a Sweepstone player for the Computational Intelligence course.
"""

import sweepstone

from huma.engine import Rules, mask_of


class Player(sweepstone.Player):
    NAME = "Huma"
    AUTHOR = "Mohammadreza Mousazadehzarajabad"
    POLITO_ID = "s356746"

    def __init__(self) -> None:
        super().__init__()
        self.rules: Rules | None = None

    def game_start(self, status: sweepstone.Status) -> None:
        self.rules = Rules(status.deck)

    def play(self, status: sweepstone.Status) -> int:
        # A new deck, or `game_start` was missed: build the rules now
        if self.rules is None or len(status.deck) != len(self.rules.values) - 1:
            self.rules = Rules(status.deck)
        rules = self.rules
        table = mask_of(status.table)

        def score(card: int) -> float:
            new_table, points = rules.play(table, card)
            if not (new_table >> card) & 1:
                # The card is not on the table any more: it captured
                return points
            # The card stays on the table, where the opponent may take it
            value = rules.values[card]
            return -0.5 * value if value > 0 else 0.0

        # `max` keeps the first of equal cards: the smallest one
        return max(sorted(status.hand), key=score)
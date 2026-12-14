"""Huma: a Sweepstone player for the Computational Intelligence course.

First version, to set up the repository and check it with the framework of
the course: a one-ply greedy player that plays the card whose capture is
worth the most points.
"""

import sweepstone


class Player(sweepstone.Player):
    NAME = "Huma"
    AUTHOR = "Mohammadreza Mousazadehzarajabad"
    POLITO_ID = "s356746"

    def __init__(self) -> None:
        super().__init__()

    def game_start(self, status: sweepstone.Status) -> None:
        pass

    def play(self, status: sweepstone.Status) -> int:
        def points(card: int) -> int:
            # The captured cards include the played one; empty if no capture
            captured = sweepstone.determine_capture(status.table, card)
            return sum(status.deck[c] for c in captured)

        # `max` keeps the first of equal cards: the smallest one
        return max(sorted(status.hand), key=points)
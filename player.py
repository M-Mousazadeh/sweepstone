"""Huma: a Sweepstone player for the Computational Intelligence course."""

import sweepstone

from huma.belief import Belief, opponent_moves
from huma.engine import Rules, cards_of, mask_of
from huma.params import Params


class Player(sweepstone.Player):
    NAME = "Huma"
    AUTHOR = "Mohammadreza Mousazadehzarajabad"
    POLITO_ID = "s356746"

    PARAMS = Params()

    def __init__(self) -> None:
        super().__init__()
        self.params = self.PARAMS
        self.rules: Rules | None = None
        self.belief: Belief | None = None
        self.initial_hand = 0

    def game_start(self, status: sweepstone.Status) -> None:
        self._new_game(status)

    def _new_game(self, status: sweepstone.Status) -> None:
        self.rules = Rules(status.deck)
        self.belief = Belief(self.rules, self.params)
        # At the start of the game, the hand is the whole deal; if
        # `game_start` was missed, the cards already played are added back
        self.initial_hand = mask_of(status.hand) | mask_of(
            status.history[(len(status.history) % 2) :: 2]
        )

    def play(self, status: sweepstone.Status) -> int:
        if len(status.hand) == 1:
            return next(iter(status.hand))
        if self.rules is None or len(status.deck) != len(self.rules.values) - 1:
            self._new_game(status)
        p = self.params
        rules = self.rules

        history = status.history
        hand = mask_of(status.hand)
        table = mask_of(status.table)
        i_moved_first = len(history) % 2 == 0
        opp_size = len(status.hand) - (0 if i_moved_first else 1)
        pool = cards_of(rules.all_cards & ~hand & ~mask_of(history))

        self.belief.observe(history, self.initial_hand, i_moved_first)
        inclusion = self.belief.inclusion(pool, opp_size)

        def value(card: int) -> float:
            new_table, points = rules.play(table, card)
            reply = 0.0
            if opp_size:
                for prob, other in opponent_moves(rules, new_table, pool, inclusion, opp_size, p):
                    reply += prob * max(0, rules.play(new_table, other)[1])
            return points - reply

        return max(sorted(status.hand), key=value)
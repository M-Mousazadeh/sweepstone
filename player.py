"""Huma: a Sweepstone player for the Computational Intelligence course."""

import gc
import time

import sweepstone

from huma.belief import Belief
from huma.engine import Rules, mask_of
from huma.params import Params
from huma.search import ChanceSearch, KnownSearch, greedy_lookahead

class Player(sweepstone.Player):
    NAME = "Huma"
    AUTHOR = "Mohammadreza Mousazadehzarajabad"
    POLITO_ID = "s356746"

    # Replaced by the experiments
    PARAMS = Params()

    def __init__(self) -> None:
        super().__init__()
        self.params = self.PARAMS
        self.rules: Rules | None = None
        self.belief: Belief | None = None
        self.initial_hand = 0
        # Python 3.14t runs the garbage collector over every object; with the
        # caches of the search that can take a good part of a second. The
        # player creates no reference cycles while searching, so the
        # collector is run only between games, in `game_start`.
        gc.disable()

    def game_start(self, status: sweepstone.Status) -> None:
        self._new_game(status)
        gc.collect()

    def _new_game(self, status: sweepstone.Status) -> None:
        self.rules = Rules(status.deck)
        self.belief = Belief(self.rules, self.params)
        # At the start of the game, the hand is the whole deal; if
        # `game_start` was missed, the cards already played are added back
        self.initial_hand = mask_of(status.hand) | mask_of(
            status.history[(len(status.history) % 2) :: 2]
        )

    def play(self, status: sweepstone.Status) -> int:
        start = time.perf_counter()
        if len(status.hand) == 1:
            return next(iter(status.hand))
        if self.rules is None or len(status.deck) != len(self.rules.values) - 1:
            self._new_game(status)
        p = self.params
        rules = self.rules
        deadline = start + p.time_budget

        history = status.history
        hand = mask_of(status.hand)
        table = mask_of(status.table)
        i_moved_first = len(history) % 2 == 0
        opp_size = len(status.hand) - (0 if i_moved_first else 1)
        pool = rules.all_cards & ~hand & ~mask_of(history)

        # A safe answer, in case no search completes
        choice = greedy_lookahead(rules, p, table, hand)
        try:
            self.belief.observe(history, self.initial_hand, i_moved_first)
        except Exception:
            return choice

        remaining = len(status.hand) + opp_size
        try:
            if pool.bit_count() == opp_size:
                search = KnownSearch(rules, p, deadline)
                gains, self.last_depth = search.root(table, hand, pool, remaining)
            else:
                search = ChanceSearch(rules, p, self.belief, deadline)
                gains, self.last_depth = search.root(table, hand, pool, opp_size, remaining)
        except Exception:
            # A bug must not lose the game: play the safe answer
            return choice
        if gains:
            w = p.w_opponent
            choice = max(sorted(gains), key=lambda c: gains[c][0] - w * gains[c][1])
        return choice
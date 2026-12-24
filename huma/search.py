"""The searches of the player: expectimax (hidden hand) and max^n (known hand)."""

import time

from .belief import Belief, move_score, opponent_moves
from .engine import Rules, cards_of
from .params import Params

__all__ = ["ChanceSearch", "KnownSearch", "Timeout"]

type Gains = tuple[float, float]  # (player's points, opponent's points)


class Timeout(Exception):
    """Raised when the time for the move is up."""


class _Base:
    def __init__(self, rules: Rules, params: Params, deadline: float) -> None:
        self.rules = rules
        self.p = params
        self.deadline = deadline
        self.memo: dict = {}
        self.nodes = 0

    def _check_time(self) -> None:
        # Reading the clock costs little; checking every 8 nodes keeps the
        # overrun small even when a node has to compute many captures
        self.nodes += 1
        if not self.nodes & 7 and time.perf_counter() > self.deadline:
            raise Timeout

    def _ordered(self, table: int, hand: int, limit: int | None) -> list[tuple[int, int, int]]:
        """The moves of `hand`, best first: (card, new table, points)."""

        rules = self.rules
        values = rules.values
        dump = self.p.my_dump
        moves = []
        for card in cards_of(hand):
            new_table, points = rules.play(table, card)
            if (new_table >> card) & 1:
                key = -dump * values[card]
            else:
                key = points
            moves.append((key, card, new_table, points))
        moves.sort(key=lambda m: (-m[0], m[1]))
        if limit is not None:
            del moves[limit:]
        return [(card, new_table, points) for _, card, new_table, points in moves]

    def _best_capture(self, table: int, hand: int) -> int:
        """The best immediate gain of `hand` on `table`, at least 0."""

        best = 0
        for card in cards_of(hand):
            points = self.rules.play(table, card)[1]
            if points > best:
                best = points
        return best


class ChanceSearch(_Base):
    """Expectimax over the player's moves and the opponent's predicted moves."""

    def __init__(self, rules: Rules, params: Params, belief: Belief, deadline: float) -> None:
        super().__init__(rules, params, deadline)
        self.belief = belief
        self._inclusion: dict[tuple[int, int], dict[int, float]] = {}
        self._predictions: dict[tuple[int, int, int], list[tuple[float, int]]] = {}

    def root(
        self, table: int, hand: int, pool: int, opp_size: int, max_depth: int
    ) -> tuple[dict[int, Gains], int]:
        """Searches deeper and deeper; returns the gains of each card and the depth."""

        best: dict[int, Gains] = {}
        reached = 0
        for depth in range(1, max_depth + 1):
            self.memo = {}
            try:
                result = {}
                for card, new_table, points in self._ordered(table, hand, None):
                    mine, theirs = self._chance(
                        new_table, hand & ~(1 << card), pool, opp_size, depth - 1
                    )
                    result[card] = (points + mine, theirs)
            except Timeout:
                break
            best, reached = result, depth
        return best, reached

    def _mine(self, table: int, hand: int, pool: int, opp_size: int, depth: int) -> Gains:
        """The player is to move."""

        if not hand:
            return 0.0, 0.0
        if depth == 0:
            return self.p.leaf_mine * self._best_capture(table, hand), 0.0
        key = (table, hand, pool, opp_size, depth, 0)
        if (cached := self.memo.get(key)) is not None:
            return cached
        self._check_time()
        w = self.p.w_opponent
        best: Gains = (0.0, 0.0)
        best_utility = float("-inf")
        for card, new_table, points in self._ordered(table, hand, self.p.width):
            mine, theirs = self._chance(new_table, hand & ~(1 << card), pool, opp_size, depth - 1)
            mine += points
            utility = mine - w * theirs
            if utility > best_utility:
                best_utility, best = utility, (mine, theirs)
        self.memo[key] = best
        return best

    def _chance(self, table: int, hand: int, pool: int, opp_size: int, depth: int) -> Gains:
        """The opponent is to move: the expected gains over its likely cards."""

        if opp_size <= 0:
            return 0.0, 0.0
        key = (table, hand, pool, opp_size, depth, 1)
        if (cached := self.memo.get(key)) is not None:
            return cached
        self._check_time()
        outcomes = self._predict(table, pool, opp_size)
        mine = theirs = 0.0
        if depth == 0:
            # Beyond the horizon: credit the opponent with a share of what
            # it is expected to capture now
            for prob, card in outcomes:
                theirs += prob * max(0, self.rules.play(table, card)[1])
            result = (0.0, self.p.leaf_theirs * theirs)
        else:
            for prob, card in outcomes:
                new_table, points = self.rules.play(table, card)
                m, t = self._mine(new_table, hand, pool & ~(1 << card), opp_size - 1, depth - 1)
                mine += prob * m
                theirs += prob * (t + points)
            result = (mine, theirs)
        self.memo[key] = result
        return result

    def _predict(self, table: int, pool: int, opp_size: int) -> list[tuple[float, int]]:
        """The opponent's likely cards, cached: many nodes share table and pool."""

        key = (table, pool, opp_size)
        if (cached := self._predictions.get(key)) is not None:
            return cached
        cards = cards_of(pool)
        inclusion = self._inclusion.get((pool, opp_size))
        if inclusion is None:
            inclusion = self.belief.inclusion(cards, opp_size)
            self._inclusion[(pool, opp_size)] = inclusion
        result = opponent_moves(self.rules, table, cards, inclusion, opp_size, self.p)
        self._predictions[key] = result
        return result

class KnownSearch(_Base):
    """Depth-limited max^n search when both hands are known."""

    def root(
        self, table: int, hand: int, opponent: int, max_depth: int
    ) -> tuple[dict[int, Gains], int]:
        """Searches deeper and deeper; returns the gains of each card and the depth."""

        remaining = hand.bit_count() + opponent.bit_count()
        best: dict[int, Gains] = {}
        reached = 0
        for depth in range(1, min(max_depth, remaining) + 1):
            self.memo = {}
            exact = depth >= remaining or remaining <= self.p.exact_plies
            if exact:
                depth = remaining
            width = None if exact else self.p.width
            try:
                result = {}
                for card, new_table, points in self._ordered(table, hand, None):
                    gains = self._node(
                        new_table, (hand & ~(1 << card), opponent), 1, depth - 1, width
                    )
                    result[card] = (points + gains[0], gains[1])
            except Timeout:
                break
            best, reached = result, depth
            if exact:
                break
        return best, reached

    def _node(
        self, table: int, hands: tuple[int, int], side: int, depth: int, width: int | None
    ) -> Gains:
        hand = hands[side]
        if not hand:
            return 0.0, 0.0
        if depth == 0:
            best = self._best_capture(table, hand)
            if side == 0:
                return self.p.leaf_mine * best, 0.0
            return 0.0, self.p.leaf_theirs * best
        key = (table, hands, side, depth)
        if (cached := self.memo.get(key)) is not None:
            return cached
        self._check_time()
        weight = self.p.w_opponent if side == 0 else self.p.known_w_opponent
        other = 1 - side
        best: Gains = (0.0, 0.0)
        best_utility = float("-inf")
        for card, new_table, points in self._ordered(table, hand, width):
            if side == 0:
                next_hands = (hand & ~(1 << card), hands[1])
            else:
                next_hands = (hands[0], hand & ~(1 << card))
            gains = self._node(new_table, next_hands, other, depth - 1, width)
            own = gains[side] + points
            utility = own - weight * gains[other]
            if utility > best_utility:
                best_utility = utility
                best = (own, gains[other]) if side == 0 else (gains[other], own)
        self.memo[key] = best
        return best

def greedy_lookahead(rules: Rules, params: Params, table: int, hand: int) -> int:
    """A quick answer, used before any search completes: the best capture.

    Ties, and hands that capture nothing, are broken by `move_score`, which
    prefers to give away the cheapest card.
    """

    return max(
        cards_of(hand),
        key=lambda c: (move_score(rules, table, c, params.my_dump), -c),
    )
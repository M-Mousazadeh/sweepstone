"""What the player believes about the opponent's hidden hand."""

import math

from .engine import Rules, cards_of
from .params import Params

__all__ = ["Belief", "move_score", "opponent_moves"]


class Belief:
    """Weights of the cards that the opponent may hold.

    Parameters
    ----------
    rules : Rules
        The rules of the current game.
    params : Params
        The parameters of the model.
    """

    def __init__(self, rules: Rules, params: Params) -> None:
        self.rules = rules
        self.params = params
        top = len(rules.values)
        # Logarithm of the weight of each card; 0 means "no evidence"
        self.log_weight = [0.0] * top
        self._seen_plies = 0

    def observe(self, history: list[int], my_initial_hand: int, i_moved_first: bool) -> None:
        """Updates the weights with the opponent's moves not seen yet.

        `my_initial_hand` is the mask of the cards the player was dealt: they
        can't be in the opponent's hand.
        """

        rules = self.rules
        table = 0
        played = 0
        opponent_parity = 1 if i_moved_first else 0
        for ply, card in enumerate(history):
            if ply >= self._seen_plies and ply % 2 == opponent_parity:
                candidates = rules.all_cards & ~my_initial_hand & ~played & ~(1 << card)
                self._penalize(table, card, candidates)
            table, _ = rules.play(table, card)
            played |= 1 << card
        self._seen_plies = len(history)

    def _penalize(self, table: int, card: int, candidates: int) -> None:
        """Lowers the weights of the candidates the opponent passed over."""

        p = self.params
        chosen = move_score(self.rules, table, card, p.opp_dump)
        for other in cards_of(candidates):
            better = move_score(self.rules, table, other, p.opp_dump) - chosen
            if better > 0:
                self.log_weight[other] -= min(better / p.infer_temp, p.infer_cap)

    def inclusion(self, pool: list[int], hand_size: int) -> dict[int, float]:
        """Probability that each card of `pool` is in the opponent's hand.

        The weights are scaled so that the probabilities add up to the size
        of the hand (as long as no probability reaches 1).
        """

        if hand_size >= len(pool):
            return dict.fromkeys(pool, 1.0)
        weights = {card: math.exp(self.log_weight[card]) for card in pool}
        probabilities = dict.fromkeys(pool, 0.0)
        # Distribute the hand size proportionally to the weights; the cards
        # that would get more than 1 get exactly 1, and the rest is spread
        # again over the others
        remaining = dict(weights)
        size = float(hand_size)
        while remaining and size > 1e-9:
            total = sum(remaining.values())
            capped = [c for c, w in remaining.items() if size * w / total >= 1.0]
            if not capped:
                for c, w in remaining.items():
                    probabilities[c] = size * w / total
                break
            for c in capped:
                probabilities[c] = 1.0
                del remaining[c]
                size -= 1.0
        return probabilities


def move_score(rules: Rules, table: int, card: int, dump: float) -> float:
    """How good `card` looks to the modelled opponent on `table`.

    A capture is worth its points; a card that captures nothing is worth
    minus `dump` times its value, if positive (giving away a prime costs
    nothing).
    """

    new_table, points = rules.play(table, card)
    if not (new_table >> card) & 1:
        # The card is not on the table any more: it captured
        return float(points)
    value = rules.values[card]
    return -dump * value if value > 0 else 0.0


def opponent_moves(
    rules: Rules,
    table: int,
    pool: list[int],
    inclusion: dict[int, float],
    hand_size: int,
    params: Params,
) -> list[tuple[float, int]]:
    """Predicts the opponent's move: a list of (probability, card).

    The opponent plays the best card it holds, according to `move_score`
    (the smaller card on a tie). Card `c` is then played when the opponent
    holds it and none of the better ones, which, taking the cards as
    independent, has probability p(c) * prod(1 - p(b)) over the better
    cards b. A share `opp_noise` of the probability is spread over the
    cards in proportion to p(c), as if the opponent played at random.

    Only the most likely cards are returned, covering `chance_cover` of the
    probability and at most `chance_width` cards, scaled to add up to 1.
    """

    if hand_size <= 0 or not pool:
        return []
    ranked = sorted(pool, key=lambda c: (-move_score(rules, table, c, params.opp_dump), c))
    noise = params.opp_noise
    chance = []
    none_better = 1.0
    for card in ranked:
        p = inclusion[card]
        greedy = none_better * p
        none_better *= 1.0 - p
        chance.append(((1.0 - noise) * greedy + noise * p / hand_size, card))
        if none_better < 1e-6 and greedy == 0.0:
            break
    chance.sort(reverse=True)
    total = sum(prob for prob, _ in chance)
    if total <= 0:
        return [(1.0, ranked[0])]
    kept = []
    covered = 0.0
    for prob, card in chance:
        if prob <= 0 or len(kept) >= params.chance_width:
            break
        kept.append((prob, card))
        covered += prob
        if covered >= params.chance_cover * total:
            break
    return [(prob / covered, card) for prob, card in kept]
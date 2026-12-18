"""What the player believes about the opponent's hidden hand."""

from .engine import Rules, cards_of
from .params import Params

__all__ = ["Belief", "move_score"]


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
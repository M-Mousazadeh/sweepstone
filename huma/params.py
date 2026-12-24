"""The tunable parameters of the player."""

from dataclasses import dataclass, fields

__all__ = ["Params"]


@dataclass
class Params:
    # How much the player cares about the opponent's points: it maximizes
    # its own points minus this fraction of the opponent's. The ranking
    # counts only one's own points, but points taken from a rival also help.
    w_opponent: float = 0.3

    # Opponent model. The opponent is assumed to play the card with the best
    # immediate gain; a card that captures nothing is scored as minus this
    # fraction of its (positive) value, because it is given away.
    opp_dump: float = 0.5
    # Share of the probability spread evenly over the cards the opponent may
    # hold, in case it does not follow the model.
    opp_noise: float = 0.15

    # Inference. Each time the opponent skips a card that would have scored
    # `d` more than the card it played, the weight of that card is divided by
    # exp(min(d / infer_temp, infer_cap)).
    infer_temp: float = 6.0
    infer_cap: float = 2.5

    # Move ordering at the inner nodes of the search: a card that captures
    # nothing is ranked by minus this fraction of its value.
    my_dump: float = 0.5
    # Moves of the player searched at the inner nodes, and opponent cards
    # kept at each chance node.
    width: int = 6
    chance_width: int = 6
    chance_cover: float = 0.92

    # Evaluation beyond the horizon: a share of the best capture the side to
    # move has available.
    leaf_mine: float = 0.4
    leaf_theirs: float = 0.6
    # Perfect information: when the opponent's hand is known, its utility is
    # assumed to be its points minus this fraction of the player's.
    known_w_opponent: float = 0.5
    # When at most this many cards are left in the two hands, the game is
    # searched to the end.
    exact_plies: int = 10
    # Seconds spent on a move: well below the 2 s limit, on a slower machine.
    time_budget: float = 0.8

    def update(self, values: dict) -> "Params":
        """Returns a copy with some values changed."""

        known = {f.name: f.type for f in fields(self)}
        data = {name: getattr(self, name) for name in known}
        for name, value in values.items():
            if name not in known:
                raise KeyError(name)
            data[name] = int(round(value)) if known[name] in (int, "int") else value
        return Params(**data)
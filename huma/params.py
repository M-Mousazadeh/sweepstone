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

    # A card that captures nothing is ranked by minus this fraction of its value.
    my_dump: float = 0.5
    # Opponent cards kept when predicting its move.
    chance_width: int = 6
    chance_cover: float = 0.92

    def update(self, values: dict) -> "Params":
        """Returns a copy with some values changed."""

        known = {f.name: f.type for f in fields(self)}
        data = {name: getattr(self, name) for name in known}
        for name, value in values.items():
            if name not in known:
                raise KeyError(name)
            data[name] = int(round(value)) if known[name] in (int, "int") else value
        return Params(**data)
"""The rules of Sweepstone, rewritten on bitmasks for speed.git
"""

__all__ = ["Rules", "cards_of", "mask_of"]


def mask_of(cards) -> int:
    """Returns the bitmask of an iterable of cards."""

    mask = 0
    for card in cards:
        mask |= 1 << card
    return mask


def cards_of(mask: int) -> list[int]:
    """Returns the cards of a bitmask, in ascending order."""

    cards = []
    while mask:
        low = mask & -mask
        cards.append(low.bit_length() - 1)
        mask ^= low
    return cards


class Rules:
    """Plays cards on a table.

    Parameters
    ----------
    deck : dict[int, int]
        The value of each card, as in `sweepstone.Status.deck`.
    """

    def __init__(self, deck: dict[int, int]) -> None:
        top = max(deck)
        self.values = [0] * (top + 1)
        for card, value in deck.items():
            self.values[card] = value
        self.all_cards = mask_of(deck)

    def play(self, table: int, card: int) -> tuple[int, int]:
        """Plays `card` on `table`: returns the new table and the points won.

        When the card captures nothing it stays on the table and the points
        are 0. A capture can be worth less than 0, because primes are.
        """

        taken = self.capture(table, card)
        if not taken:
            return table | (1 << card), 0
        points = self.values[card] + sum(self.values[c] for c in cards_of(taken))
        return table & ~taken, points

    def capture(self, table: int, card: int) -> int:
        """Returns the mask of the table cards that `card` takes (0 if none)."""

        # Only the cards smaller than the played one can be part of the sum
        numbers = cards_of(table & ((1 << card) - 1))
        if len(numbers) < 2:
            return 0
        prefix = [0]
        for number in numbers:
            prefix.append(prefix[-1] + number)
        if prefix[-1] < card:
            return 0
        for size in range(2, len(numbers) + 1):
            # The `size` smallest cards already add up to too much
            if prefix[size] > card:
                return 0
            found = _first_subset(numbers, prefix, table, 0, card, size)
            if found:
                return found
        return 0


def _first_subset(
    numbers: list[int], prefix: list[int], table: int, start: int, rest: int, size: int
) -> int:
    """Finds `size` cards of `numbers[start:]` that add up to `rest`.

    `numbers` is sorted and `prefix[i]` is the sum of its first `i` cards.
    Cards are tried smallest first, so the first subset found is the one
    the rules choose. Returns its mask, or 0.
    """

    if size == 1:
        # The last card must be exactly what is missing, and come after the
        # cards already picked
        if (start == 0 or rest > numbers[start - 1]) and (table >> rest) & 1:
            return 1 << rest
        return 0
    total = len(numbers)
    # Even the largest cards are not enough
    if prefix[total] - prefix[total - size] < rest:
        return 0
    for i in range(start, total - size + 1):
        # The smallest cards from here on are already too much
        if prefix[i + size] - prefix[i] > rest:
            return 0
        found = _first_subset(numbers, prefix, table, i + 1, rest - numbers[i], size - 1)
        if found:
            return found | (1 << numbers[i])
    return 0
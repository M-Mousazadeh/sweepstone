"""Checks the bitmask rules of `huma.engine` against the official ones.
"""

import random
import sys
from pathlib import Path

import pytest

import sweepstone

# The repository root, where the `huma` package is
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huma.engine import Rules, cards_of, mask_of  # noqa: E402


def _value(card: int) -> int:
    """The value of a card, as in the table of the rules."""

    value = card
    if card > 1 and card & (card - 1) == 0:
        value *= 2
    if card > 1 and all(card % n for n in range(2, int(card**0.5) + 1)):
        value = -value
    return value


def _deck(size: int) -> dict[int, int]:
    return {card: _value(card) for card in range(1, size + 1)}


def test_values_match_the_rules_table():
    expected = [1, -4, -3, 8, -5, 6, -7, 16, 9, 10, -11, 12, -13, 14, 15]
    assert [_value(card) for card in range(1, 16)] == expected


@pytest.mark.parametrize("seed", range(20))
def test_random_tables_agree_with_sweepstone(seed):
    rng = random.Random(seed)
    size = rng.choice([10, 20, 40, 70, 100])
    deck = _deck(size)
    rules = Rules(deck)
    for _ in range(300):
        cards = rng.sample(range(1, size + 1), rng.randint(0, min(size - 1, 30)))
        card = rng.choice([c for c in range(1, size + 1) if c not in cards])
        official = sweepstone.determine_capture(set(cards), card)
        mine = rules.capture(mask_of(cards), card)
        assert set(cards_of(mine)) == (official - {card})
        new_table, points = rules.play(mask_of(cards), card)
        if official:
            assert points == sum(deck[c] for c in official)
            assert set(cards_of(new_table)) == set(cards) - official
        else:
            assert points == 0
            assert set(cards_of(new_table)) == set(cards) | {card}



def test_example_of_the_rules():
    # Table 1, 2, 3, 4, 5, 8, 9: the 10 takes 1 and 9 (two cards, the
    # smallest first), worth 1 + 9 + 10
    rules = Rules(_deck(10))
    table = mask_of({1, 2, 3, 4, 5, 8, 9})
    assert cards_of(rules.capture(table, 10)) == [1, 9]
    new_table, points = rules.play(table, 10)
    assert cards_of(new_table) == [2, 3, 4, 5, 8]
    assert points == 1 + 9 + 10


def test_no_capture_leaves_the_card():
    rules = Rules(_deck(10))
    table = mask_of({7, 9})
    new_table, points = rules.play(table, 3)
    assert cards_of(new_table) == [3, 7, 9]
    assert points == 0


def test_replay_scores_both_players():
    rules = Rules(_deck(10))
    # 1 and 2 stay on the table, then 3 (first player) takes {1, 2};
    # 4, 9 and 5 capture nothing and stay
    history = [1, 2, 3, 4, 9, 5]
    table, first, second = rules.replay(history)
    # The first player took 3, 1 and 2, worth -3 + 1 - 4
    assert first == -3 + 1 - 4
    assert second == 0
    assert cards_of(table) == [4, 5, 9]
"""Plays Sweepstone games in-process, fast, for experiments.

`sweepstone-cup.py` is the reference: it runs each player in its own
process, with the official limits. This arena is a lighter copy of its game
loop, to compare players on many deals quickly, with any parameters. It uses
only the public names of `sweepstone`.

Run from `project-work`, with the submission in `submissions/<handle>`:

    uv run python submissions/<handle>/tools/arena.py --deals 40 \\
        --player submissions/<handle> --opponent submissions/avid-accumulator

Each deal is played twice, each player moving first once, as in a round of
the competition. The deals have between 10 and 100 cards, and between 0 and
50% of them discarded, as announced for the competition.
"""

import argparse
import importlib.util
import json
import random
import re
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

# The framework is in `project-work`, the directory this is run from
sys.path.insert(0, str(Path.cwd()))

import sweepstone  # noqa: E402


def card_value(card: int) -> int:
    value = card
    if card > 1 and card & (card - 1) == 0:
        value *= 2
    if card > 1 and all(card % n for n in range(2, int(card**0.5) + 1)):
        value = -value
    return value


def random_deal(
    rng: random.Random, sizes: tuple[int, int] = (10, 100), share: tuple[float, float] = (0, 0.5)
) -> dict:
    """A deal as announced for the competition: 10-100 cards, 0-50% discarded."""

    num_cards = rng.randint(*sizes)
    low, high = int(num_cards * share[0]), int(num_cards * share[1])
    discarded = rng.randint(low, high)
    # The dealt cards must be even: move the discards, or drop a card
    if (num_cards - discarded) % 2:
        if discarded + 1 <= high:
            discarded += 1
        elif discarded - 1 >= low:
            discarded -= 1
        else:
            num_cards -= 1
    cards = list(range(1, num_cards + 1))
    rng.shuffle(cards)
    hand = (num_cards - discarded) // 2
    return {
        "player1": cards[:hand],
        "player2": cards[hand : 2 * hand],
        "unused": cards[2 * hand :],
    }


_loaded: dict[str, type] = {}


def load_player(path: str, overrides: dict | None = None) -> type:
    """Loads the `Player` class of a submission directory."""

    directory = Path(path).resolve()
    key = str(directory)
    if key not in _loaded:
        sys.path.insert(0, key)
        name = f"player_{abs(hash(key))}"
        spec = importlib.util.spec_from_file_location(name, directory / "player.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        sys.path.remove(key)
        _loaded[key] = module.Player
    cls = _loaded[key]
    if overrides:
        cls = type(cls.__name__, (cls,), {})
        for attr, value in overrides.items():
            if attr == "PARAMS":
                cls.PARAMS = cls.PARAMS.update(value)
            else:
                setattr(cls, attr, value)
    return cls


def find_submission(submissions: Path, name: str) -> Path:
    """The directory of the submission whose player has the `NAME` given."""

    pattern = re.compile(r"""^\s*NAME\s*=\s*["'](.+?)["']""", re.M)
    for directory in sorted(Path(submissions).iterdir()):
        source = directory / "player.py"
        if source.is_file() and (match := pattern.search(source.read_text())):
            if match.group(1) == name:
                return directory
    raise FileNotFoundError(f"no submission in {submissions} plays as {name!r}")


@dataclass
class GameResult:
    scores: list[int]
    forfeited: list[bool]
    max_time: list[float] = field(default_factory=lambda: [0.0, 0.0])
    total_time: list[float] = field(default_factory=lambda: [0.0, 0.0])
    moves: list[int] = field(default_factory=lambda: [0, 0])


def play_game(players: list, deal: dict, first: int, limit: float = 2.0) -> GameResult:
    """Plays one game; `players[first]` gets `player1` and moves first."""

    deck = {card: card_value(card) for card in range(1, sum(len(v) for v in deal.values()) + 1)}
    hands = [set(), set()]
    hands[first] = set(deal["player1"])
    hands[1 - first] = set(deal["player2"])
    captured = [set(), set()]
    table: set[int] = set()
    history: list[int] = []
    result = GameResult(scores=[0, 0], forfeited=[False, False])

    def status(side: int) -> sweepstone.Status:
        return sweepstone.Status(
            table=set(table),
            hand=set(hands[side]),
            history=list(history),
            captured=set(captured[side]),
            deck=dict(deck),
            discarded=None,
            opponent_hand=None,
            opponent_captured=None,
        )

    for side in (0, 1):
        players[side].game_start(status(side))
    side = first
    while hands[0] or hands[1]:
        start = time.perf_counter()
        try:
            move = players[side].play(status(side))
        except Exception as error:  # a crash loses the game
            print(f"crash: {error!r}", file=sys.stderr)
            move = None
        elapsed = time.perf_counter() - start
        result.max_time[side] = max(result.max_time[side], elapsed)
        result.total_time[side] += elapsed
        result.moves[side] += 1
        if move not in hands[side] or elapsed > limit:
            result.forfeited[side] = True
            break
        hands[side].remove(move)
        history.append(move)
        if capture := sweepstone.determine_capture(table, move):
            table -= capture
            captured[side] |= capture
        else:
            table.add(move)
        side = 1 - side
    for s in (0, 1):
        result.scores[s] = 0 if result.forfeited[s] else sum(deck[c] for c in captured[s])
    return result


def play_match(task: tuple) -> list[dict]:
    """Plays a deal twice, each player moving first once; for the process pool."""

    player_spec, opponent_spec, deal = task
    try:  # the example players print with icecream: keep the output readable
        from icecream import ic

        ic.disable()
    except ImportError:
        pass
    a = load_player(*player_spec)()
    b = load_player(*opponent_spec)()
    out = []
    for first in (0, 1):
        r = play_game([a, b], deal, first)
        out.append(
            {
                "cards": sum(len(v) for v in deal.values()),
                "hand": len(deal["player1"]),
                "discarded": len(deal["unused"]),
                "first": first,
                "scores": r.scores,
                "forfeited": r.forfeited,
                "max_time": r.max_time,
                "mean_time": [t / max(m, 1) for t, m in zip(r.total_time, r.moves)],
            }
        )
    return out


def run(player_spec, opponent_spec, deals: list[dict], jobs: int) -> list[dict]:
    tasks = [(player_spec, opponent_spec, deal) for deal in deals]
    if jobs == 1:
        results = [play_match(t) for t in tasks]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(play_match, tasks))
    return [game for match in results for game in match]


def summary(games: list[dict]) -> dict:
    mine = sum(g["scores"][0] for g in games)
    theirs = sum(g["scores"][1] for g in games)
    diffs = [g["scores"][0] - g["scores"][1] for g in games]
    return {
        "games": len(games),
        "points": mine,
        "opponent_points": theirs,
        "wins": sum(d > 0 for d in diffs),
        "draws": sum(d == 0 for d in diffs),
        "losses": sum(d < 0 for d in diffs),
        "forfeits": sum(g["forfeited"][0] for g in games),
        "opponent_forfeits": sum(g["forfeited"][1] for g in games),
        "max_move_time": max(g["max_time"][0] for g in games),
        "mean_move_time": statistics.mean(g["mean_time"][0] for g in games),
    }


def _parse_overrides(items: list[str]) -> dict:
    overrides: dict = {}
    for item in items or []:
        name, value = item.split("=", 1)
        value = json.loads(value)
        if name.startswith("PARAMS."):
            overrides.setdefault("PARAMS", {})[name[7:]] = value
        else:
            overrides[name] = value
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--player", required=True)
    parser.add_argument("--opponent", action="append", required=True)
    parser.add_argument("--set", action="append", help="NAME=json for the player")
    parser.add_argument("--opp-set", action="append", help="NAME=json for the opponents")
    parser.add_argument("--deals", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--min-cards", type=int, default=10)
    parser.add_argument("--max-cards", type=int, default=100)
    parser.add_argument("--min-discarded", type=float, default=0.0, help="share of the deck")
    parser.add_argument("--max-discarded", type=float, default=0.5, help="share of the deck")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", help="save all the games as JSON")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    sizes = (args.min_cards, args.max_cards)
    shares = (args.min_discarded, args.max_discarded)
    deals = [random_deal(rng, sizes, shares) for _ in range(args.deals)]
    player_spec = (args.player, _parse_overrides(args.set))
    report = {}
    for opponent in args.opponent:
        opponent_spec = (opponent, _parse_overrides(args.opp_set))
        start = time.time()
        games = run(player_spec, opponent_spec, deals, args.jobs)
        name = load_player(opponent).NAME
        report[name] = {"summary": summary(games), "games": games}
        s = report[name]["summary"]
        print(
            f"vs {name:24s} points {s['points']:7d} - {s['opponent_points']:7d}"
            f"  W/D/L {s['wins']}/{s['draws']}/{s['losses']}"
            f"  forfeits {s['forfeits']}/{s['opponent_forfeits']}"
            f"  move {s['mean_move_time']:.3f}s (max {s['max_move_time']:.3f}s)"
            f"  [{time.time() - start:.0f}s]",
            flush=True,
        )
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
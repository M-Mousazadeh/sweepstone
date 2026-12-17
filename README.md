# sweepstone

My player for the *Sweepstone* competition, the project work of the Computational Intelligence course (Politecnico di Torino, 2026/27).

- Author: Mohammadreza Mousazadehzarajabad (s356746)
- Player name: `Huma`

## The game in short

Each player gets the same number of cards from a deck numbered 1 to C; the other cards are discarded and stay hidden. On your turn you play a card: if some cards on the table add up to its number, you capture them together with your card, otherwise your card stays on the table. Powers of two are worth double and primes count negative. The ranking of the competition is the sum of the points each player captures in all its games.

## Layout

The competition loads the `Player` class from `player.py`. The rest of the code and the tools used for the experiments will be added next to it as the work goes on.


## Running

From `computational-intelligence/2026-27/project-work`, with this repository in `submissions/M-Mousazadeh`:

```sh
uv sync
uv run pytest submissions/M-Mousazadeh/tests
uv run sweepstone-cup.py qualify
uv run python submissions/M-Mousazadeh/tools/arena.py --player submissions/M-Mousazadeh \
    --opponent submissions/avid-accumulator --deals 20
```

`tools/arena.py` plays each deal twice, each player moving first once, and prints the points of both sides; `--out results.json` saves all the games.

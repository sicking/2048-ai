# 2048

A terminal implementation of the 2048 puzzle game, written in Python.

## Files

- **`board.py`** — Core game engine. Board state is stored as a tuple of 16
  cell values (`0` = empty, otherwise `n` represents tile value `2^n`).
  - `slide(dir)` — shifts and merges tiles in one of four directions
    (up/right/down/left)
  - `doCompMove()` — spawns a new tile after a move (value `2` with 90%
    probability, `4` with 10%) in a random empty cell, using a deterministic
    xorshift-style PRNG
  - `gameScore()` — computes the score using the standard 2048 formula
  - `print()` — renders the board to the terminal, overwriting in place with
    ANSI cursor codes
  - `isLegalMove(dir)` / `legalMoves()` / `isGameOver()` — legal-move and
    game-over detection
  - `seed(value=None)` — reseeds the PRNG (random by default; pass a value
    for reproducible runs)
- **`manual.py`** — Interactive CLI entry point; reads arrow-key input and
  drives the board.
- **`nnmodel.py`** — Neural-network board evaluator: one-hot board encoding,
  the `BoardEvaluator` MLP, and `evaluate()` for scoring boards (used for
  both move selection and training).
- **`train.py`** — Self-play TD(0) training loop for `BoardEvaluator`, with
  progress logging and checkpointing to `models/checkpoint.pt`.
- **`watch.py`** — Loads a checkpoint and plays one greedy game to
  completion, printed via `Board.print()`.
- **`requirements.txt`** — Python dependencies (`torch`, `readchar`).

## Playing manually

Requires the `readchar` package:

```
pip install readchar
```

Then run:

```
python manual.py
```

Use the arrow keys to move, `q` to quit.

## Setting up the AI

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training the AI

```
python train.py
```

Plays repeated self-play games, training `BoardEvaluator` via TD-learning
after every move, and periodically checkpoints to `models/checkpoint.pt`
(resumed automatically on the next run). Useful flags:

- `--episodes` — number of episodes to play this run (default `2000`)
- `--checkpoint` — checkpoint file path (default `models/checkpoint.pt`)
- `--epsilon` — exploration rate (default `0.1`)

Run `python train.py --help` for the full list.

## Watching the AI play

```
python watch.py
```

Loads a checkpoint (`--checkpoint`, default `models/checkpoint.pt`) and
plays one game greedily — no exploration, no further training — printing
the board after each move.

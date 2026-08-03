# auto2048

A Rust implementation of 2048 with an n-tuple network AI trained via TD(0)
self-play.

## Overview

The project has three parts:

- **`src/board.rs`** — the game itself: a `Board` packed into a `u64` (16
  tiles, 4 bits each, storing log2 tile values), with fast table-driven slide
  moves, scoring, helpers for move/game-over enumeration, and
  `Board::normalize()`, which canonicalizes a board's orientation (via flips
  and, if needed, a transpose) so that positions equivalent up to reflection
  are treated identically by the n-tuple network.
- **`src/ntuple.rs`** — `NTuples`, a linear n-tuple network value function
  over 8 tuples (the board's 4 rows and 4 columns), used to estimate how good
  a board position is. Trained with **Temporal Coherence (TC) learning**
  (Thill, Bagheri, Koch & Konen 2014): each weight tracks its own history of
  applied updates and adapts its effective learning rate accordingly, rather
  than every weight sharing one fixed rate.
- **`src/train.rs`** and **`src/manual.rs`** — the two executables, described
  below.

The AI learns by self-play: it trains an `NTuples` value function over
**afterstates** (the board right after a slide, before the random tile
spawns, and normalized via `Board::normalize()`) using the TD(0) update

```
V(afterstate) += coherence * alpha * (reward' + V(next_afterstate) - V(afterstate))
```

picking moves greedily by `reward + V(afterstate)`. `coherence` is a
per-weight value in `[0, 1]` computed by `NTuples::update()`: it stays near 1
when a weight's updates have been consistently pointing the same direction,
and shrinks toward 0 when they've been oscillating, damping noisy/unreliable
weights automatically. Because TC only ever shrinks the effective step size
relative to plain TD, `alpha` here is intentionally set higher (`0.025`) than
a plain fixed-rate TD(0) run would tolerate — TC is what keeps that larger
rate stable. Expectimax search, richer tuple sets, and other improvements are
expected to build on top of this later.

## Building

```
cargo build --release
```

Dependencies are minimal: `getch` (keyboard input for `manual`) and
`fastrand` (used once, to seed `board.rs`'s internal PRNG randomly at
startup) — no ML or serialization crates.

## Running

### `manual` — play interactively

```
cargo run --release --bin manual
```

Takes no arguments. Controls: `w`/`a`/`s`/`d` to slide up/left/down/right,
`q` to quit. The board is redrawn in place after each move.

### `train` — train the AI, or watch it play

```
cargo run --release --bin train [episodes] [weights_path]
cargo run --release --bin train watch [weights_path]
```

Two modes, selected by the first argument:

- **Training** (default): `cargo run --release --bin train [episodes] [weights_path]`
  - `episodes` — number of self-play games to train for. Optional, defaults
    to `100000`.
  - `weights_path` — file to save the trained network weights to. Optional,
    defaults to `weights.bin`.
  - Every 1000 episodes, prints a compact stats line: the average score for
    that window, plus the percentage of games that reached each "big" tile
    milestone (2K, 4K, 8K, ...) at least once, e.g.:
    ```
    51000: Score 27324  2K: 95% 4K: 10%
    ```
    A milestone is only shown once it's been reached in that window (so the
    line stays short early in training), and shows `<1%` rather than `0%`
    when it's been reached but rounds down. Saves the weights once training
    finishes.

  Example — train for 500,000 episodes and save to `my_weights.bin`:
  ```
  cargo run --release --bin train 500000 my_weights.bin
  ```

- **Watch**: `cargo run --release --bin train watch [weights_path]`
  - `weights_path` — file to load previously trained weights from. Optional,
    defaults to `weights.bin`.
  - Loads the network and plays one game greedily, animating the board to
    the terminal like `manual` does.

  Example — watch the network trained above play:
  ```
  cargo run --release --bin train watch my_weights.bin
  ```

Always use `--release` for training — the value function is evaluated many
times per move, and a debug build is dramatically slower.

## Testing

```
cargo test
```

Runs the unit tests for board mechanics (slides, flips, scoring, move
enumeration, normalization) and the n-tuple network (value/update, TC
learning behavior, save/load round-trip).

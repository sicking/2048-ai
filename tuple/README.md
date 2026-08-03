# auto2048

A Rust implementation of 2048 with an n-tuple network AI trained via TD(0)
self-play.

## Overview

The project has three parts:

- **`src/board.rs`** — the game itself: a `Board` packed into a `u64` (16
  tiles, 4 bits each, storing log2 tile values), with fast table-driven slide
  moves, scoring, and helpers for move/game-over enumeration.
- **`src/ntuple.rs`** — `NTuples`, a linear n-tuple network value function
  over 8 tuples (the board's 4 rows and 4 columns), used to estimate how good
  a board position is.
- **`src/train.rs`** and **`src/manual.rs`** — the two executables, described
  below.

The AI learns by self-play: it trains an `NTuples` value function over
**afterstates** (the board right after a slide, before the random tile
spawns) using the TD(0) update

```
V(afterstate) += alpha * (reward' + V(next_afterstate) - V(afterstate))
```

picking moves greedily by `reward + V(afterstate)`. This is a first, plain
TD(0) version — expectimax search, richer tuple sets, symmetry-based weight
sharing, and other improvements are expected to build on top of it later.

## Building

```
cargo build --release
```

Everything (both binaries and the library) builds with zero extra
dependencies beyond `getch` (used for keyboard input in `manual`).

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
  - Prints average score and best max tile seen every 1000 episodes, and
    saves the weights once training finishes.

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
enumeration) and the n-tuple network (value/update, save/load round-trip).

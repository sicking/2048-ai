# auto2048

A Rust implementation of 2048 with an n-tuple network AI trained via TD(0)
self-play.

## Overview

The project has three parts:

- **`src/board.rs`** — the game itself: a `Board` packed into a `u64` (16
  tiles, 4 bits each, storing log2 tile values), with fast table-driven slide
  moves, scoring, helpers for move/game-over enumeration,
  `Board::normalize()`, which canonicalizes a board's orientation (via flips
  and, if needed, a transpose) so that positions equivalent up to reflection
  are treated identically by the n-tuple network, and `Board::stage()`, used
  by Carousel Shaping (see below) to bucket boards by progress.
- **`src/ntuple.rs`** — `NTuples`, a linear n-tuple network value function
  over 8 tuples (the board's 4 rows and 4 columns), used to estimate how good
  a board position is. Trained with **Temporal Coherence (TC) learning**
  (Thill, Bagheri, Koch & Konen 2014): each weight tracks its own history of
  applied updates and adapts its effective learning rate accordingly, rather
  than every weight sharing one fixed rate. Every weight is stored as an
  atomic (`Ordering::Relaxed` loads/stores), so `NTuples` can be shared
  across threads and updated concurrently by all of them with no locking —
  see "Multithreading" below.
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
relative to plain TD, `alpha` here is intentionally set higher (`0.1`) than a
plain fixed-rate TD(0) run would tolerate — TC is what keeps that larger rate
stable. Expectimax search, richer tuple sets, and other improvements are
expected to build on top of this later.

### Multithreading

`train` runs self-play across as many threads as
[`std::thread::available_parallelism`](https://doc.rust-lang.org/std/thread/fn.available_parallelism.html)
reports, all updating the *same* `NTuples` concurrently with no
synchronization — the "Hogwild!" approach to parallel SGD. This is safe to
build (`NTuples`'s weights are atomics, so no `unsafe` is needed) but not
race-free by design: two threads can race to update the same weight and one
of the updates can be lost, or a read can observe a value from partway
through another thread's update. That's an accepted, intentional tradeoff —
individual lost/torn updates are noise at this scale, and skipping any
locking is what makes multithreaded training actually faster. Each thread
reports back to the main thread in batches (see `BATCH_EPISODES` in
`train.rs`), printed as soon as they're received, so stats lines from
different threads interleave rather than waiting for every thread to reach
the same point.

### Carousel Shaping

Normally almost every self-play episode starts from an empty board, so
high-value late-game situations (a board with an "8192" tile, say) are only
reached rarely, deep into long episodes — most training time goes into
re-learning the early game over and over. "Carousel Shaping" (Jaśkowski
2017) fixes this by occasionally starting an episode mid-game instead.

Each board has a `Board::stage()`: the sum, over every tile valued "2048" or
more, of how many "2048"s worth of value it represents (a "2048" tile is
worth 1, a "4096" worth 2, an "8192" worth 4, and so on) — so a board's
stage only goes up as the game progresses. Each worker thread keeps its own
set of fixed-capacity (1000-board) ring buffers, one per stage it's ever
reached, and records a board into the appropriate buffer whenever a move
raises the stage above anything seen before. Each thread then cycles its
episodes' starting boards through stage 0 (empty), a random board from
stage 1, from stage 2, and so on up through the highest stage it's recorded
so far, before wrapping back to empty and repeating — so the cycle grows
over the course of a run as higher stages are first reached.

Because most episodes now start mid-game rather than from empty, `train`'s
printed stats only count episodes that happened to start from empty (see
"Running" below) — otherwise a run that started already holding an "8192"
tile would trivially count as "reaching" it, and its score wouldn't reflect
the game from the beginning.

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
  - `episodes` — number of self-play games to train for, split evenly across
    all worker threads (see "Multithreading" above) — so the actual number
    run is rounded up to a multiple of the thread count. Optional, defaults
    to `75000`.
  - `weights_path` — file to save the trained network weights to. Optional,
    defaults to `weights.bin`.
  - Prints which thread count it's using, then a compact stats line every
    time a thread finishes a batch of episodes that started from an empty
    board (see "Carousel Shaping" above — most episodes don't, and aren't
    counted here, so this represents a smaller, slower-growing number than
    the total episodes actually being run): the average score for that
    batch, plus the percentage of games in it that reached each "big" tile
    milestone (2K, 4K, 8K, ...) at least once, e.g.:
    ```
    training on 8 thread(s)
    51000: Score 27324  2K: 95% 4K: 10%
    ```
    The leading number is the running total of from-empty episodes
    completed across all threads so far, not a per-thread count and not a
    count of every episode run. A milestone is only shown once it's been
    reached in that batch (so the line stays short early in training), and
    shows `<1%` rather than `0%` when it's been reached but rounds down.
    Saves the weights once every thread has finished.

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
enumeration, normalization, carousel staging), the n-tuple network
(value/update, TC learning behavior, save/load round-trip), and `train`'s
carousel stage buffers.

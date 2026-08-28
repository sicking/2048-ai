# auto2048

A Rust implementation of 2048 with an n-tuple network AI trained via
TD(λ) self-play.

## Overview

The project has three parts:

- **`src/board.rs`** — the game itself: a `Board` packed into a `u64` (16
  tiles, 4 bits each, storing log2 tile values), with fast table-driven slide
  moves, scoring, helpers for move/game-over enumeration,
  `Board::normalize()`, which canonicalizes a board's orientation (via flips
  and, if needed, a transpose) so that positions equivalent up to reflection
  are treated identically by the n-tuple network, `Board::stage()`, used by
  Carousel Shaping (see below) to bucket boards by progress, and
  `Board::random_start()`, a fresh empty board with the game's usual two
  starting tiles spawned.
- **`src/ntuple.rs`** — `NTuples`, a linear n-tuple network value function
  over 8 tuples — a mix of L-shaped and rectangular hexominoes plus 2x2
  squares (rather than plain rows/columns), so each tuple captures 2D
  adjacency instead of just a single straight line — used to estimate how
  good a board position is. Trained with **Temporal Coherence (TC) learning**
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
spawns, and normalized via `Board::normalize()`), picking moves greedily by
`reward + V(afterstate)`. Each move's TD-error,

```
delta = reward' + V(next_afterstate) - V(afterstate)
```

is spread back across the last several afterstates (not just the one just
visited) — **TD(λ)**: the afterstate visited `k` steps before the one that
produced `delta` is entitled to a share of it worth `lambda^k`, so credit
for how a game eventually plays out can flow back through the moves leading
up to it instead of only ever updating one step at a time. `lambda`
defaults to `0.5` — Jaśkowski (2017)'s own tuned-best value for 2048
n-tuple networks — and how many steps back credit reaches (`h`) is derived
from it automatically (`h=3` at the default: `train.rs`'s
`trace_horizon()`).

`train.rs`'s `Trace` implements this via Jaśkowski (2017)'s **delayed**
formulation: rather than re-applying every step's `delta` to every
still-pending afterstate immediately, each afterstate's update is deferred
until it's `h` steps old, at which point every `delta` it was entitled to
(its own, plus the `h` that followed) is combined into a single value and
applied via *one* Temporal Coherence update (`NTuples::update()`) — not one
update per original step. This keeps the number of weight-table
touches per move proportional to the tuple count alone, independent of
`h`, since only a small buffer of raw per-step deltas (cheap scalars) is
kept around in the meantime. It also means delayed TC(λ) isn't just a
faster reformulation of applying each step immediately: Temporal
Coherence's `coherence = |e|/a` is a nonlinear function of the running
history, so combining several deltas (which may partially cancel) before
ever computing `coherence` is a genuinely different computation than
applying each one as it arrives — not merely the same one computed lazily.

Each combined delta is applied via **TC(λ)**: every weight tracks a
`coherence` value in `[0, 1]`, computed from its own history of applied
updates, that stays near 1 when they've been consistently pointing the same
direction and shrinks toward 0 when they've been oscillating, damping
noisy/unreliable weights automatically — and, since each afterstate's share
is itself split evenly across all `TUPLE_DEFS.len()` (8) active tuples (so
the aggregate movement of `V(afterstate)` is calibrated regardless of tuple
count), `alpha` here is intentionally set higher (`0.8`) than an
un-normalized, un-split TD/TC run would use.

Training itself always picks moves this way — 1-ply greedy, with the
network's value estimate as the only lookahead — but the two *evaluation*
modes (`watch` and `stats`, see "Running" below) instead play by
**expectimax search**, so a trained network can be played at its full
strength rather than greedily. Training deliberately stays greedy: its
TD-error bootstraps specifically from `V(afterstate)`, and searching every
move of every self-play game would slow training by orders of magnitude.
Richer tuple sets and other improvements are expected to build on top of
this later.

### Expectimax search

2048 alternates two kinds of decision: the player picks one of up to 4
moves (a **max** node), then the game spawns a random tile — 90% a "2",
10% a "4", uniformly among the empty cells (a **chance** node). `watch`
and `stats` search this tree `SEARCH_DEPTH` player-moves deep
(`train.rs`, currently `3`), valuing a move by `reward` plus the
probability-weighted average of every spawn that could follow it, and
falling back to the network's own `V(afterstate)` estimate at the depth
limit (a position with no legal moves is worth 0). `SEARCH_DEPTH = 1`
reduces exactly to the greedy policy training uses.

The tree grows by roughly `2 * empties * legal_moves` per extra ply — some
40x at 6 empty cells. Measured on a trained network, a depth-3 game costs
a few hundred times the CPU of a greedy one (part of that being that it
also plays far longer games). `PROB_CUTOFF` (`train.rs`) claws some of
that back: each node
carries the cumulative probability of the search ever reaching it, and
branches below the threshold are cut off and valued by the network
directly instead of being expanded. What that prunes depends on the depth
— see the constant's own comment in `train.rs` for the arithmetic and for
which way to tune it.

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
reports back to the main thread every `BATCH_EPISODES` episodes it runs
(see `train.rs`), printed as soon as they're received, so stats lines from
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
raises the stage above anything seen before.

Rather than cycling through stages evenly, each thread also keeps a
`StageDifficulty`: a per-stage exponential moving average of how often
episodes starting there go on to advance past it, persisting for the whole
run. Every new episode's starting stage (0 = empty, up to the highest stage
reached so far) is a weighted random pick favoring stages with a *lower*
advancement rate, so training time is spent where the network is currently
struggling rather than split evenly regardless of difficulty — a stage it
already handles reliably still gets sampled occasionally (a small weight
floor prevents it from being starved entirely), just far less often than
one it's stuck on.

Because most episodes now start mid-game rather than from empty, `train`'s
score/milestone stats (see "Running" below) are only computed from episodes
that happened to start from empty — otherwise a run that started already
holding an "8192" tile would trivially count as "reaching" it, and its
score wouldn't reflect the game from the beginning. For every other stage,
what's reported instead is the percentage of episodes started there that
advanced to a higher stage before ending, which is a meaningful measure of
progress regardless of where the episode started.

## Building

```
cargo build
```

`Cargo.toml` sets `[profile.dev]` to full optimization with
debug-assertions/overflow-checks off (same as `--release`) — training is
CPU-bound enough that an unoptimized build isn't practical, so plain
`cargo build`/`cargo run` already run at release speed; `--release` still
works too, it's just no longer necessary. `[profile.test]` turns
debug-assertions/overflow-checks back on for `cargo test`, so the
`debug_assert!`s in `board.rs` and integer overflow are still caught when
testing, without slowing down actual training runs.

Dependencies are minimal: `getch` (keyboard input for `manual`) and
`fastrand` (used once, to seed `board.rs`'s internal PRNG randomly at
startup) — no ML or serialization crates.

## Running

### `manual` — play interactively

```
cargo run --bin manual
```

Takes no arguments. Controls: `w`/`a`/`s`/`d` to slide up/left/down/right,
`q` to quit. The board is redrawn in place after each move.

### `train` — train the AI, watch it play, or evaluate it

```
cargo run --bin train [episodes] [weights_path]
cargo run --bin train watch [weights_path]
cargo run --bin train stats [episodes] [weights_path]
```

Three modes, selected by the first argument:

- **Training** (default): `cargo run --bin train [episodes] [weights_path]`
  - `episodes` — number of self-play games to train for, split evenly across
    all worker threads (see "Multithreading" above) — so the actual number
    run is rounded up to a multiple of the thread count. Optional, defaults
    to `75000`.
  - `weights_path` — file to save the trained network weights to. Optional,
    defaults to `weights.bin`.
  - Prints which thread count it's using, then a few-line stats block every
    time a thread finishes a batch of `BATCH_EPISODES` episodes (of any
    starting stage — see "Carousel Shaping" above), e.g.:
    ```
    training on 8 thread(s)
    Episodes: 50000
     Stage 0 Episodes:313  Score:33672  2K: 66% 4K: 24%
     S1: 28% S2: 40% S3: <1% S4: 20% S5: <1% S6: 2% S7: <1%
    ```
    Only `Episodes:` is a running total (of every episode run so far,
    across all threads and starting stages) — everything else is just for
    that one batch, not accumulated. `Stage 0 Episodes:` is how many of
    that batch's episodes started from an empty board; the score and "big"
    tile milestones (2K, 4K, 8K, ...) after it are computed only from those
    (a milestone is only shown once it's been reached in the batch, and
    shows `<1%` rather than `0%` when reached but rounding down; if a batch
    happens to have no from-empty episodes at all, this whole line is
    omitted). `SN: X%` — one per stage that had any episodes start from it
    — is the percentage of episodes starting at stage `N` that advanced to
    a higher one before ending. Saves the weights once every thread has
    finished.

  Example — train for 500,000 episodes and save to `my_weights.bin`:
  ```
  cargo run --bin train 500000 my_weights.bin
  ```

- **Watch**: `cargo run --bin train watch [weights_path]`
  - `weights_path` — file to load previously trained weights from. Optional,
    defaults to `weights.bin`.
  - Loads the network and plays one game by expectimax search (see
    "Expectimax search" above), animating the board to the terminal like
    `manual` does. Prints the search depth it's using first.

  Example — watch the network trained above play:
  ```
  cargo run --bin train watch my_weights.bin
  ```

- **Stats**: `cargo run --bin train stats [episodes] [weights_path]`
  - `episodes` — number of fresh-start games to evaluate, split evenly
    across all worker threads like training does. Optional, defaults to
    `75000` — but note that default predates expectimax search and is far
    too many now (see "Expectimax search" above for why). As a rough
    calibration, 200 games at depth 3 took ~25 seconds on 8 threads, so
    the 75000 default would run for hours; pass a much smaller count
    instead — a few hundred is usually enough for a stable average.
  - `weights_path` — file to load the network to evaluate from. Optional,
    defaults to `weights.bin`.
  - Loads the network and plays that many games from empty by expectimax
    search, *without* updating it (pure evaluation — unlike training, the
    weights file isn't touched), then prints one summary line in the same
    format as training's from-empty stats, prefixed with the search depth
    that produced it (a score only means something alongside the depth it
    was played at), e.g.:
    ```
    200 episodes  depth 3  Score:40802  2K: 71% 4K: 35% 8K: 3%
    ```
    Useful for getting a clean read on how well a trained network actually
    plays, without Carousel Shaping's mid-game starts diluting the numbers.

  Example — evaluate `my_weights.bin` over 500 fresh games:
  ```
  cargo run --bin train stats 500 my_weights.bin
  ```

## Testing

```
cargo test
```

Runs the unit tests for board mechanics (slides, flips, scoring, move
enumeration, normalization, carousel staging), the n-tuple network
(value/update, TC learning behavior, save/load round-trip), and `train`'s
carousel stage buffers and difficulty-weighted stage sampling.

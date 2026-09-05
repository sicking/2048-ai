use auto2048::board::Board;
use auto2048::board::TILE_STRINGS;
use auto2048::ntuple::NTuples;
use std::sync::{Arc, mpsc};
use std::time::Duration;

const DEFAULT_EPISODES: u32 = 75_000;
/// Base learning rate. `×TUPLE_DEFS.len()` (currently 8) relative to a
/// naive `0.1`, to compensate for `NTuples::update`'s per-tuple `/m`
/// normalization (Jaśkowski 2017) — keeps the aggregate step size the same
/// as it would be without that normalization.
const DEFAULT_ALPHA: f32 = 0.800;
/// TD(lambda)/TC(lambda) trace decay rate — Jaśkowski (2017)'s own
/// tuned-best lambda for 2048 n-tuple networks. The trace horizon `h` is
/// derived from this automatically (see `trace_horizon`), so this is the
/// only knob that needs tuning.
const DEFAULT_LAMBDA: f32 = 0.5;
/// Trace contributions with weight (`lambda^k`) below this are dropped —
/// matches Jaśkowski (2017)'s own cutoff, which is what gives `h=3` for
/// `DEFAULT_LAMBDA`.
const LAMBDA_CUTOFF: f32 = 0.1;
const DEFAULT_WEIGHTS_PATH: &str = "weights.bin";

/// Number of self-play episodes each worker thread runs before reporting
/// its batch's stats back to the main thread.
const BATCH_EPISODES: u32 = 5000;

/// How many player moves ahead `watch`/`stats` search (see
/// [`expectimax_move`]). 1 is exactly the greedy `reward + V(afterstate)`
/// policy that training itself uses (see [`best_move`]); each extra ply
/// expands every possible tile spawn and every reply to it, costing
/// roughly `2 * empties * legal_moves` (~40x at 6 empties) more than the
/// ply before it.
const SEARCH_DEPTH: usize = 3;

/// Chance-node branches whose cumulative probability of ever being reached
/// falls below this are not searched — the network's own estimate is used
/// for them instead (see [`expectimax_comp_move`]). Which branches this
/// actually prunes depends on [`SEARCH_DEPTH`]: at depth 3, the deepest
/// chance node is reached with probability `0.9/empties` (a "2" spawn) or
/// `0.1/empties` (a "4" spawn), so `0.01` trims only the "4"-spawn
/// subtrees of early-game boards (11+ empties). Raising it to ~0.03 trims
/// every "4"-spawn subtree — roughly halving the search, at the cost of
/// resolving branches carrying 10% of the probability mass — and it
/// matters far more if `SEARCH_DEPTH` is raised past 3, where the tree
/// grows another ~40x per ply.
const PROB_CUTOFF: f32 = 0.01;

/// A [`SEARCH_DEPTH`] of 0 has no meaning (there'd be no move to pick).
const _: () = assert!(SEARCH_DEPTH >= 1);

/// Minimum tile value to report reach-rates for.
const MIN_MILESTONE: usize = 11;

/// Number of boards kept per carousel stage buffer.
const STAGE_BUFFER_CAPACITY: usize = 1000;

/// Per-thread "Carousel Shaping" state (Jaśkowski 2017): a growable
/// collection of fixed-capacity ring buffers, one per stage above the empty
/// board (stage 0), captured mid-episode whenever a board first reaches
/// that stage. Starting later episodes from a random board sampled out of
/// one of these buffers, instead of always from empty, gives training far
/// more practice at high-value late-game situations than it would
/// otherwise get — those would normally only be reached rarely, deep into
/// long episodes.
struct StageBuffers {
    /// `buffers[stage - 1]` holds boards for `stage` (1..=buffers.len()).
    /// Grows on demand the first time a board reaches a higher stage than
    /// ever seen before — a single move can raise the stage by more than
    /// 1 (see [`Board::stage`]), so intermediate stages can end up with no
    /// boards recorded at all.
    buffers: Vec<Vec<Board>>,
    /// Next write position within each stage's buffer, for ring-buffer
    /// overwrite once that stage's buffer is at capacity.
    next: Vec<usize>,
}

impl StageBuffers {
    fn new() -> Self {
        StageBuffers {
            buffers: Vec::new(),
            next: Vec::new(),
        }
    }

    /// Records `board`, which has just reached `stage` (>= 1).
    fn push(&mut self, stage: i32, board: Board) {
        let stage = stage as usize;
        if stage > self.buffers.len() {
            self.buffers
                .resize_with(stage, || Vec::with_capacity(STAGE_BUFFER_CAPACITY));
            self.next.resize(stage, 0);
        }
        let buffer = &mut self.buffers[stage - 1];
        let next = &mut self.next[stage - 1];
        if buffer.len() < STAGE_BUFFER_CAPACITY {
            buffer.push(board);
        } else {
            buffer[*next] = board;
            *next = (*next + 1) % STAGE_BUFFER_CAPACITY;
        }
    }

    /// Returns a random previously-recorded board for `stage`, or `None` if
    /// none has been recorded yet.
    fn sample(&self, stage: usize) -> Option<Board> {
        let buffer = self.buffers.get(stage - 1)?;
        if buffer.is_empty() {
            None
        } else {
            Some(buffer[fastrand::usize(0..buffer.len())])
        }
    }

    /// Returns the highest stage that currently has at least one recorded
    /// board (0 if none has been recorded yet). Stages below it are
    /// usually, but not guaranteed to be, populated too — a single move
    /// can raise the stage by more than 1 (see [`Board::stage`]), so an
    /// intermediate stage can end up with nothing recorded; `sample()`
    /// simply returns `None` for those, same as for a stage above this one.
    fn max_populated_stage(&self) -> usize {
        self.buffers.len()
    }
}

/// Decay rate for each stage's advancement-rate EMA (see
/// [`StageDifficulty`]): how much weight a single episode's outcome carries
/// in the running average.
const STAGE_DIFFICULTY_EMA_BETA: f32 = 0.02;

/// Floor on a stage's sampling weight (see
/// [`StageDifficulty::choose_stage`]) so a currently-"solved" stage
/// (`success_rate` near 1) still gets sampled occasionally instead of
/// being starved entirely — e.g. in case it gets harder later as the
/// boards carouseled through it shift with the rest of training.
const STAGE_DIFFICULTY_MIN_WEIGHT: f32 = 0.05;

/// Per-thread "curriculum" state that persists for the worker's whole run
/// (unlike the windowed [`BatchStats`]): an exponential moving average of
/// each stage's advancement rate, used to weight which stage each new
/// episode starts from (see [`run_worker`]) — harder stages (lower
/// advancement rate) get proportionally more episodes, so training time
/// goes where the network is currently struggling instead of being spread
/// evenly across stages regardless of difficulty.
struct StageDifficulty {
    /// `success_rate[stage]`, in `[0, 1]`. A stage that's never been tried
    /// starts at 0.0 (treated as maximally "hard"/high priority) rather
    /// than some neutral guess, since a stage just reached for the first
    /// time is, almost by definition, at the current frontier of the
    /// network's ability.
    success_rate: Vec<f32>,
}

impl StageDifficulty {
    fn new() -> Self {
        StageDifficulty {
            success_rate: Vec::new(),
        }
    }

    /// Picks which stage (0..=`max_stage`) the next episode should start
    /// from: a weighted random choice, weighting stage `s` proportional to
    /// `max(1 - success_rate[s], STAGE_DIFFICULTY_MIN_WEIGHT)`.
    fn choose_stage(&mut self, max_stage: usize) -> usize {
        if self.success_rate.len() <= max_stage {
            self.success_rate.resize(max_stage + 1, 0.0);
        }

        let weights: Vec<f32> = self.success_rate[..=max_stage]
            .iter()
            .map(|&rate| (1.0 - rate).max(STAGE_DIFFICULTY_MIN_WEIGHT))
            .collect();
        let total: f32 = weights.iter().sum();

        let mut r = fastrand::f32() * total;
        for (stage, &weight) in weights.iter().enumerate() {
            if r < weight {
                return stage;
            }
            r -= weight;
        }
        max_stage // fallback for float-rounding at the very end of the range
    }

    /// Updates `stage`'s EMA with one episode's outcome.
    fn update(&mut self, stage: usize, advanced: bool) {
        if self.success_rate.len() <= stage {
            self.success_rate.resize(stage + 1, 0.0);
        }
        let rate = &mut self.success_rate[stage];
        *rate += STAGE_DIFFICULTY_EMA_BETA * (advanced as u8 as f32 - *rate);
    }
}

/// Derives the trace horizon `h` (see [`Trace`]) from `lambda`, so only
/// `lambda` needs tuning — `h = ceil(log_lambda(LAMBDA_CUTOFF)) - 1`,
/// clamped to >= 0. `lambda <= 0.0` gives `h = 0` (every update applies only
/// to the current step's afterstate, i.e. plain TD(0)/TC(0) — this
/// degenerates cleanly to that behavior).
fn trace_horizon(lambda: f32) -> usize {
    if lambda <= 0.0 {
        return 0;
    }
    ((LAMBDA_CUTOFF.ln() / lambda.ln()).ceil() - 1.0).max(0.0) as usize
}

/// Sliding window of this episode's last (at most `h+1`) pending visited
/// afterstates, used to spread each step's TD-error back across recent
/// history for TD(lambda)/TC(lambda) learning instead of only updating the
/// current step's afterstate (plain TD(0)/TC(0)). Reused across episodes
/// (like [`StageBuffers`]/[`StageDifficulty`]) and cleared at the start of
/// each one, rather than reallocated.
///
/// This is Jaśkowski (2017)'s **delayed** formulation: rather than
/// re-applying every step's TD-error to every still-buffered state
/// immediately (`O(m*(h+1))` weight-table touches per move, `m` = tuple
/// count), each state's update is deferred until it's `h` steps old and has
/// accumulated (as a single combined raw TD-error, see [`Trace::flush_front`])
/// every contribution it's entitled to, then applied via *one* Temporal
/// Coherence update — `O(m)` weight-table touches per move, independent of
/// `h`, since a small buffer of raw per-step TD-errors (cheap scalars)
/// stands in for repeatedly re-touching the actual weight tables.
///
/// This is not merely a faster reformulation of the immediate/non-delayed
/// version for TC learning specifically: summing several raw TD-errors
/// before applying them is exactly equivalent to applying them one at a
/// time for *plain* TD (addition is associative), but Temporal Coherence's
/// `coherence = |e|/a` is a nonlinear function of the running `e`/`a`
/// history — pre-summing a window's deltas means any sign-cancellation
/// within that window never registers in `e`/`a` at all, only the
/// surviving net total does. So this is a genuinely different algorithm
/// from the immediate/non-delayed version, not just a differently-scheduled
/// version of the same one (Jaśkowski (2017) reports no statistically
/// significant score difference between the two, for what that's worth).
struct Trace {
    lambda: f32,
    h: usize,
    /// This episode's last (at most `h+1`) pending afterstates, oldest
    /// first: each one's board plus its own raw TD-error (not yet
    /// lambda-weighted or combined with any other step's).
    window: std::collections::VecDeque<(Board, f32)>,
}

impl Trace {
    fn new() -> Self {
        Trace {
            lambda: DEFAULT_LAMBDA,
            h: trace_horizon(DEFAULT_LAMBDA),
            window: std::collections::VecDeque::new(),
        }
    }

    /// Resets for a new episode — traces don't carry over between
    /// independent (possibly carousel-started) episodes.
    fn clear(&mut self) {
        self.window.clear();
    }

    /// Records this step's afterstate and raw TD-error, then flushes the
    /// oldest pending afterstate (see [`Trace::flush_front`]) once the
    /// window holds `h+1` entries — it's now received a contribution from
    /// every step it's entitled to (its own, plus `h` more).
    fn record(&mut self, net: &NTuples, afterstate: Board, td_error: f32) {
        self.window.push_back((afterstate, td_error));
        if self.window.len() > self.h {
            self.flush_front(net);
        }
    }

    /// Flushes every still-pending afterstate, in order — each with
    /// whatever partial window it has, since no more future steps will ever
    /// contribute to it this episode. Must be called once at the end of
    /// every episode (the delayed analogue of Jaśkowski (2017)'s `Finally`)
    /// so the last `h` afterstates of a game aren't silently dropped.
    fn finish(&mut self, net: &NTuples) {
        while !self.window.is_empty() {
            self.flush_front(net);
        }
    }

    /// Combines every TD-error still in the window (weighted by
    /// `lambda^offset` from the front) into the front entry's one combined
    /// delta, applies it — scaled by [`DEFAULT_ALPHA`] and split evenly
    /// across its tuples (see [`NTuples::update`]) — via a *single*
    /// Temporal Coherence update, then pops it off.
    fn flush_front(&mut self, net: &NTuples) {
        let combined: f32 = self
            .window
            .iter()
            .enumerate()
            .map(|(offset, &(_, delta))| delta * self.lambda.powi(offset as i32))
            .sum();
        let (board, _) = self.window.pop_front().unwrap();
        net.update(board, DEFAULT_ALPHA * combined);
    }
}

/// Picks the legal move from `board` that maximizes `reward + value(afterstate)`.
/// Returns `(direction, afterstate, reward, value(afterstate))`, or `None`
/// if the board has no legal moves (game over). The returned value is
/// `net.value(afterstate)` alone (not combined with `reward`) so callers
/// can reuse it directly instead of calling `net.value()` on the same
/// board again.
fn best_move(net: &NTuples, board: Board) -> Option<(i32, Board, i32, f32)> {
    board
        .legal_moves()
        .map(|(dir, after, reward)| (dir, after, reward, net.value(after)))
        .max_by(|a, b| (a.2 as f32 + a.3).partial_cmp(&(b.2 as f32 + b.3)).unwrap())
}

/// What the position `board` is worth to the player: the `reward +
/// value(afterstate)` of their best legal move, where the afterstate's
/// value comes from searching `depth` player moves ahead rather than from
/// the network alone. A board with no legal moves left (game over) is
/// worth 0.0 — the same target `run_episode` uses for a terminal next
/// state.
///
/// `prob` is the probability of the search ever reaching `board` at all,
/// threaded down for [`PROB_CUTOFF`] — the player's choice is
/// deterministic, so it passes through unchanged here, and is only divided
/// up among the possible tile spawns in [`expectimax_comp_move`].
///
/// This is the "max" half of the expectimax tree; the game's reply is
/// [`expectimax_comp_move`], and the two recurse into each other until
/// `depth` runs out. [`expectimax_move`] runs the same maximization at the
/// root, where the move itself is wanted and not just what it is worth.
fn expectimax_player_move(net: &NTuples, board: Board, depth: usize, prob: f32) -> f32 {
    board
        .legal_moves()
        .map(|(_, after, reward)| reward as f32 + expectimax_comp_move(net, after, depth - 1, prob))
        .max_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap_or(0.0)
}

/// The expected value of the afterstate `board` (the random tile hasn't
/// spawned yet) over every possible spawn: each empty cell equally likely,
/// holding a "2" with probability 0.9 and a "4" with 0.1 (matching
/// [`Board::comp_move`]), with each resulting position valued by the
/// player's best reply ([`expectimax_player_move`]) — or 0.0 if that
/// position is terminal, the same target `run_episode` uses for a
/// terminal next state.
///
/// Stops and falls back to the network's own estimate of the afterstate
/// once `depth` runs out or `prob` drops below [`PROB_CUTOFF`].
///
/// This is the "chance"/expectation half of the expectimax tree — the
/// game's move, hence the name, mirroring [`Board::comp_move`], which is
/// what actually plays it during a real game.
fn expectimax_comp_move(net: &NTuples, board: Board, depth: usize, prob: f32) -> f32 {
    if depth == 0 || prob < PROB_CUTOFF {
        return net.value(board);
    }

    // A legal move always leaves at least one cell free, so a real
    // afterstate always has somewhere to spawn (the same invariant
    // `Board::comp_move` debug-asserts).
    let empties = board.empty();
    debug_assert!(empties > 0);
    let n = empties as f32;

    let mut sum = 0.0;
    for tile in 0..16 {
        if board.get_tile(tile) == 0 {
            let two = expectimax_player_move(net, board.set_tile(tile, 1), depth, prob * 0.9 / n);
            let four = expectimax_player_move(net, board.set_tile(tile, 2), depth, prob * 0.1 / n);
            sum += 0.9 * two + 0.1 * four;
        }
    }
    sum / n
}

/// Picks the legal move from `board` that maximizes `reward +
/// value(afterstate)`, searching `depth` player moves ahead, from a
/// position certain to be reached (`prob = 1.0`). Returns `(direction,
/// afterstate, reward, value(afterstate))`, or `None` if the board has no
/// legal moves (game over) — the same tuple as [`best_move`], with the
/// last field meaning the same thing (the afterstate's value on its own,
/// *not* combined with `reward`), so the two are drop-in interchangeable.
///
/// This is an exact generalization of [`best_move`]: at `depth == 1` the
/// value of an afterstate is just `net.value(afterstate)`, so both
/// functions compute the identical tuple over the identical
/// `legal_moves()` order with the identical `max_by`.
///
/// The same maximization [`expectimax_player_move`] does one level down,
/// but reporting the chosen move and not only what it is worth. Used by
/// `watch` and `stats` at [`SEARCH_DEPTH`]; training stays on the greedy
/// [`best_move`], whose `net.value(afterstate)` is what its TD(lambda)
/// update bootstraps from (see [`run_episode`]).
fn expectimax_move(net: &NTuples, board: Board, depth: usize) -> Option<(i32, Board, i32, f32)> {
    board
        .legal_moves()
        .map(|(dir, after, reward)| {
            (
                dir,
                after,
                reward,
                expectimax_comp_move(net, after, depth - 1, 1.0),
            )
        })
        .max_by(|a, b| (a.2 as f32 + a.3).partial_cmp(&(b.2 as f32 + b.3)).unwrap())
}

/// Plays one self-play game starting from `start`, using `best_move`,
/// applying a TD(lambda)/TC(lambda) update after every move via `trace`
/// (see [`Trace`]): each step's TD-error, `reward' + V(next_afterstate) -
/// V(afterstate)`, is spread back across the last several afterstates
/// (`reward'`/`next_afterstate` come from the best move out of the
/// resulting next state, or a target of 0 if that state is terminal).
/// Returns the final (game-over) board.
///
/// Whenever a move reaches a new stage, the resulting board is recorded
/// into `stages` (Carousel Shaping, see [`StageBuffers`]) so a later
/// episode can start from it instead of from empty.
fn run_episode(net: &NTuples, start: Board, stages: &mut StageBuffers, trace: &mut Trace) -> Board {
    trace.clear();
    let mut board = start;

    while let Some((_, afterstate, reward, afterstate_value)) = best_move(net, board) {
        let next_board = afterstate.comp_move();

        // A move can only cross into a higher carousel stage if it scored
        // at least 2048 points — the minimum possible reward for a merge
        // that creates a tile worth "2048" or more — so this check is
        // usually skipped.
        if reward >= 2048 {
            let new_stage = next_board.stage();
            if new_stage > board.stage() {
                stages.push(new_stage, next_board);
            }
        }

        let target = match best_move(net, next_board) {
            Some((_, _, next_reward, next_afterstate_value)) => {
                next_reward as f32 + next_afterstate_value
            }
            None => 0.0, // next_board is terminal
        };

        let td_error = target - afterstate_value;
        trace.record(net, afterstate, td_error);
        board = next_board;
    }

    trace.finish(net);
    board
}

/// Aggregated results from one worker thread's reporting window: every
/// episode run in the window (of any starting stage), plus, broken out
/// separately, stats for just the from-empty (stage 0) ones in it and, for
/// every other stage, how many episodes started there and how many of
/// those advanced past their starting stage.
#[derive(Default)]
struct BatchStats {
    /// Every episode run this window, regardless of starting stage.
    total_episodes: u32,
    stage0_score_sum: i64,
    stage0_tile_reached_counts: [u32; 16],
    /// `stage_started[stage]` = how many episodes started at `stage`
    /// (including stage 0, the empty board) this window.
    stage_started: Vec<u32>,
    /// `stage_transitions[stage]` = how many episodes that started at
    /// `stage` advanced past it during play, this window. Always 0 at
    /// index 0 — stage-0 episodes are tracked via `stage0_score_sum`/
    /// `stage0_tile_reached_counts` instead, which are far more
    /// informative than a single advanced-or-not bit for them.
    stage_transitions: Vec<u32>,
}

/// Runs `episodes` self-play episodes against the shared `net`. Reports a
/// window's [`BatchStats`] over `tx` every [`BATCH_EPISODES`] episodes
/// (or fewer, for a final partial window at the end), regardless of how
/// many of those started from empty — carousel-started episodes don't
/// represent a full game, so their score/milestones aren't mixed into
/// `stage0_score_sum`/`stage0_tile_reached_counts` (their score wouldn't
/// include whatever the seed board already earned, and they'd trivially
/// "reach" whatever tile the seed board started with) — instead, each
/// stage they start from bumps that stage's counter in `stage_started`,
/// and, if the episode advances past it, in `stage_transitions` too.
///
/// Maintains its own [`StageBuffers`] (Carousel Shaping) and
/// [`StageDifficulty`] across the whole run: each episode's starting stage
/// is a weighted random pick over 0..=[`StageBuffers::max_populated_stage`]
/// (0 = empty), favoring stages the network is currently struggling to
/// advance past — so the set of candidate stages grows as higher ones are
/// first reached, but which one gets picked each time is driven by
/// difficulty, not a fixed rotation. An intermediate stage can occasionally
/// have nothing recorded (see `StageBuffers::max_populated_stage`), in
/// which case that episode starts empty instead, same as if stage 0 had
/// been picked directly.
fn run_worker(net: &NTuples, episodes: u32, tx: &mpsc::Sender<BatchStats>) {
    let mut stages = StageBuffers::new();
    let mut difficulty = StageDifficulty::new();
    let mut trace = Trace::new();
    let mut stats = BatchStats::default();

    for _ in 0..episodes {
        let max_stage = stages.max_populated_stage();
        let requested_stage = difficulty.choose_stage(max_stage);
        let start = if requested_stage == 0 {
            None
        } else {
            stages.sample(requested_stage)
        }
        .unwrap_or_else(Board::random_start);

        let final_board = run_episode(net, start, &mut stages, &mut trace);
        stats.total_episodes += 1;

        let start_stage = start.stage() as usize;
        let advanced = final_board.stage() > start.stage();
        difficulty.update(start_stage, advanced);

        if stats.stage_started.len() <= start_stage {
            stats.stage_started.resize(start_stage + 1, 0);
            stats.stage_transitions.resize(start_stage + 1, 0);
        }
        stats.stage_started[start_stage] += 1;

        if start_stage == 0 {
            stats.stage0_score_sum += final_board.game_score() as i64;
            for count in &mut stats.stage0_tile_reached_counts[0..=(final_board.max_val() as usize)]
            {
                *count += 1;
            }
        } else if advanced {
            stats.stage_transitions[start_stage] += 1;
        }

        if stats.total_episodes == BATCH_EPISODES {
            let sent = tx.send(std::mem::take(&mut stats));
            if sent.is_err() {
                return; // main thread stopped listening
            }
        }
    }

    // Report any leftover partial window rather than silently dropping it.
    if stats.total_episodes > 0 {
        let _ = tx.send(stats);
    }
}

/// Formats the average score and each "big" tile milestone's reach-rate
/// over `episodes` from-empty games (`score_sum`/`tile_reached_counts`
/// having been accumulated the same way as [`BatchStats`]'s from-empty
/// fields), e.g. `"Score:33672  2K: 66% 4K: 24%"`. Returns `None` if
/// `episodes == 0` (nothing to report yet).
fn format_score_stats(
    episodes: u32,
    score_sum: i64,
    tile_reached_counts: &[u32; 16],
) -> Option<String> {
    if episodes == 0 {
        return None;
    }

    let avg_score = score_sum as f64 / episodes as f64;
    let mut line = format!("Score:{avg_score:.0}");

    let milestones: Vec<String> = tile_reached_counts
        .iter()
        .copied()
        .enumerate()
        .filter(|&(tile, count)| tile >= MIN_MILESTONE && count > 0)
        .map(|(tile, count)| {
            let pct = (count as f64 / episodes as f64 * 100.0).round();
            let label = TILE_STRINGS[tile];
            if pct > 0.0 {
                format!("{label}: {pct}%")
            } else {
                format!("{label}: <1%")
            }
        })
        .collect();
    if !milestones.is_empty() {
        line.push_str("  ");
        line.push_str(&milestones.join(" "));
    }
    Some(line)
}

/// Prints one batch's stats: `total_episodes` (the running total of every
/// episode run so far, across all worker threads and stages, used as this
/// line's label) and, for just this batch, the from-empty episode count,
/// average score, milestone reach-rates, and — for every other stage any
/// episode in this batch started from — what percentage of those episodes
/// advanced past it.
fn print_batch_stats(total_episodes: u64, stats: &BatchStats) {
    let stage0_episodes = stats.stage_started.first().copied().unwrap_or(0);
    let mut line = format!("Episodes: {total_episodes}\n Stage 0 Episodes:{stage0_episodes} ");

    if let Some(score_stats) = format_score_stats(
        stage0_episodes,
        stats.stage0_score_sum,
        &stats.stage0_tile_reached_counts,
    ) {
        line.push(' ');
        line.push_str(&score_stats);
    }

    let transitions: Vec<String> = stats
        .stage_started
        .iter()
        .zip(&stats.stage_transitions)
        .enumerate()
        .skip(1) // stage 0 is covered above, not here
        .filter(|&(_, (&started, _))| started > 0)
        .map(|(stage, (&started, &advanced))| {
            let pct = (advanced as f64 / started as f64 * 100.0).round();
            if pct > 0.0 {
                format!("S{stage}: {pct}%")
            } else {
                format!("S{stage}: <1%")
            }
        })
        .collect();
    if !transitions.is_empty() {
        line.push_str("\n ");
        line.push_str(&transitions.join(" "));
    }

    println!("{line}");
}

/// Trains a fresh network for (approximately) `episodes` self-play games,
/// split evenly across as many worker threads as
/// [`std::thread::available_parallelism`] reports, using TD(lambda)/TC(lambda)
/// (see [`Trace`], which applies [`DEFAULT_LAMBDA`]/[`DEFAULT_ALPHA`]
/// internally). Every thread updates the
/// same shared [`NTuples`] concurrently with no locking (see `ntuple.rs`);
/// each reports a window of [`BatchStats`] as soon as it's done with
/// [`BATCH_EPISODES`] episodes (of any starting stage), printed immediately
/// as it's received (so lines from different threads interleave rather
/// than waiting for all threads to reach the same point) — see
/// [`run_worker`]/[`print_batch_stats`] for what's tracked. Only the total
/// episode count printed is a running total across the whole run; every
/// other number in a printed line is just for that one window. Each thread
/// also cycles its episodes' starting boards through its own
/// [`StageBuffers`] (Carousel Shaping) to give training more practice at
/// late-game situations. Saves the weights to `weights_path` once every
/// thread has finished.
fn train(episodes: u32, weights_path: &str) {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let episodes_per_thread = episodes.div_ceil(num_threads as u32);
    println!("training on {num_threads} thread(s)");

    let net = Arc::new(NTuples::new());
    let (tx, rx) = mpsc::channel();

    let handles: Vec<_> = (0..num_threads)
        .map(|_| {
            let net = Arc::clone(&net);
            let tx = tx.clone();
            std::thread::spawn(move || run_worker(&net, episodes_per_thread, &tx))
        })
        .collect();
    drop(tx); // so `rx`'s iterator ends once every worker's sender is dropped

    let mut total_episodes = 0u64;
    for stats in rx {
        total_episodes += stats.total_episodes as u64;
        print_batch_stats(total_episodes, &stats);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    let net = Arc::try_unwrap(net).unwrap_or_else(|_| panic!("a worker thread outlived its join"));
    net.save(weights_path)
        .unwrap_or_else(|e| panic!("failed to save weights to {weights_path}: {e}"));
    println!("saved weights to {weights_path}");
}

/// Loads a saved network from `weights_path` and plays one game by
/// [`SEARCH_DEPTH`]-ply expectimax search (via [`expectimax_move`]),
/// animating each move to the terminal like `manual.rs`.
fn watch(weights_path: &str) {
    let net = NTuples::load(weights_path)
        .unwrap_or_else(|e| panic!("failed to load weights from {weights_path}: {e}"));

    println!("searching {SEARCH_DEPTH} moves ahead");

    let mut board = Board::random_start();
    board.print(false);

    while let Some((_, afterstate, _, _)) = expectimax_move(&net, board, SEARCH_DEPTH) {
        std::thread::sleep(Duration::from_millis(25));
        board = afterstate.comp_move();
        board.normalize().print(true);
    }

    println!("Game over. Score: {}", board.game_score());
}

/// Plays one game by [`SEARCH_DEPTH`]-ply expectimax search via
/// [`expectimax_move`] (`net` is never updated — no learning happens),
/// starting from a fresh empty board. Returns the final (game-over) board,
/// from which callers can read off this episode's score
/// (`final.game_score()`) and highest tile reached (`final.max_val()`).
fn play_episode(net: &NTuples) -> Board {
    let mut board = Board::random_start();
    while let Some((_, afterstate, _, _)) = expectimax_move(net, board, SEARCH_DEPTH) {
        board = afterstate.comp_move();
    }
    board
}

/// Loads a saved network from `weights_path` and plays (approximately)
/// `episodes` games from empty, split evenly across as many threads as
/// [`std::thread::available_parallelism`] reports, *without* updating the
/// network (pure evaluation by [`SEARCH_DEPTH`]-ply expectimax search —
/// see [`play_episode`]), then prints the
/// aggregate stats: the same average-score/milestone-reach-rate numbers
/// `train` prints for its from-empty episodes (see [`format_score_stats`]),
/// but computed here from every episode, since every episode starts empty
/// in this mode.
fn stats(episodes: u32, weights_path: &str) {
    let net = Arc::new(
        NTuples::load(weights_path)
            .unwrap_or_else(|e| panic!("failed to load weights from {weights_path}: {e}")),
    );

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let episodes_per_thread = episodes.div_ceil(num_threads as u32);

    let handles: Vec<_> = (0..num_threads)
        .map(|_| {
            let net = Arc::clone(&net);
            std::thread::spawn(move || {
                let mut score_sum = 0i64;
                let mut tile_reached_counts = [0u32; 16];
                for _ in 0..episodes_per_thread {
                    let final_board = play_episode(&net);
                    let score = final_board.game_score();
                    let max_tile = final_board.max_val();
                    score_sum += score as i64;
                    for count in &mut tile_reached_counts[0..=(max_tile as usize)] {
                        *count += 1;
                    }
                }
                (score_sum, tile_reached_counts)
            })
        })
        .collect();

    let mut score_sum = 0i64;
    let mut tile_reached_counts = [0u32; 16];
    for handle in handles {
        let (thread_score_sum, thread_tile_reached_counts) = handle.join().unwrap();
        score_sum += thread_score_sum;
        for (total, count) in tile_reached_counts
            .iter_mut()
            .zip(thread_tile_reached_counts)
        {
            *total += count;
        }
    }

    let total_episodes = episodes_per_thread * num_threads as u32;
    match format_score_stats(total_episodes, score_sum, &tile_reached_counts) {
        Some(line) => println!("{total_episodes} episodes  depth {SEARCH_DEPTH}  {line}"),
        None => println!("0 episodes"),
    }
}

/// Entry point. Usage:
/// - `train [episodes] [weights_path]` — run self-play TD(lambda) training.
/// - `train watch [weights_path]` — load saved weights and watch one
///   expectimax-searched game.
/// - `train stats [episodes] [weights_path]` — load saved weights and play
///   `episodes` expectimax-searched games from empty (no learning),
///   printing the aggregate score/milestone stats.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.first().map(String::as_str) == Some("watch") {
        let weights_path = args
            .get(1)
            .map(String::as_str)
            .unwrap_or(DEFAULT_WEIGHTS_PATH);
        watch(weights_path);
        return;
    }

    if args.first().map(String::as_str) == Some("stats") {
        let episodes = args
            .get(1)
            .map(|s| s.parse().expect("episodes must be a number"))
            .unwrap_or(DEFAULT_EPISODES);
        let weights_path = args
            .get(2)
            .map(String::as_str)
            .unwrap_or(DEFAULT_WEIGHTS_PATH);
        stats(episodes, weights_path);
        return;
    }

    let episodes = args
        .first()
        .map(|s| s.parse().expect("episodes must be a number"))
        .unwrap_or(DEFAULT_EPISODES);
    let weights_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or(DEFAULT_WEIGHTS_PATH);

    train(episodes, weights_path);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks `StageBuffers::push`/`sample`: an unrecorded stage samples as
    /// `None`, a recorded board is sampled back out, and pushing past
    /// `STAGE_BUFFER_CAPACITY` overwrites the oldest entry (ring buffer)
    /// rather than growing unboundedly.
    #[test]
    fn stage_buffers() {
        let mut stages = StageBuffers::new();
        assert_eq!(stages.sample(1), None);

        let board = Board(0xb000_0000_0000_0000); // a "2048" tile, stage 1
        stages.push(1, board);
        assert_eq!(stages.sample(1), Some(board));

        // Fill stage 1's buffer past capacity with a distinct board per
        // push; the very first board pushed should have been evicted.
        for i in 0..STAGE_BUFFER_CAPACITY as u64 {
            stages.push(1, Board(i));
        }
        for _ in 0..100 {
            assert_ne!(stages.sample(1), Some(board));
        }
    }

    /// Checks `max_populated_stage()`: 0 when nothing's been recorded, and
    /// tracks the highest stage ever pushed even when a jump (see
    /// `Board::stage`) left a lower intermediate stage with nothing
    /// recorded (`sample()` on that gap stage still correctly reports
    /// `None`, rather than e.g. panicking).
    #[test]
    fn max_populated_stage() {
        let mut stages = StageBuffers::new();
        assert_eq!(stages.max_populated_stage(), 0);

        // A single move can jump straight from stage 1 to stage 5 (see
        // `Board::stage`), leaving stages 2-4 with nothing recorded.
        stages.push(1, Board(0xb000_0000_0000_0000));
        stages.push(5, Board(0xd000_b000_0000_0000));
        assert_eq!(stages.max_populated_stage(), 5);
        assert_eq!(stages.sample(3), None);
        assert!(stages.sample(1).is_some());
        assert!(stages.sample(5).is_some());
    }

    /// Checks `StageDifficulty`'s EMA: a stage that's never been updated
    /// has no entry yet; after one `update(s, true)`, `success_rate` moves
    /// from 0.0 toward 1.0 by exactly `STAGE_DIFFICULTY_EMA_BETA`; repeated
    /// `true` updates keep climbing toward 1.0, and a `false` update brings
    /// it back down.
    #[test]
    fn stage_difficulty_ema() {
        let mut difficulty = StageDifficulty::new();
        assert_eq!(difficulty.success_rate.get(2), None);

        difficulty.update(2, true);
        assert_eq!(difficulty.success_rate[2], STAGE_DIFFICULTY_EMA_BETA);

        for _ in 0..1000 {
            difficulty.update(2, true);
        }
        assert!(difficulty.success_rate[2] > 0.99);

        difficulty.update(2, false);
        assert!(difficulty.success_rate[2] < 0.99);
    }

    /// Checks that `choose_stage()` favors harder stages: with one stage's
    /// EMA driven high (easy) and another's kept at 0 (hard), sampling many
    /// times picks the harder stage substantially more often.
    #[test]
    fn stage_difficulty_favors_harder_stages() {
        let mut difficulty = StageDifficulty::new();
        for _ in 0..1000 {
            difficulty.update(0, true); // easy: success_rate -> ~1.0
            difficulty.update(1, false); // hard: success_rate stays 0.0
        }

        // Weight ratio is STAGE_DIFFICULTY_MIN_WEIGHT (stage 0, floored)
        // to 1.0 (stage 1) — 1:20 with the current constants — so the
        // harder stage should dominate by a wide margin.
        let mut counts = [0u32; 2];
        for _ in 0..2000 {
            counts[difficulty.choose_stage(1)] += 1;
        }
        assert!(counts[1] > counts[0] * 2);
    }

    /// Checks `trace_horizon()` against Jaśkowski (2017)'s own reported
    /// values: `lambda <= 0` needs no lookback at all, and `lambda = 0.5`
    /// (this codebase's default) gives `h = 3`, exactly what the paper
    /// found worked best for 2048.
    #[test]
    fn trace_horizon_matches_paper() {
        assert_eq!(trace_horizon(0.0), 0);
        assert_eq!(trace_horizon(0.5), 3);
    }

    /// Checks that `Trace` genuinely defers: a pending afterstate doesn't
    /// touch the network at all until its window closes (`h+1` total
    /// records including its own), at which point it's flushed with the
    /// combined delta from every step it was entitled to.
    #[test]
    fn delayed_trace_defers_until_flush() {
        let net = NTuples::new();
        let mut trace = Trace::new(); // DEFAULT_LAMBDA = 0.5, h = 3
        // Fully-disjoint uniform boards (every position differs from every
        // other board's), so none of them alias each other's weight-table
        // entries and muddy the result.
        let target = Board(0x1111_1111_1111_1111);
        let others = [
            Board(0x2222_2222_2222_2222),
            Board(0x3333_3333_3333_3333),
            Board(0x4444_4444_4444_4444), // triggers target's flush (h+1'th record)
        ];

        trace.record(&net, target, 1.0);
        assert_eq!(net.value(target), 0.0);
        for &board in &others[..2] {
            trace.record(&net, board, 1.0);
            assert_eq!(net.value(target), 0.0); // still pending
        }

        trace.record(&net, others[2], 1.0);
        // Flushed now, with the combined delta from all h+1=4 steps it was
        // entitled to (weights 1, lambda, lambda^2, lambda^3): 1.875.
        assert!((net.value(target) - DEFAULT_ALPHA * 1.875).abs() < 1e-4);
    }

    /// Checks that delayed TC(lambda) combines a window's deltas into one
    /// before ever touching Temporal Coherence bookkeeping, unlike the
    /// non-delayed version (see `Trace`'s doc comment): if a state's
    /// combined delta happens to cancel out to exactly 0, its entries are
    /// left completely untouched (`e`/`a`/`value` all stay 0), rather than
    /// the non-delayed version's behavior of fully applying the first
    /// delta immediately (moving the value and recording history) and only
    /// partially damping it a step later once the offsetting delta arrives.
    #[test]
    fn delayed_trace_combines_before_coherence() {
        let net = NTuples::new();
        let mut trace = Trace::new(); // h = 3
        let target = Board(0x1111_1111_1111_1111);
        let filler = [
            Board(0x2222_2222_2222_2222),
            Board(0x3333_3333_3333_3333),
            Board(0x4444_4444_4444_4444),
        ];

        trace.record(&net, target, 1.0); // weight 1    -> +1.0
        trace.record(&net, filler[0], -2.0); // weight 0.5  -> -1.0, cancels target's own
        trace.record(&net, filler[1], 0.0); // weight 0.25 -> 0
        trace.record(&net, filler[2], 0.0); // weight 0.125-> 0, triggers target's flush

        // target's combined delta is 1.0 - 1.0 + 0 + 0 = 0.0, so its one
        // and only Temporal Coherence update is a full no-op.
        assert_eq!(net.value(target), 0.0);
    }

    /// A network with a handful of distinct weights applied, so search
    /// results aren't all trivially zero and ties don't dominate.
    fn trained_net() -> NTuples {
        let net = NTuples::new();
        for (i, &bits) in [
            0x0001_0020_0300_1000u64,
            0x0001_0022_0300_1001,
            0x1110_0222_bb0b_e0ee,
            0x530c_50ac_53a0_03ac,
            0x02be_10be_12b0_120e,
        ]
        .iter()
        .enumerate()
        {
            net.update(Board(bits), (i as f32 + 1.0) * 3.0);
        }
        net
    }

    /// Checks that a depth-1 expectimax search is exactly the greedy
    /// policy training uses: `expectimax_move` at depth 1 evaluates
    /// `reward + V(afterstate)` over the same `legal_moves()` order with
    /// the same `max_by` as `best_move`, so both must return the same
    /// tuple.
    #[test]
    fn expectimax_depth_1_matches_greedy() {
        let net = trained_net();
        let boards = [
            Board(0x0001_0020_0300_1000),
            Board(0x0001_0022_0300_1001),
            Board(0x1110_0222_bb0b_e0ee),
            Board(0x530c_50ac_53a0_03ac),
            Board(0x02be_10be_12b0_120e),
            Board(0x0000_0000_0000_1111),
        ];

        for board in boards {
            // Every field, including the afterstate's value — the two
            // return the same tuple, not merely the same chosen move.
            assert_eq!(best_move(&net, board), expectimax_move(&net, board, 1));
        }
    }

    /// Checks that a chance node weights spawns by their real
    /// probabilities, on a position built so the two possible spawns have
    /// visibly different values.
    ///
    /// The board is every distinct tile value in ascending order with only
    /// tile 0 empty, so no two adjacent tiles are equal anywhere. Spawning
    /// a "2" there puts it beside the existing "2" at tile 1, leaving
    /// exactly one merge worth 4 points; spawning a "4" instead leaves a
    /// full board with no merge at all — game over, valued 0. With an
    /// all-zero network the two branches are therefore worth exactly 4 and
    /// 0, so the blend must be `0.9 * 4 + 0.1 * 0` = 3.6 (a 50/50 blend
    /// would give 2.0).
    #[test]
    fn expectimax_comp_move_weights_spawn_probabilities() {
        let net = NTuples::new(); // all-zero: values are pure reward
        let afterstate = Board(0xfedc_ba98_7654_3210);
        assert_eq!(afterstate.empty(), 1);

        // The "2" branch: one merge worth 4, and a zero network on top.
        // Read through `expectimax_move`, which runs the same search but
        // still reports the reward and the afterstate's value separately.
        let (_, _, reward, value) = expectimax_move(&net, afterstate.set_tile(0, 1), 1).unwrap();
        assert_eq!((reward, value), (4, 0.0));
        // The "4" branch: no move at all, so worth 0.
        assert!(afterstate.set_tile(0, 2).game_over());

        assert!((expectimax_comp_move(&net, afterstate, 1, 1.0) - 3.6).abs() < 1e-5);
    }

    /// Checks that `PROB_CUTOFF` really cuts the search off: a branch
    /// reached with probability 0 falls straight back to the network's own
    /// estimate, no matter how much depth is left.
    #[test]
    fn prob_cutoff_stops_search() {
        let net = trained_net();
        let afterstate = Board(0x0001_0020_0300_1000);
        assert_eq!(
            expectimax_comp_move(&net, afterstate, 3, 0.0),
            net.value(afterstate)
        );
    }

    /// Checks that the search reports game over rather than e.g. panicking
    /// on an empty `max_by`, so `watch`/`play_episode`'s loops terminate.
    #[test]
    fn expectimax_move_is_none_at_game_over() {
        let net = trained_net();
        // No empty tiles and no two adjacent tiles equal (same stuck board
        // `board.rs`'s `legal_moves_and_game_over` test uses).
        let stuck = Board(0x1234_5678_9abc_defa);
        assert!(stuck.game_over());
        assert_eq!(expectimax_player_move(&net, stuck, SEARCH_DEPTH, 1.0), 0.0);
        assert!(expectimax_move(&net, stuck, SEARCH_DEPTH).is_none());
    }
}

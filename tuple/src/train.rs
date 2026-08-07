use auto2048::board::Board;
use auto2048::board::TILE_STRINGS;
use auto2048::ntuple::NTuples;
use std::sync::{Arc, mpsc};
use std::time::Duration;

const DEFAULT_EPISODES: u32 = 75_000;
const DEFAULT_ALPHA: f32 = 0.100;
const DEFAULT_WEIGHTS_PATH: &str = "weights.bin";

/// Number of self-play episodes each worker thread runs before reporting
/// its batch's stats back to the main thread.
const BATCH_EPISODES: u32 = 5000;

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

/// Plays one self-play game starting from `start`, using `best_move`,
/// applying an afterstate TD(0) update after every move: `V(afterstate) +=
/// alpha * (reward' + V(next_afterstate) - V(afterstate))`, where
/// `reward'`/`next_afterstate` come from the best move out of the resulting
/// next state (or a target of 0 if that state is terminal). Returns this
/// episode's own score (i.e. not counting whatever score a non-empty
/// `start` already represents) and the highest tile reached.
///
/// Whenever a move reaches a new [`Board::stage`], the resulting board is
/// recorded into `stages` (Carousel Shaping, see [`StageBuffers`]) so a
/// later episode can start from it instead of from empty.
///
/// `net` is only ever accessed through `&NTuples` here, even though this
/// mutates its weights (see `ntuple.rs`) — that's what lets many of these
/// run concurrently against the same shared network.
fn run_episode(net: &NTuples, alpha: f32, start: Board, stages: &mut StageBuffers) -> (i32, i32) {
    let mut board = start;
    let mut score = 0;
    let mut max_tile = 0;

    while let Some((_, afterstate, reward, afterstate_value)) = best_move(net, board) {
        score += reward;
        let next_board = afterstate.comp_move();
        max_tile = max_tile.max(next_board.max_val());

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
        net.update(afterstate, alpha * td_error);
        board = next_board;
    }

    (score, max_tile)
}

/// Aggregated results from one worker thread's batch of episodes.
struct BatchStats {
    episodes: u32,
    score_sum: i64,
    tile_reached_counts: [u32; 16],
}

/// Runs `episodes` self-play episodes against the shared `net`, sending
/// stats over `tx` in batches of [`BATCH_EPISODES]` as soon as each batch
/// finishes (rather than waiting for all of `episodes` to complete).
///
/// Only episodes that start from the empty board are counted toward those
/// batches — carousel-started episodes (see below) don't represent a full
/// game, so mixing their scores/milestones in would misrepresent both
/// (their score wouldn't include whatever the seed board already earned,
/// and they'd trivially "reach" whatever tile the seed board started with).
/// This keeps the reported stats a simple, direct read on how well the
/// network plays from a blank slate, at the cost of them representing a
/// smaller fraction of the total episodes actually run.
///
/// Maintains its own [`StageBuffers`] (Carousel Shaping) across the whole
/// run and cycles each episode's starting board through stages 0
/// (empty) up to the highest stage reached so far: the 1st episode starts
/// empty, the 2nd from a random stage-1 board, the 3rd from stage 2, and so
/// on up to [`StageBuffers::max_populated_stage`], then wraps back to empty
/// — so the cycle length grows over the run as higher stages are first
/// reached. An intermediate stage can occasionally have nothing recorded
/// (see `StageBuffers::max_populated_stage`), in which case that episode
/// just starts empty too.
fn run_worker(net: &NTuples, alpha: f32, episodes: u32, tx: &mpsc::Sender<BatchStats>) {
    let mut stages = StageBuffers::new();

    let mut score_sum = 0i64;
    let mut tile_reached_counts = [0u32; 16];
    let mut stage0_episodes = 0u32;

    for episode_index in 0..episodes {
        let max_stage = stages.max_populated_stage();
        let slot = episode_index as usize % (max_stage + 1);
        let start = if slot == 0 { None } else { stages.sample(slot) }
            .unwrap_or_else(|| Board(0).comp_move().comp_move());

        let (score, max_tile) = run_episode(net, alpha, start, &mut stages);
        if slot != 0 {
            continue; // not a from-empty episode; don't count it in the stats
        }

        score_sum += score as i64;
        for count in &mut tile_reached_counts[0..=(max_tile as usize)] {
            *count += 1;
        }
        stage0_episodes += 1;

        if stage0_episodes == BATCH_EPISODES {
            let stats = BatchStats {
                episodes: stage0_episodes,
                score_sum,
                tile_reached_counts,
            };
            if tx.send(stats).is_err() {
                return; // main thread stopped listening
            }
            score_sum = 0;
            tile_reached_counts = [0u32; 16];
            stage0_episodes = 0;
        }
    }

    // Report any leftover partial batch rather than silently dropping it.
    if stage0_episodes > 0 {
        let stats = BatchStats {
            episodes: stage0_episodes,
            score_sum,
            tile_reached_counts,
        };
        let _ = tx.send(stats);
    }
}

/// Prints one batch's stats: `total_episodes` (the running total of
/// from-empty episodes completed across all worker threads so far, used as
/// this line's label — not the total of *all* episodes run, which is
/// larger once carousel-started ones are counted too) and, for just this
/// batch, the average score and each milestone tile's reach-rate.
fn print_batch_stats(total_episodes: u32, stats: &BatchStats) {
    let avg_score = stats.score_sum as f64 / stats.episodes as f64;
    let mut line = format!("{total_episodes}: Score {avg_score:.0}");
    let milestones: Vec<String> = stats
        .tile_reached_counts
        .iter()
        .copied()
        .enumerate()
        .filter(|&(tile, count)| tile >= MIN_MILESTONE && count > 0)
        .map(|(tile, count)| {
            let pct = (count as f64 / stats.episodes as f64 * 100.0).round();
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
    println!("{line}");
}

/// Trains a fresh network for (approximately) `episodes` self-play games at
/// learning rate `alpha`, split evenly across as many worker threads as
/// [`std::thread::available_parallelism`] reports. Every thread updates the
/// same shared [`NTuples`] concurrently with no locking (see `ntuple.rs`);
/// each reports a batch of [`BATCH_EPISODES`] from-empty episodes' stats as
/// soon as it's done with that batch, printed immediately as it's received
/// (so lines from different threads interleave rather than waiting for all
/// threads to reach the same point). Each thread also cycles its episodes'
/// starting boards through its own [`StageBuffers`] (Carousel Shaping) to
/// give training more practice at late-game situations — those
/// carousel-started episodes aren't from-empty, so they run alongside but
/// aren't reflected in the printed stats (see [`run_worker`]). Saves the
/// weights to `weights_path` once every thread has finished.
fn train(episodes: u32, alpha: f32, weights_path: &str) {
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
            std::thread::spawn(move || run_worker(&net, alpha, episodes_per_thread, &tx))
        })
        .collect();
    drop(tx); // so `rx`'s iterator ends once every worker's sender is dropped

    let mut total_episodes = 0;
    for stats in rx {
        total_episodes += stats.episodes;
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

/// Loads a saved network from `weights_path` and plays one game greedily
/// (via `best_move`), animating each move to the terminal like `manual.rs`.
fn watch(weights_path: &str) {
    let net = NTuples::load(weights_path)
        .unwrap_or_else(|e| panic!("failed to load weights from {weights_path}: {e}"));

    let mut board = Board(0).comp_move().comp_move();
    board.print(false);

    while let Some((_, afterstate, _, _)) = best_move(&net, board) {
        std::thread::sleep(Duration::from_millis(200));
        board = afterstate.comp_move();
        board.print(true);
    }

    println!("Game over. Score: {}", board.game_score());
}

/// Entry point. Usage:
/// - `train [episodes] [weights_path]` — run self-play TD(0) training.
/// - `train watch [weights_path]` — load saved weights and watch a greedy game.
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

    let episodes = args
        .first()
        .map(|s| s.parse().expect("episodes must be a number"))
        .unwrap_or(DEFAULT_EPISODES);
    let weights_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or(DEFAULT_WEIGHTS_PATH);

    train(episodes, DEFAULT_ALPHA, weights_path);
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
}

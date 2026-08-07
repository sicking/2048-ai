use auto2048::board::Board;
use auto2048::board::TILE_STRINGS;
use auto2048::ntuple::NTuples;
use std::sync::{mpsc, Arc};
use std::time::Duration;

const DEFAULT_EPISODES: u32 = 75_000;
const DEFAULT_ALPHA: f32 = 0.100;
const DEFAULT_WEIGHTS_PATH: &str = "weights.bin";

/// Number of self-play episodes each worker thread runs before reporting
/// its batch's stats back to the main thread.
const BATCH_EPISODES: u32 = 5000;

/// Minimum tile value to report reach-rates for.
const MIN_MILESTONE: usize = 11;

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

/// Plays one self-play game using `best_move`, applying an afterstate TD(0)
/// update after every move: `V(afterstate) += alpha * (reward' + V(next_afterstate) - V(afterstate))`,
/// where `reward'`/`next_afterstate` come from the best move out of the
/// resulting next state (or a target of 0 if that state is terminal).
/// Returns the final game score and the highest tile reached.
///
/// `net` is only ever accessed through `&NTuples` here, even though this
/// mutates its weights (see `ntuple.rs`) — that's what lets many of these
/// run concurrently against the same shared network.
fn run_episode(net: &NTuples, alpha: f32) -> (i32, i32) {
    let mut board = Board(0).comp_move().comp_move();
    let mut score = 0;
    let mut max_tile = 0;

    while let Some((_, afterstate, reward, afterstate_value)) = best_move(net, board) {
        score += reward;
        let next_board = afterstate.comp_move();
        max_tile = max_tile.max(next_board.max_val());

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

/// Runs `episodes` self-play episodes against the shared `net`, in batches
/// of [`BATCH_EPISODES`], sending each batch's stats over `tx` as soon as
/// it finishes (rather than waiting for all of `episodes` to complete).
fn run_worker(net: &NTuples, alpha: f32, episodes: u32, tx: &mpsc::Sender<BatchStats>) {
    let mut remaining = episodes;
    while remaining > 0 {
        let batch_size = remaining.min(BATCH_EPISODES);
        let mut score_sum = 0i64;
        let mut tile_reached_counts = [0u32; 16];

        for _ in 0..batch_size {
            let (score, max_tile) = run_episode(net, alpha);
            score_sum += score as i64;
            for count in &mut tile_reached_counts[0..=(max_tile as usize)] {
                *count += 1;
            }
        }

        let stats = BatchStats { episodes: batch_size, score_sum, tile_reached_counts };
        if tx.send(stats).is_err() {
            return; // main thread stopped listening
        }
        remaining -= batch_size;
    }
}

/// Prints one batch's stats: `total_episodes` (the running total completed
/// across all worker threads so far, used as this line's label) and, for
/// just this batch, the average score and each milestone tile's reach-rate.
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
/// each reports a batch of [`BATCH_EPISODES`] episodes' stats as soon as
/// it's done with that batch, printed immediately as it's received (so
/// lines from different threads interleave rather than waiting for all
/// threads to reach the same point). Saves the weights to `weights_path`
/// once every thread has finished.
fn train(episodes: u32, alpha: f32, weights_path: &str) {
    let num_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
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

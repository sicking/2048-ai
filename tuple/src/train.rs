use auto2048::board::Board;
use auto2048::ntuple::NTuples;
use std::time::Duration;

const DEFAULT_EPISODES: u32 = 100_000;
const DEFAULT_ALPHA: f32 = 0.001;
const DEFAULT_WEIGHTS_PATH: &str = "weights.bin";
const REPORT_INTERVAL: u32 = 1000;

/// Picks the legal move from `board` that maximizes `reward + value(afterstate)`.
/// Returns `None` if the board has no legal moves (game over).
fn best_move(net: &NTuples, board: Board) -> Option<(i32, Board, i32)> {
    board
        .legal_moves()
        .map(|(dir, after, reward)| (dir, after, reward, reward as f32 + net.value(after)))
        .max_by(|a, b| a.3.partial_cmp(&b.3).unwrap())
        .map(|(dir, after, reward, _)| (dir, after, reward))
}

/// Plays one self-play game using `best_move`, applying an afterstate TD(0)
/// update after every move: `V(afterstate) += alpha * (reward' + V(next_afterstate) - V(afterstate))`,
/// where `reward'`/`next_afterstate` come from the best move out of the
/// resulting next state (or a target of 0 if that state is terminal).
/// Returns the final game score and the highest tile reached.
fn run_episode(net: &mut NTuples, alpha: f32) -> (i32, i32) {
    let mut board = Board(0).comp_move().comp_move();
    let mut score = 0;
    let mut max_tile = 0;

    while let Some((_, afterstate, reward)) = best_move(net, board) {
        score += reward;
        let next_board = afterstate.comp_move();
        max_tile = max_tile.max(next_board.max_val());

        let target = match best_move(net, next_board) {
            Some((_, next_afterstate, next_reward)) => next_reward as f32 + net.value(next_afterstate),
            None => 0.0, // next_board is terminal
        };

        let td_error = target - net.value(afterstate);
        net.update(afterstate, alpha * td_error);
        board = next_board;
    }

    (score, max_tile)
}

/// Tile milestones to report reach-rates for, as (log2 exponent, label)
/// pairs — e.g. exponent 11 is tile value 2048, labeled "2K".
const MILESTONES: [(i32, &str); 5] = [(11, "2K"), (12, "4K"), (13, "8K"), (14, "16K"), (15, "32K")];

/// Trains a fresh network for `episodes` self-play games at learning rate
/// `alpha`, printing average score and each [`MILESTONES`] tile's reach-rate
/// every [`REPORT_INTERVAL`] episodes, then saves the weights to `weights_path`.
fn train(episodes: u32, alpha: f32, weights_path: &str) {
    let mut net = NTuples::new();
    let mut total_score = 0i64;
    let mut milestone_counts = [0u32; MILESTONES.len()];

    for ep in 1..=episodes {
        let (score, max_tile) = run_episode(&mut net, alpha);
        total_score += score as i64;
        for (count, &(exponent, _)) in milestone_counts.iter_mut().zip(&MILESTONES) {
            if max_tile >= exponent {
                *count += 1;
            }
        }

        if ep % REPORT_INTERVAL == 0 {
            let avg_score = total_score as f64 / REPORT_INTERVAL as f64;
            let mut line = format!("{ep}: Score {avg_score:.0}");
            let milestones: Vec<String> = milestone_counts
                .iter()
                .zip(&MILESTONES)
                .filter(|&(&count, _)| count > 0)
                .map(|(&count, &(_, label))| {
                    let pct = (count as f64 / REPORT_INTERVAL as f64 * 100.0).round();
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

            total_score = 0;
            milestone_counts = [0; MILESTONES.len()];
        }
    }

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

    while let Some((_, afterstate, _)) = best_move(&net, board) {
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
        let weights_path = args.get(1).map(String::as_str).unwrap_or(DEFAULT_WEIGHTS_PATH);
        watch(weights_path);
        return;
    }

    let episodes = args
        .first()
        .map(|s| s.parse().expect("episodes must be a number"))
        .unwrap_or(DEFAULT_EPISODES);
    let weights_path = args.get(1).map(String::as_str).unwrap_or(DEFAULT_WEIGHTS_PATH);

    train(episodes, DEFAULT_ALPHA, weights_path);
}

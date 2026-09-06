//! Expectimax 2048 player driven by a hand-tuned static board heuristic
//! (the "nneo" evaluation: empty tiles, available merges, monotonicity and
//! a penalty on the sum of tile values), as opposed to the learned n-tuple
//! network in `train.rs`.
//!
//! Search depth is chosen dynamically from how crowded the board is and how
//! likely the previous search thought death was, so it digs deeper only
//! when the position is actually dangerous.

use auto2048::atomic_f32::AtomicF32;
use auto2048::board::Board;
use std::collections::HashMap;

/// Chance-node branches whose cumulative probability of ever being reached
/// fall below this are not searched — the static heuristic is used for them
/// instead (see [`expectimax_comp_move`]). The same idea as `train.rs`'s
/// `PROB_CUTOFF`, but set far lower, because this search goes far deeper:
/// `train.rs` searches 3 ply, where 0.01 prunes only "4"-spawn subtrees of
/// early-game boards, while a dangerous board here is searched to 16, where
/// a cutoff that coarse would prune nearly everything below the first few
/// plies.
const PROB_CUTOFF: f32 = 0.0001;

/// Picks the legal slide from `board` leading to the best afterstate,
/// searching `depth` plies ahead from a position certain to be reached
/// (`prob = 1.0`). Returns that afterstate and the probability the game
/// ends within the searched horizon — or `None` if `board` has no legal
/// moves (game over). The value the choice was made on is dropped, having
/// no use beyond the comparison.
///
/// The same maximization [`expectimax_player_move`] does one level down,
/// but reporting the chosen move and not only what it is worth, so
/// [`ai_play`] can play it and can tell game over from a position that
/// merely scores 0.
fn expectimax_move(
    board: Board,
    depth: usize,
    hash: &mut HashMap<Board, (usize, f32, f32)>,
) -> Option<(Board, f32)> {
    board
        .legal_moves()
        .map(|(_, after, _)| {
            let (score, end_prob) = expectimax_comp_move(after, depth - 1, hash, 1.0);
            (after, score, end_prob)
        })
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .map(|(after, _, end_prob)| (after, end_prob))
}

/// Expectimax over the player's move: the best of the legal slides, each
/// valued by the computer's reply. Returns that move's value and the
/// probability the game ends within the searched horizon — a board with no
/// legal moves left (game over) is worth nothing, and dies for certain.
///
/// This is the "max" half of the expectimax tree; the game's reply is
/// [`expectimax_comp_move`], and the two recurse into each other until
/// `depth` runs out. `prob` is the probability of the search ever reaching
/// `board` at all, threaded down for [`PROB_CUTOFF`] — the player's choice
/// is deterministic, so it passes through unchanged here, and is only
/// divided up among the possible tile spawns in [`expectimax_comp_move`].
/// [`expectimax_move`] runs the same maximization at the root, where the
/// move itself is wanted and not just what it is worth.
fn expectimax_player_move(
    board: Board,
    depth: usize,
    hash: &mut HashMap<Board, (usize, f32, f32)>,
    prob: f32,
) -> (f32, f32) {
    // What a board with no legal moves left is worth: nothing, and the
    // game is over for certain.
    const DEAD: (f32, f32) = (0.0, 1.0);

    board
        .legal_moves()
        .map(|(_, after, _)| expectimax_comp_move(after, depth - 1, hash, prob))
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
        .unwrap_or(DEAD)
}

/// The expected value of the afterstate `board` (the random tile hasn't
/// spawned yet) over every possible spawn: each empty cell equally likely,
/// holding a "2" with probability 0.9 and a "4" with 0.1 (matching
/// [`Board::comp_move`]), with each resulting position valued by the
/// player's best reply ([`expectimax_player_move`]).
///
/// Returns the expected value and the probability the game ends within the
/// searched horizon. Stops and falls back to the static heuristic (which
/// reports no chance of death, having looked no further) once `depth` runs
/// out or `prob` drops below [`PROB_CUTOFF`]. `hash` memoizes results per
/// board, keyed with the depth they were searched to.
///
/// This is the "chance"/expectation half of the expectimax tree — the
/// game's move, hence the name, mirroring [`Board::comp_move`], which is
/// what actually plays it during a real game.
fn expectimax_comp_move(
    board: Board,
    depth: usize,
    hash: &mut HashMap<Board, (usize, f32, f32)>,
    prob: f32,
) -> (f32, f32) {
    if depth == 0 || prob < PROB_CUTOFF {
        return (heuristic_score(board), 0.0);
    }

    if let Some(&(hash_depth, score, end_prob)) = hash.get(&board)
        && hash_depth >= depth
    {
        return (score, end_prob);
    }

    // A legal move always leaves at least one cell free, so a real
    // afterstate always has somewhere to spawn (the same invariant
    // `Board::comp_move` debug-asserts).
    let empties = board.empty();
    debug_assert!(empties > 0);
    let n = empties as f32;

    let mut sum = 0.0;
    let mut end_prob = 0.0;
    for tile in 0..16 {
        if board.get_tile(tile) == 0 {
            let two = expectimax_player_move(board.set_tile(tile, 1), depth, hash, prob / n * 0.9);
            let four = expectimax_player_move(board.set_tile(tile, 2), depth, hash, prob / n * 0.1);
            sum += 0.9 * two.0 + 0.1 * four.0;
            end_prob += 0.9 * two.1 + 0.1 * four.1;
        }
    }

    let value = (sum / n, end_prob / n);
    hash.insert(board, (depth, value.0, value.1));
    value
}

const SCORE_LOST_PENALTY: f32 = 200000.0f32;
const SCORE_MONOTONICITY_POWER: f32 = 4.0f32;
const SCORE_MONOTONICITY_WEIGHT: f32 = 47.0f32;
const SCORE_SUM_POWER: f32 = 3.5f32;
const SCORE_SUM_WEIGHT: f32 = 11.0f32;
const SCORE_MERGES_WEIGHT: f32 = 700.0f32;
const SCORE_EMPTY_WEIGHT: f32 = 270.0f32;

/// Heuristic value of every possible 16-bit row (4 tiles), filled in once by
/// [`init_score_table`] before the search starts and only read afterwards.
/// The entries are [`AtomicF32`] purely so the table can live in a `static`
/// and still be written at startup; nothing here is multi-threaded.
static SCORE_TABLE: [AtomicF32; 65536] = [const { AtomicF32::new(0.0) }; 65536];

/// Static evaluation of a board: the sum of [`SCORE_TABLE`] over its 4 rows
/// plus its 4 columns (the rows of its transpose), so both orientations are
/// scored by the same row heuristic.
fn heuristic_score(board: Board) -> f32 {
    let trans = board.transpose();
    SCORE_TABLE[(board.0 & 0xffff) as usize].get()
        + SCORE_TABLE[((board.0 >> 16) & 0xffff) as usize].get()
        + SCORE_TABLE[((board.0 >> 32) & 0xffff) as usize].get()
        + SCORE_TABLE[((board.0 >> 48) & 0xffff) as usize].get()
        + SCORE_TABLE[(trans.0 & 0xffff) as usize].get()
        + SCORE_TABLE[((trans.0 >> 16) & 0xffff) as usize].get()
        + SCORE_TABLE[((trans.0 >> 32) & 0xffff) as usize].get()
        + SCORE_TABLE[((trans.0 >> 48) & 0xffff) as usize].get()
}

/// Fills in [`SCORE_TABLE`] by scoring all 65536 rows. Must be called once
/// before any search.
fn init_score_table() {
    for (n, entry) in SCORE_TABLE.iter().enumerate() {
        let vals = [n & 0xf, (n >> 4) & 0xf, (n >> 8) & 0xf, (n >> 12) & 0xf];

        let mut sum = 0f32;
        let mut empty = 0;
        let mut merges = 0;
        let mut counter = 0;
        let mut prev = 0;
        for rank in vals.iter() {
            sum += (*rank as f32).powf(SCORE_SUM_POWER);
            if *rank == 0 {
                empty += 1;
            } else {
                if prev == *rank {
                    counter += 1;
                } else if counter > 0 {
                    merges += 1 + counter;
                    counter = 0;
                }
                prev = *rank;
            }
        }
        if counter > 0 {
            merges += 1 + counter;
        }

        let mut monotonicity_left = 0f32;
        let mut monotonicity_right = 0f32;
        for i in 1..4 {
            if vals[i - 1] > vals[i] {
                monotonicity_left += (vals[i - 1] as f32).powf(SCORE_MONOTONICITY_POWER)
                    - (vals[i] as f32).powf(SCORE_MONOTONICITY_POWER);
            } else {
                monotonicity_right += (vals[i] as f32).powf(SCORE_MONOTONICITY_POWER)
                    - (vals[i - 1] as f32).powf(SCORE_MONOTONICITY_POWER);
            }
        }

        let score = SCORE_LOST_PENALTY
            + SCORE_EMPTY_WEIGHT * (empty as f32)
            + SCORE_MERGES_WEIGHT * (merges as f32)
            - SCORE_MONOTONICITY_WEIGHT * monotonicity_left.min(monotonicity_right)
            - SCORE_SUM_WEIGHT * sum;
        entry.set(score);
    }
}

/// How likely the last search found death to be, which picks the depth the
/// next search runs at.
#[derive(Debug)]
enum DeathRisk {
    Zero,
    Low,
    High,
    VeryHigh,
}

/// Plays one full game, printing the board after every move if `print` is
/// set. Returns the final score.
fn ai_play(print: bool) {
    let mut board = Board::random_start();

    let mut hash = HashMap::new();

    let mut risk = DeathRisk::Zero;
    let mut first_print = true;

    'episode_loop: loop {
        if print {
            board.print(!first_print);
            first_print = false;
        }

        hash.clear();

        // This value should never be used. But the compiler doesn't
        // realize we always run the while statement at least once
        let mut best_board = Board(0);
        let mut searched_depth = 0;
        let mut depth;

        // Search at increasing depth for as long as the death probability
        // the last pass came back with calls for a deeper one.
        while {
            depth = match risk {
                DeathRisk::Zero => board.distinct().saturating_sub(3).max(4) as usize,
                DeathRisk::Low => board.distinct().saturating_sub(1).max(4) as usize,
                DeathRisk::High => (board.distinct() + 1).max(4) as usize,
                DeathRisk::VeryHigh => 16,
            };
            depth > searched_depth
        } {
            let best_move = expectimax_move(board, depth, &mut hash);
            let Some(best) = best_move else {
                break 'episode_loop;
            };
            best_board = best.0;
            let best_end_prob = best.1;

            searched_depth = depth;

            risk = if best_end_prob > 0.05 {
                DeathRisk::VeryHigh
            } else if best_end_prob > 0.001 {
                DeathRisk::High
            } else if best_end_prob > 0.0 {
                DeathRisk::Low
            } else {
                DeathRisk::Zero
            };

            if print {
                print!(
                    "Death prob: {:.9}, Depth: {} Risk: {:?}          \n\x1b[1A",
                    best_end_prob, depth, risk
                );
            }
        }

        debug_assert!(best_board != Board(0));
        board = best_board.comp_move();
    }

    if !print {
        println!("Score: {}", board.game_score());
    }
}

fn main() {
    init_score_table();

    ai_play(true);
    println!();
}

//! Expectimax 2048 player driven by a hand-tuned static board heuristic
//! (the "nneo" evaluation: empty tiles, available merges, monotonicity and
//! a penalty on the sum of tile values), as opposed to the learned n-tuple
//! network in `train.rs`.
//!
//! Search depth is chosen dynamically from how crowded the board is and how
//! likely the previous search thought death was, so it digs deeper only
//! when the position is actually dangerous.

use auto2048::board::Board;
use std::collections::HashMap;

/// Expectimax over the computer's move: averages the value of every tile
/// the computer could spawn (90% a "2", 10% a "4") across every empty
/// position. Returns the expected board value and the probability that the
/// game ends within the searched horizon.
///
/// `prob` is the probability of actually reaching this node, used to cut
/// off branches too unlikely to matter. `hash` memoizes results per board,
/// keyed with the depth they were searched to.
fn ai_comp_move(
    board: Board,
    depth: i32,
    hash: &mut HashMap<Board, (i32, f32, f32)>,
    prob: f32,
) -> (f32, f32) {
    if depth <= 0 || prob < 0.0001 {
        return (heuristic_score(board), 0f32);
    }

    if let Some(entry) = hash.get(&board) {
        let (hash_depth, score, end_prob) = *entry;
        if hash_depth >= depth {
            return (score, end_prob);
        }
    }

    let empty = board.empty();
    debug_assert!(empty != 0);

    let prob1 = prob / (empty as f32) * 0.9;
    let prob2 = prob / (empty as f32) * 0.1;

    let mut score = 0f32;
    let mut end_prob = 0f32;
    for tile in 0..16 {
        if board.get_tile(tile) == 0 {
            let (move_score_1, move_end_prob_1) =
                ai_player_move(board.set_tile(tile, 1), depth, hash, prob1);
            let (move_score_2, move_end_prob_2) =
                ai_player_move(board.set_tile(tile, 2), depth, hash, prob2);
            score += move_score_1 * 0.9 + move_score_2 * 0.1;
            end_prob += move_end_prob_1 * 0.9 + move_end_prob_2 * 0.1;
        }
    }

    score /= empty as f32;
    end_prob /= empty as f32;

    hash.insert(board, (depth, score, end_prob));

    (score, end_prob)
}

/// Expectimax over the player's move: takes the best of the legal slides.
/// Returns that move's value and the probability the game ends within the
/// searched horizon — a board with no legal move left scores 0 and reports
/// a death probability of 1.
fn ai_player_move(
    board: Board,
    depth: i32,
    hash: &mut HashMap<Board, (i32, f32, f32)>,
    prob: f32,
) -> (f32, f32) {
    let mut score = 0f32;
    let mut end_prob = 1f32;

    for (_, new_board, _) in board.legal_moves() {
        let (move_score, move_end_prob) = ai_comp_move(new_board, depth - 1, hash, prob);
        if move_score > score {
            score = move_score;
            end_prob = move_end_prob;
        }
    }

    (score, end_prob)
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
static mut SCORE_TABLE: [f32; 65536] = [0f32; 65536];

/// Reads `SCORE_TABLE[n]`. Rust 2024 forbids references to a `static mut`,
/// so go through a raw pointer.
#[inline(always)]
unsafe fn score_at(n: usize) -> f32 {
    unsafe { *(&raw const SCORE_TABLE).cast::<f32>().add(n) }
}

/// Static evaluation of a board: the sum of [`SCORE_TABLE`] over its 4 rows
/// plus its 4 columns (the rows of its transpose), so both orientations are
/// scored by the same row heuristic.
fn heuristic_score(board: Board) -> f32 {
    let trans = board.transpose();
    unsafe {
        score_at((board.0 & 0xffff) as usize)
            + score_at(((board.0 >> 16) & 0xffff) as usize)
            + score_at(((board.0 >> 32) & 0xffff) as usize)
            + score_at(((board.0 >> 48) & 0xffff) as usize)
            + score_at((trans.0 & 0xffff) as usize)
            + score_at(((trans.0 >> 16) & 0xffff) as usize)
            + score_at(((trans.0 >> 32) & 0xffff) as usize)
            + score_at(((trans.0 >> 48) & 0xffff) as usize)
    }
}

/// Fills in [`SCORE_TABLE`] by scoring all 65536 rows. Must be called once
/// before any search.
fn init_score_table() {
    for n in 0..65536 {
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
        unsafe {
            *(&raw mut SCORE_TABLE).cast::<f32>().add(n) = score;
        }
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
fn ai_play(print: bool) -> i32 {
    let mut board = Board::random_start();

    let mut hash = HashMap::new();

    let mut risk = DeathRisk::Zero;
    let mut first_print = true;

    loop {
        if print {
            board.print(!first_print);
            first_print = false;
        }

        hash.clear();

        let mut best_board = None;
        let mut searched_depth = 0;
        let mut depth;

        // Search at increasing depth for as long as the death probability
        // the last pass came back with calls for a deeper one.
        while {
            depth = match risk {
                DeathRisk::Zero => std::cmp::max(3, board.distinct() as i32 - 4),
                DeathRisk::Low => std::cmp::max(3, board.distinct() as i32 - 2),
                DeathRisk::High => std::cmp::max(3, board.distinct() as i32),
                DeathRisk::VeryHigh => 15,
            };
            depth > searched_depth
        } {
            best_board = None;
            let mut bestexp = 0f32;
            let mut best_end_prob = 0f32;

            for (_, new_board, _) in board.legal_moves() {
                let (exp, end_prob) = ai_comp_move(new_board, depth, &mut hash, 1f32);
                if exp > bestexp {
                    bestexp = exp;
                    best_board = Some(new_board);
                    best_end_prob = end_prob;
                }
            }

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

        let Some(new_board) = best_board else {
            break;
        };

        board = new_board.comp_move();
    }

    if !print {
        println!("Score: {}", board.game_score());
    }

    board.game_score()
}

fn main() {
    init_score_table();

    ai_play(true);
    println!();
}

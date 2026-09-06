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

#[cfg(test)]
mod tests {
    use super::*;

    /// Fills in [`SCORE_TABLE`] once for the whole test binary. Tests run in
    /// parallel and every one of them needs the table, so guard it the way
    /// `board.rs` guards its RNG seed rather than re-running it per test.
    fn init() {
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(init_score_table);
    }

    /// A full board with no two adjacent tiles equal — the same stuck board
    /// `board.rs`'s `legal_moves_and_game_over` test uses.
    const STUCK: Board = Board(0x1234_5678_9abc_defa);

    /// Asserts two heuristic scores agree. They come out of sums of the same
    /// eight row scores in different orders, so they can differ in the last
    /// couple of ulps; a genuine mismatch is hundreds of points wide.
    fn assert_close(a: f32, b: f32) {
        assert!(
            (a - b).abs() <= 1e-5 * a.abs().max(1.0),
            "expected {a} and {b} to agree"
        );
    }

    /// Pins [`init_score_table`] and [`heuristic_score`] to exact arithmetic
    /// on the one board whose score can be worked out by hand: empty. Every
    /// row is 4 zeros, so it has no tile sum, no merges and no monotonicity
    /// either way, leaving `SCORE_LOST_PENALTY + 4 * SCORE_EMPTY_WEIGHT` per
    /// row — counted over 4 rows plus 4 columns.
    ///
    /// The values are integers well under 2^24, so `f32` holds them and
    /// their sum exactly and this can assert equality outright.
    #[test]
    fn empty_board_scores_the_weights_directly() {
        init();
        let row = SCORE_LOST_PENALTY + 4.0 * SCORE_EMPTY_WEIGHT;
        assert_eq!(heuristic_score(Board(0)), 8.0 * row);
    }

    /// Checks the claim in [`heuristic_score`]'s doc that scoring the rows
    /// plus the transpose's rows makes the evaluation blind to orientation:
    /// every flip and transpose of a board must score the same.
    ///
    /// It holds because a row's score is itself unchanged by reversing it —
    /// tile sum and empty count don't depend on order, merge runs keep their
    /// lengths, and the monotonicity term takes the min of the two
    /// directions, which reversal merely swaps.
    #[test]
    fn heuristic_score_ignores_orientation() {
        init();
        for board in [
            Board(0x0001_0020_0300_1000),
            Board(0x1234_5678_9abc_def0),
            Board(0x0000_0000_0000_1111),
            Board(0x530c_50ac_53a0_03ac),
        ] {
            let expected = heuristic_score(board);
            assert_close(heuristic_score(board.transpose()), expected);
            assert_close(heuristic_score(board.flip_horiz()), expected);
            assert_close(heuristic_score(board.flip_vert()), expected);
            assert_close(heuristic_score(board.flip_horiz().flip_vert()), expected);
            assert_close(heuristic_score(board.transpose().flip_horiz()), expected);
        }
    }

    /// Checks both of [`expectimax_comp_move`]'s stopping conditions hand
    /// back the static heuristic, reporting no chance of death because they
    /// looked no further: `depth` running out, and `prob` falling below
    /// [`PROB_CUTOFF`] with depth to spare.
    #[test]
    fn search_cutoffs_fall_back_to_the_heuristic() {
        init();
        let board = Board(0x0001_0020_0300_1000);
        let expected = (heuristic_score(board), 0.0);

        let mut hash = HashMap::new();
        assert_eq!(expectimax_comp_move(board, 0, &mut hash, 1.0), expected);
        assert_eq!(expectimax_comp_move(board, 9, &mut hash, 0.0), expected);
    }

    /// Checks the game-over cases of the two maximizing halves: with no
    /// legal move to pick, [`expectimax_player_move`] falls back to its
    /// `DEAD` default — worth nothing, dying for certain — and
    /// [`expectimax_move`] reports `None` instead of panicking on an empty
    /// `max_by`, which is what ends `ai_play`'s loop.
    #[test]
    fn game_over_ends_both_maximizations() {
        init();
        assert!(STUCK.game_over());

        let mut hash = HashMap::new();
        assert_eq!(expectimax_player_move(STUCK, 4, &mut hash, 1.0), (0.0, 1.0));
        assert_eq!(expectimax_move(STUCK, 4, &mut hash), None);
    }

    /// Checks that certain death is propagated back up through a chance
    /// node, since that probability is the whole input to `ai_play`'s
    /// [`DeathRisk`] state machine.
    ///
    /// The board is [`STUCK`] with its bottom-right tile cleared, so it has
    /// exactly one empty cell, and neither tile that can spawn there matches
    /// its neighbours — every spawn leaves a full board with no merge
    /// anywhere. So both branches of the chance node are terminal, and the
    /// node must come back worth nothing with a death probability of 1.
    #[test]
    fn certain_death_propagates_through_a_chance_node() {
        init();
        let afterstate = Board(STUCK.0 & !0xf);
        assert_eq!(afterstate.empty(), 1);
        assert!(afterstate.set_tile(0, 1).game_over());
        assert!(afterstate.set_tile(0, 2).game_over());

        let mut hash = HashMap::new();
        assert_eq!(
            expectimax_comp_move(afterstate, 4, &mut hash, 1.0),
            (0.0, 1.0)
        );
    }

    /// Checks that a depth-1 search is exactly the greedy heuristic policy:
    /// at depth 1 every afterstate is valued by [`expectimax_comp_move`] at
    /// depth 0, which is [`heuristic_score`] itself, so [`expectimax_move`]
    /// must pick whatever move the heuristic alone ranks highest — and
    /// report no chance of death, having looked no further.
    ///
    /// This is nneo's version of `train.rs`'s `expectimax_depth_1_matches_
    /// greedy`, which pins its depth-1 search to `best_move` the same way.
    #[test]
    fn depth_1_is_greedy_on_the_heuristic() {
        init();
        for board in [
            Board(0x0001_0020_0300_1000),
            Board(0x1234_5678_9abc_def0),
            Board(0x530c_50ac_53a0_03ac),
        ] {
            // The same iteration order and `max_by` the search uses, so ties
            // break identically.
            let greedy = board
                .legal_moves()
                .map(|(_, after, _)| (after, heuristic_score(after)))
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .map(|(after, _)| after);

            let mut hash = HashMap::new();
            assert_eq!(
                expectimax_move(board, 1, &mut hash),
                greedy.map(|after| (after, 0.0)),
                "board {board:?}"
            );
        }
    }

    /// Checks the memo's depth guard: an entry may serve a search that asked
    /// for its depth or less, but a deeper search has to redo the work
    /// rather than accept the shallower answer.
    ///
    /// Seeds the table with a value the search could never produce (real
    /// scores run into the millions, via `SCORE_LOST_PENALTY`), so a hit is
    /// unmistakable.
    #[test]
    fn memo_serves_only_searches_no_deeper_than_the_entry() {
        init();
        let board = Board(0x1234_5678_9abc_0000);
        let planted = (42.0, 0.25);

        let mut hash = HashMap::new();
        hash.insert(board, (2, planted.0, planted.1));

        // Asked for depth 2, entry holds depth 2: served from the memo.
        assert_eq!(expectimax_comp_move(board, 2, &mut hash, 1.0), planted);
        // Asked for depth 3: recomputed, and the entry replaced.
        assert_ne!(expectimax_comp_move(board, 3, &mut hash, 1.0), planted);
        assert_ne!(hash[&board], (2, planted.0, planted.1));
    }
}

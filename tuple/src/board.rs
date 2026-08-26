#![allow(dead_code)]

extern crate std;

/// A 2048 board packed into a `u64`: 16 tiles of 4 bits each.
///
/// Tile `i` occupies bits `[4*i, 4*i+4)`, tile 0 being the lowest nibble.
/// Each nibble stores the tile's log2 value (0 = empty, 1 = "2", 2 = "4", ...
/// up to 15 = "32K"), not the raw tile value. Tiles are laid out row-major
/// from the top-left corner: tile 0 is the top-left board position, tile 15
/// the bottom-right, row = `tile / 4`, column = `tile % 4`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Board(pub u64);

pub const TILE_STRINGS: [&str; 16] = [
    "", "2", "4", "8", "16", "32", "64", "128", "256", "512", "1K", "2K", "4K", "8K", "16K", "32K",
];

impl Board {
    /// Prints the board and its score to the terminal.
    ///
    /// If `overwrite` is true, first moves the cursor up so the previous
    /// call's output is redrawn in place instead of scrolling.
    pub fn print(self, overwrite: bool) {
        if overwrite {
            print!("\x1b[10A");
        }
        print!("+---+---+---+---+\n");
        for n in 0..16 {
            print!("|{:>3}", TILE_STRINGS[self.get_tile(n) as usize]);
            if (n % 4) == 3 {
                print!("|\n+---+---+---+---+\n");
            }
        }
        println!("Score: {}  ", self.game_score());
    }

    /// Returns the number of empty tiles on the board.
    pub fn empty(self) -> i32 {
        // Naive reference implementation, checked against the bit-trick
        // result below via `debug_assert!`.
        fn empty_debug(board: Board) -> i32 {
            let mut empty = 0;
            for i in 0..16 {
                if board.get_tile(i) == 0 {
                    empty += 1;
                }
            }
            empty
        }

        let b =
            !(self.0 | (self.0 >> 1) | (self.0 >> 2) | (self.0 >> 3)) & 0x1111_1111_1111_1111u64;
        let n1 = (b + (b >> 4) + (b >> 8) + (b >> 12)) & 0x000f_000f_000f_000fu64;
        let n2 = (n1 + (n1 >> 16) + (n1 >> 32) + (n1 >> 48)) & 0x1f;
        debug_assert!((n2 as i32) == empty_debug(self));
        n2 as i32
    }

    /// Returns the number of distinct non-empty tile values present on the board.
    pub fn distinct(self) -> u8 {
        let mut bits = 0usize;
        let mut b = self.0;
        while b != 0 {
            bits |= 1 << (b & 0xf);
            b >>= 4;
        }

        // Don't count empty tiles.
        bits &= !1usize;

        let mut count = 0;
        while bits != 0 {
            bits &= bits - 1;
            count += 1;
        }
        count
    }

    /// Returns the largest tile's log2 value (e.g. 11 for a "2048" tile).
    pub fn max_val(self) -> i32 {
        let mut max = 0;
        for pos in 0..16 {
            max = std::cmp::max(max, self.get_tile(pos));
        }
        max
    }

    /// Returns this board's "carousel" stage (Jaśkowski 2017): the sum,
    /// over every tile valued "2048" or more, of how many "2048"s worth of
    /// value it represents — a "2048" tile contributes 1, a "4096"
    /// contributes 2, an "8192" contributes 4, and so on, doubling per tile
    /// level. E.g. a board with one "8192" tile and one "2048" tile is
    /// stage 5 (4 + 1). Used to bucket self-play boards for Carousel
    /// Shaping (see `train.rs`), which starts some training episodes
    /// mid-game from a previously-seen board at a given stage instead of
    /// always from empty.
    pub fn stage(self) -> i32 {
        let mut stage = 0;
        for pos in 0..16 {
            let val = self.get_tile(pos);
            if val >= 11 {
                stage += 1 << (val - 11);
            }
        }
        stage
    }

    /// Returns the log2 value stored at tile position `tile` (0..16).
    pub fn get_tile(self, tile: i32) -> i32 {
        debug_assert!(tile >= 0 && tile < 16);
        ((self.0 >> (tile * 4)) & 0xf) as i32
    }

    /// Returns a copy of the board with `val` written into the (currently
    /// empty) tile position `tile`.
    pub fn set_tile(self, tile: i32, val: i32) -> Board {
        debug_assert_eq!(self.get_tile(tile), 0);
        Board(self.0 | (val as u64) << (tile * 4))
    }

    /// Spawns a random tile (90% a "2", 10% a "4") into a random empty
    /// position and returns the resulting board. Panics (in debug builds)
    /// if the board has no empty tiles.
    pub fn comp_move(self) -> Board {
        debug_assert!(self.empty() > 0);
        let size = self.empty();
        let mut n = rng(size);
        debug_assert!(self.0 == 0 || n < self.empty());
        let mut pos = -1;
        while n >= 0 {
            pos += 1;
            if self.get_tile(pos) == 0 {
                n -= 1;
            }
        }
        let four = rng(10) == 0;
        self.set_tile(pos, if four { 2 } else { 1 })
    }

    /// Returns a fresh starting board: empty, with two random tiles spawned
    /// (via [`Board::comp_move`]), as a new game of 2048 begins.
    pub fn random_start() -> Board {
        Board(0).comp_move().comp_move()
    }

    /// Slides the board in direction `dir` (0 = left, 1 = up, 2 = right,
    /// 3 = down), merging equal adjacent tiles as in standard 2048. Returns
    /// the resulting board and the score gained from any merges (see
    /// [`Board::game_score`]) — the same board and a score of 0 if the move
    /// is illegal (nothing to slide/merge in that direction).
    pub fn slide(self, dir: i32) -> (Board, i32) {
        match dir {
            0 => self.slide_left(),
            1 => self.slide_up(),
            2 => self.slide_right(),
            3 => self.slide_down(),
            _ => panic!("unknown direction"),
        }
    }

    /// Slides all tiles upward, merging equal adjacent tiles. Implemented
    /// by transposing, reusing the row-based `SLIDE_LEFT_TABLE`, then
    /// transposing back. Returns the resulting board and the score gained
    /// from any merges (see [`Board::game_score`]).
    pub fn slide_up(self) -> (Board, i32) {
        let (bits, score) = apply_row_table(self.transpose().0, &SLIDE_LEFT_TABLE);
        (Board(bits).transpose(), score)
    }

    /// Slides all tiles downward, merging equal adjacent tiles. Implemented
    /// by transposing, reusing the row-based `SLIDE_RIGHT_TABLE`, then
    /// transposing back. Returns the resulting board and the score gained
    /// from any merges (see [`Board::game_score`]).
    pub fn slide_down(self) -> (Board, i32) {
        let (bits, score) = apply_row_table(self.transpose().0, &SLIDE_RIGHT_TABLE);
        (Board(bits).transpose(), score)
    }

    /// Slides all tiles left, merging equal adjacent tiles. Each 16-bit
    /// row is looked up directly in the precomputed `SLIDE_LEFT_TABLE`.
    /// Returns the resulting board and the score gained from any merges
    /// (see [`Board::game_score`]).
    pub fn slide_left(self) -> (Board, i32) {
        let (bits, score) = apply_row_table(self.0, &SLIDE_LEFT_TABLE);
        (Board(bits), score)
    }

    /// Slides all tiles right, merging equal adjacent tiles. Each 16-bit
    /// row is looked up directly in the precomputed `SLIDE_RIGHT_TABLE`.
    /// Returns the resulting board and the score gained from any merges
    /// (see [`Board::game_score`]).
    pub fn slide_right(self) -> (Board, i32) {
        let (bits, score) = apply_row_table(self.0, &SLIDE_RIGHT_TABLE);
        (Board(bits), score)
    }

    /// Returns the standard 2048 score for the board: the sum, over every
    /// tile, of the points that would be earned by merging up to that
    /// tile's value (`(val - 1) * 2^val`).
    pub fn game_score(self) -> i32 {
        let mut score: i32 = 0;
        for pos in 0..16 {
            let val = ((self.0 >> (pos * 4)) & 0xf) as i32;
            if val >= 2 {
                score += (val - 1) * (1 << val);
            }
        }
        score
    }

    /// Returns the board transposed (rows become columns), via bit-twiddling.
    pub fn transpose(self) -> Board {
        let a1 = self.0 & 0xf0f0_0f0f_f0f0_0f0f_u64;
        let a2 = self.0 & 0x0000_f0f0_0000_f0f0_u64;
        let a3 = self.0 & 0x0f0f_0000_0f0f_0000_u64;
        let a = a1 | (a2 << 12) | (a3 >> 12);
        let b1 = a & 0xff00_ff00_00ff_00ff_u64;
        let b2 = a & 0x00ff_00ff_0000_0000_u64;
        let b3 = a & 0x0000_0000_ff00_ff00_u64;
        Board(b1 | (b2 >> 24) | (b3 << 24))
    }

    /// Returns the board reflected across its horizontal centerline (row 0
    /// swaps with row 3, row 1 with row 2 — i.e. flipped upside-down).
    pub fn flip_horiz(self) -> Board {
        let a1 = self.0 & 0xffff_0000_ffff_0000_u64; // 1030
        let a2 = self.0 & 0x0000_ffff_0000_ffff_u64; // 0204
        let a = a1 | a2.rotate_right(32); // 1432
        Board(a.rotate_left(16)) // 4321
    }

    /// Returns the board reflected across its vertical centerline (each
    /// row's tile order reversed left-to-right).
    pub fn flip_vert(self) -> Board {
        let a1 = self.0 & 0xf000_f000_f000_f000_u64;
        let a2 = self.0 & 0x0f00_0f00_0f00_0f00_u64;
        let a3 = self.0 & 0x00f0_00f0_00f0_00f0_u64;
        let a4 = self.0 & 0x000f_000f_000f_000f_u64;
        Board(a1 >> 12 | a2 >> 4 | a3 << 4 | a4 << 12)
    }

    /// Returns an iterator over the board's 8 dihedral symmetries
    /// (rotations and reflections), one board per iteration.
    #[cfg(feature = "symmetries")]
    pub fn symmetries(self) -> BoardSymIter {
        BoardSymIter { op: 0, board: self }
    }

    /// Returns each legal move as `(direction, afterstate, reward)`, for the
    /// directions (see [`slide`](Self::slide) for the direction encoding)
    /// that actually change the board. `reward` is the score gained by that
    /// move (equivalent to `afterstate.game_score() - self.game_score()`,
    /// but read directly off `slide`'s slide-table lookup instead of
    /// rescanning the whole board before and after).
    pub fn legal_moves(self) -> impl Iterator<Item = (i32, Board, i32)> {
        (0..4).filter_map(move |dir| {
            let (after, reward) = self.slide(dir);
            if after == self {
                None
            } else {
                Some((dir, after, reward))
            }
        })
    }

    /// Returns true if the board has no legal moves left (game over).
    pub fn game_over(self) -> bool {
        self.legal_moves().next().is_none()
    }

    /// Returns a canonical orientation of this board, obtained via flips and
    /// (possibly) a transpose — never a rotation, so it's cheap and doesn't
    /// require trying all 8 dihedral symmetries. Boards that are equivalent
    /// up to this set of transformations normalize to the same result,
    /// which lets the n-tuple network in [`crate::ntuple`] treat them
    /// identically instead of learning each orientation separately.
    ///
    /// Finds the highest-valued tile and the second-highest-valued tile
    /// (ties broken in favor of whichever is scanned first from the
    /// top-left corner), flips the board so the highest tile ends up in the
    /// top-left quadrant (as close to the top-left corner as flips alone
    /// can get it), then transposes if needed so the highest tile ends up
    /// on or above the main diagonal (the upper-right side of the board) —
    /// and, if it's exactly on the diagonal, so the second-highest tile
    /// ends up on or above the diagonal too.
    pub fn normalize(self) -> Board {
        // Position (value, tile index) of the highest and second-highest
        // tiles, scanning from the top-left corner so ties favor the tile
        // already closest to it.
        let mut best = (-1, 0);
        let mut second = (-1, 0);
        for tile in 0..16 {
            let val = self.get_tile(tile);
            if val > best.0 {
                second = best;
                best = (val, tile);
            } else if val > second.0 {
                second = (val, tile);
            }
        }

        // (row, col) of a tile index, 0-based from the top-left corner.
        fn row_col(tile: i32) -> (i32, i32) {
            (tile / 4, tile % 4)
        }

        let (mut best_row, mut best_col) = row_col(best.1);
        let (mut second_row, mut second_col) = row_col(second.1);

        let mut board = self;
        if best_row >= 2 {
            board = board.flip_horiz();
            best_row = 3 - best_row;
            second_row = 3 - second_row;
        }
        if best_col >= 2 {
            board = board.flip_vert();
            best_col = 3 - best_col;
            second_col = 3 - second_col;
        }
        if best_row > best_col {
            board = board.transpose();
        } else if best_row == best_col && second_row > second_col {
            board = board.transpose();
        }
        board
    }
}

/// Iterator over a board's 8 dihedral symmetries, returned by
/// [`Board::symmetries`].
#[cfg(feature = "symmetries")]
pub struct BoardSymIter {
    op: i32,
    board: Board,
}

#[cfg(feature = "symmetries")]
impl Iterator for BoardSymIter {
    type Item = Board;

    /// Applies the next flip/transpose in the sequence and returns the
    /// resulting board, or `None` after all 8 symmetries have been yielded.
    fn next(&mut self) -> Option<Board> {
        // Might be simper to simply alternate calls to flip_horiz/transpose
        if self.op % 2 == 1 {
            self.board = self.board.flip_horiz();
        } else if self.op == 2 || self.op == 6 {
            self.board = self.board.flip_vert();
        } else if self.op == 4 {
            self.board = self.board.transpose();
        } else if self.op == 8 {
            return None;
        }
        self.op += 1;
        return Some(self.board);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks slide_up/down/left/right against hand-computed expected boards.
    #[test]
    fn sliding() {
        assert_eq!(
            Board(0x0001_0001_0002_0003).slide_down().0,
            Board(0x0002_0002_0003_0000)
        );
        assert_eq!(
            Board(0x0001_0001_0002_0003).slide_up().0,
            Board(0x0000_0002_0002_0003)
        );
        assert_eq!(
            Board(0x0001_0020_0300_1000).slide_up().0,
            Board(0x0000_0000_0000_1321)
        );
        assert_eq!(
            Board(0x0001_0020_0300_1001).slide_down().0,
            Board(0x1322_0000_0000_0000)
        );
        assert_eq!(
            Board(0x0001_0022_0300_1001).slide_down().0,
            Board(0x1321_0002_0001_0000)
        );
        assert_eq!(
            Board(0x1111_0000_0000_0000).slide_left().0,
            Board(0x0022_0000_0000_0000)
        );
        assert_eq!(
            Board(0x2235_0000_0000_0000).slide_right().0,
            Board(0x3350_0000_0000_0000)
        );
        assert_eq!(
            Board(0xcbbc_0010_0600_8000).slide_left().0,
            Board(0x0ccc_0001_0006_0008)
        );
        assert_eq!(
            Board(0x5550_0333_aa0a_c0cc).slide_left().0,
            Board(0x0056_0034_00ab_00cd)
        );
        assert_eq!(
            Board(0x1110_0222_bb0b_e0ee).slide_right().0,
            Board(0x2100_3200_cb00_fe00)
        );
        assert_eq!(
            Board(0x530c_50ac_53a0_03ac).slide_down().0,
            Board(0x64bd_53ac_0000_0000)
        );
        assert_eq!(
            Board(0x02be_10be_12b0_120e).slide_up().0,
            Board(0x0000_0000_12be_23cf)
        );
    }

    /// Cross-checks `slide_*`'s returned score (read directly off the
    /// slide-table lookups) against the same amount computed the slow but
    /// obviously-correct way — `game_score()` before and after — for every
    /// board/direction pair in `sliding()` above.
    #[test]
    fn slide_scores_match_game_score_delta() {
        let cases: &[(Board, fn(Board) -> (Board, i32))] = &[
            (Board(0x0001_0001_0002_0003), Board::slide_down),
            (Board(0x0001_0001_0002_0003), Board::slide_up),
            (Board(0x0001_0020_0300_1000), Board::slide_up),
            (Board(0x0001_0020_0300_1001), Board::slide_down),
            (Board(0x0001_0022_0300_1001), Board::slide_down),
            (Board(0x1111_0000_0000_0000), Board::slide_right),
            (Board(0x2235_0000_0000_0000), Board::slide_left),
            (Board(0xcbbc_0010_0600_8000), Board::slide_right),
            (Board(0x5550_0333_aa0a_c0cc), Board::slide_right),
            (Board(0x1110_0222_bb0b_e0ee), Board::slide_left),
            (Board(0x530c_50ac_53a0_03ac), Board::slide_down),
            (Board(0x02be_10be_12b0_120e), Board::slide_up),
        ];

        for &(board, slide) in cases {
            let (after, score) = slide(board);
            assert_eq!(score, after.game_score() - board.game_score());
        }
    }

    /// Checks flip_vert, flip_horiz, and transpose against expected boards.
    #[test]
    fn flipping() {
        assert_eq!(
            Board(0x0001_0a01_0002_0003).flip_vert(),
            Board(0x1000_10a0_2000_3000)
        );
        assert_eq!(
            Board(0x1234_5678_9abc_def0).flip_vert(),
            Board(0x4321_8765_cba9_0fed)
        );
        assert_eq!(
            Board(0x1234_5678_9abc_def0).flip_horiz(),
            Board(0xdef0_9abc_5678_1234)
        );
        assert_eq!(
            Board(0x0101_2233_feef_ddee).flip_horiz(),
            Board(0xddee_feef_2233_0101)
        );
        assert_eq!(
            Board(0x1234_5678_9abc_def0).transpose(),
            Board(0x159d_26ae_37bf_48c0)
        );
        assert_eq!(
            Board(0x100a_02b0_0c30_d004).transpose(),
            Board(0x100d_02c0_0b30_a004)
        );
    }

    /// Checks that `symmetries()` yields exactly the 8 expected dihedral transforms.
    #[cfg(feature = "symmetries")]
    #[test]
    fn iter() {
        let mut ans = vec![
            Board(0x1234_0000_0000_0000),
            Board(0x1000_2000_3000_4000),
            Board(0x4321_0000_0000_0000),
            Board(0x0001_0002_0003_0004),
            Board(0x0000_0000_0000_4321),
            Board(0x0004_0003_0002_0001),
            Board(0x0000_0000_0000_1234),
            Board(0x4000_3000_2000_1000),
        ];
        for board in Board(0x1234_0000_0000_0000).symmetries() {
            let pos = ans.iter().position(|x| *x == board);
            ans.remove(pos.unwrap());
        }
        assert!(ans.is_empty());
    }

    /// Checks `empty()` and `get_tile()`/`set_tile()` round-tripping.
    #[test]
    fn basic() {
        assert_eq!(Board(0).empty(), 16);
        assert_eq!(Board(0x1234_5678_9abc_def0).empty(), 1);
        assert_eq!(Board(0xffff_ffff_ffff_ffff).empty(), 0);
        assert_eq!(Board(0x1111_1111_1111_1111).empty(), 0);
        assert_eq!(Board(0x1030_0608_90b0_0ef0).empty(), 8);
        assert_eq!(
            Board(0x0001_0002_0003_0004).set_tile(2, 1),
            Board(0x0001_0002_0003_0104)
        );
        assert_eq!(
            Board(0x0001_0002_0003_0004).set_tile(3, 2),
            Board(0x0001_0002_0003_2004)
        );
        assert_eq!(
            Board(0x0001_0002_0003_0004).set_tile(14, 0xa),
            Board(0x0a01_0002_0003_0004)
        );
        assert_eq!(Board(0x0123_4567_89ab_cdef).get_tile(15), 0x0);
        assert_eq!(Board(0x0123_4567_89ab_cdef).get_tile(14), 0x1);
        assert_eq!(Board(0x0123_4567_89ab_cdef).get_tile(13), 0x2);
        assert_eq!(Board(0x0123_4567_89ab_cdef).get_tile(5), 0xa);
        assert_eq!(Board(0x0123_4567_89ab_cdef).get_tile(4), 0xb);
        assert_eq!(Board(0x0123_4567_89ab_cdef).get_tile(3), 0xc);
    }

    /// Checks `stage()` at, just below, and above the "2048" threshold.
    #[test]
    fn stage() {
        assert_eq!(Board(0).stage(), 0);
        assert_eq!(Board(0xa000_0000_0000_0000).stage(), 0); // 1024, not yet a stage
        assert_eq!(Board(0xb000_0000_0000_0000).stage(), 1); // 2048
        assert_eq!(Board(0xc000_0000_0000_0000).stage(), 2); // 4096
        assert_eq!(Board(0xf000_0000_0000_0000).stage(), 16); // 32K = 16 "2048"s

        // An 8192 tile (worth 4) plus a separate 2048 tile (worth 1) is
        // stage 5, not just the max tile's own stage (4).
        assert_eq!(Board(0xd000_b000_0000_0000).stage(), 5);
    }

    /// Checks `legal_moves()` and `game_over()` on boards with and without
    /// available merges, and verifies the reward returned by `legal_moves()`.
    #[test]
    fn legal_moves_and_game_over() {
        // A board with empty tiles always has legal moves and isn't game over.
        let mergeable = Board(0x0000_0000_0000_0001);
        assert!(!mergeable.game_over());
        assert!(mergeable.legal_moves().count() > 0);

        // No empty tiles and no two adjacent tiles are equal: no legal moves.
        let stuck = Board(0x1234_5678_9abc_defa);
        assert!(stuck.game_over());
        assert_eq!(stuck.legal_moves().count(), 0);

        // Reward equals the score gained by the move (merge value only).
        let board = Board(0x0000_0000_0000_1111);
        let (dir, after, reward) = board.legal_moves().next().unwrap();
        assert_eq!(dir, 0); // slide_left
        assert_eq!(after, Board(0x0000_0000_0000_0022));
        assert_eq!(reward, after.game_score() - board.game_score());
        assert_eq!(reward, 8); // two merges of "2" tiles into "4" tiles: 2 * 4
    }

    /// Checks `normalize()` on a couple of hand-picked boards: an
    /// already-canonical one (unchanged), and the same position with the
    /// highest/second-highest tiles at the opposite corners (normalizes to
    /// the same canonical board).
    #[test]
    fn normalize() {
        let canonical = Board(0x0000_0000_0000_e00f); // tile0=0xf, tile3=0xe
        assert_eq!(canonical.normalize(), canonical);

        let flipped = Board(0xf00e_0000_0000_0000); // tile15=0xf, tile12=0xe
        assert_eq!(flipped.normalize(), canonical);
    }

    /// Checks that `normalize()` always leaves the highest-valued tile on
    /// or above the main diagonal (row <= col, the "upper-right" side of
    /// the board), no matter which of the 16 positions it started at.
    #[test]
    fn normalize_best_tile_upper_right() {
        for start in 0..16 {
            let board = Board(0).set_tile(start, 0xf);
            let normalized = board.normalize();
            let best = (0..16).find(|&t| normalized.get_tile(t) == 0xf).unwrap();
            let (row, col) = (best / 4, best % 4);
            assert!(
                row <= col,
                "start={start}: best tile ended up at ({row},{col}) in {normalized:?}"
            );
        }
    }

    /// Checks that the second-highest tile's position only affects the
    /// transpose decision when the highest tile sits exactly on the main
    /// diagonal — if the highest tile is already strictly on one side of
    /// the diagonal, its own position alone decides, regardless of where
    /// the second-highest tile is.
    #[test]
    fn normalize_second_tile_only_breaks_diagonal_tie() {
        // Highest tile on the diagonal (row 1, col 1); second tile below
        // the diagonal (row 1, col 0) triggers a transpose...
        let second_below = Board(0).set_tile(5, 0xf).set_tile(4, 0xe);
        assert_eq!(
            second_below.normalize(),
            Board(0).set_tile(5, 0xf).set_tile(1, 0xe)
        );

        // ...but a second tile already on or above the diagonal (row 0,
        // col 1) doesn't.
        let second_above = Board(0).set_tile(5, 0xf).set_tile(1, 0xe);
        assert_eq!(second_above.normalize(), second_above);

        // Highest tile already strictly above the diagonal (row 0, col 1):
        // no transpose, even though the second tile (row 1, col 0) is below
        // it — which would trigger a transpose if the highest tile were on
        // the diagonal instead, as in `second_below` above.
        let best_above = Board(0).set_tile(1, 0xf).set_tile(4, 0xe);
        assert_eq!(best_above.normalize(), best_above);

        // Highest tile strictly below the diagonal (row 1, col 0): a
        // transpose happens regardless of where the second tile is.
        let best_below = Board(0).set_tile(4, 0xf).set_tile(1, 0xe);
        assert_eq!(
            best_below.normalize(),
            Board(0).set_tile(1, 0xf).set_tile(4, 0xe)
        );
    }

    /// Checks that every flip/transpose combination of a board (all tile
    /// values distinct, so there's no tie-breaking ambiguity) normalizes to
    /// the same canonical board.
    #[test]
    fn normalize_symmetry_invariance() {
        let board = Board(0x1234_5678_9abc_def0);
        let canonical = board.normalize();

        for &h in &[false, true] {
            for &v in &[false, true] {
                for &t in &[false, true] {
                    let mut b = board;
                    if h {
                        b = b.flip_horiz();
                    }
                    if v {
                        b = b.flip_vert();
                    }
                    if t {
                        b = b.transpose();
                    }
                    assert_eq!(b.normalize(), canonical);
                }
            }
        }
    }
}

/// One row's slide-table entry: the resulting row after sliding/merging it,
/// paired with the score gained from any merges within it (see
/// [`Board::game_score`] — each merge scores the raw value of the tile it
/// produces, e.g. merging two "4" tiles scores 8). [`apply_row_table`] looks
/// this up 4 times (once per row) and sums the scores, so a whole board's
/// slide result and score gained come from 4 table lookups instead of a
/// full 16-tile rescan before and after.
#[derive(Clone, Copy)]
struct SlideResult {
    row: u16,
    score: i32,
}

/// Precomputed slide-right result (and score gained) for every possible
/// 16-bit row (4 tiles).
const SLIDE_LEFT_TABLE: [SlideResult; 65536] = compute_slide_table(false);
/// Precomputed slide-left result (and score gained) for every possible
/// 16-bit row (4 tiles).
const SLIDE_RIGHT_TABLE: [SlideResult; 65536] = compute_slide_table(true);

/// Looks up all 4 rows packed into `bits` (one per 16-bit lane) against
/// `table`, returning the combined resulting bits (each row's result
/// recombined into its original lane) and the total score gained across all
/// 4 rows.
fn apply_row_table(bits: u64, table: &[SlideResult; 65536]) -> (u64, i32) {
    let r0 = table[((bits >> 0) & 0xffff) as usize];
    let r1 = table[((bits >> 16) & 0xffff) as usize];
    let r2 = table[((bits >> 32) & 0xffff) as usize];
    let r3 = table[((bits >> 48) & 0xffff) as usize];
    (
        (r0.row as u64) << 0
            | (r1.row as u64) << 16
            | (r2.row as u64) << 32
            | (r3.row as u64) << 48,
        r0.score + r1.score + r2.score + r3.score,
    )
}

/// Builds a lookup table mapping every possible 16-bit row (4 tiles, 4 bits
/// each) to the row that results from sliding and merging it toward one
/// end, and the score gained from any merges (see [`SlideResult`]).
/// Slide-left rows are computed by reversing, sliding right, and reversing
/// back (`reverse = true`); `reverse = false` builds the slide-right table
/// directly. Score doesn't depend on tile order, so it's never reversed —
/// only the resulting row is.
const fn compute_slide_table(reverse: bool) -> [SlideResult; 65536] {
    let mut table = [SlideResult { row: 0, score: 0 }; 65536];
    let mut n: usize = 0;
    while n < 65536 {
        let vals = [
            (n >> 0) & 0xf,
            (n >> 4) & 0xf,
            (n >> 8) & 0xf,
            (n >> 12) & 0xf,
        ];

        let mut res = vals[0] as u16;
        let mut score: i32 = 0;
        let mut merge_val = vals[0];
        let mut dest_pos = if merge_val == 0 { -4 } else { 0 };
        let mut pos: usize = 1;
        while pos < 4 {
            let val = vals[pos];

            if val == 0 {
                // do nothing
            } else if val == merge_val {
                if (res >> dest_pos) & 0xf != 15 {
                    res += (1 as u16) << dest_pos;
                    score += 1 << (val + 1); // raw value of the merged tile
                }
                merge_val = 0;
            } else {
                dest_pos += 4;
                merge_val = val;
                res |= (val as u16) << dest_pos;
            }
            pos += 1;
        }

        /// Reverses the order of the 4 nibbles within a 16-bit row.
        #[rustfmt::skip]
        const fn reverse_row(row: usize) -> usize {
            ((row & 0xf000) >> 12) |
            ((row & 0x0f00) >> 4) |
            ((row & 0x00f0) << 4) |
            ((row & 0x000f) << 12)
        }

        let row = if reverse {
            reverse_row(res as usize) as u16
        } else {
            res
        };
        let index = if reverse { reverse_row(n) } else { n };
        table[index] = SlideResult { row, score };

        n += 1;
    }

    return table;
}

/// Mutable state for the xorshift PRNG used by [`Board::comp_move`],
/// randomly seeded on first use (see [`init_seed`]).
static mut SEED: u32 = 0;

/// Guards one-time random initialization of `SEED`.
static SEED_INIT: std::sync::Once = std::sync::Once::new();

/// Seeds `SEED` with a random, non-zero value from `fastrand` the first time
/// it's called; a no-op on every later call.
fn init_seed() {
    SEED_INIT.call_once(|| {
        // xorshift never advances past a seed of 0, so avoid it.
        let seed = fastrand::u32(1..=u32::MAX);
        unsafe {
            SEED = seed;
        }
    });
}

/// Returns a pseudo-random number in `0..max` using a simple xorshift32
/// generator seeded from the global, non-reentrant `SEED`.
fn rng(max: i32) -> i32 {
    init_seed();
    let mut x = unsafe { SEED };
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    unsafe {
        SEED = x;
    }
    (x % (max as u32)) as i32
}

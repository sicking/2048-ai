use crate::board::Board;
use std::fs::File;
use std::io::{self, Read, Write};

/// Number of board positions in each tuple.
const TUPLE_LEN: usize = 4;
/// Number of distinct weight entries per tuple: one per possible combination
/// of tile values (16 possible log2 values per position).
const TABLE_SIZE: usize = 1 << (4 * TUPLE_LEN); // 16^4 = 65536

/// The board positions (see [`Board`] layout) making up each tuple: the 4
/// rows and 4 columns of the board.
pub const TUPLE_DEFS: &[[usize; TUPLE_LEN]] = &[
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [8, 9, 10, 11],
    [12, 13, 14, 15],
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
];

/// Computes the weight-table index for one tuple on a given board, by
/// packing that tuple's tile values (4 bits each) into a single integer.
fn tuple_index(board: Board, positions: &[usize; TUPLE_LEN]) -> usize {
    positions
        .iter()
        .fold(0usize, |idx, &p| (idx << 4) | board.get_tile(p as i32) as usize)
}

/// A linear n-tuple network value function: the estimated value of a board
/// is the sum, over each tuple in [`TUPLE_DEFS`], of that tuple's weight for
/// the tile values currently at its board positions.
pub struct NTuples {
    weights: Vec<Vec<f32>>,
}

impl NTuples {
    /// Creates a new network with all weights initialized to zero.
    pub fn new() -> Self {
        NTuples {
            weights: TUPLE_DEFS.iter().map(|_| vec![0.0f32; TABLE_SIZE]).collect(),
        }
    }

    /// Returns the network's estimated value for `board`: the sum of each
    /// tuple's weight for its active entry on this board. `board` is
    /// normalized first (see [`Board::normalize`]) so that boards equivalent
    /// up to flips/transpose share the same weights.
    pub fn value(&self, board: Board) -> f32 {
        let board = board.normalize();
        TUPLE_DEFS
            .iter()
            .zip(&self.weights)
            .map(|(def, table)| table[tuple_index(board, def)])
            .sum()
    }

    /// Adds `delta` to each tuple's active weight entry for `board` (after
    /// normalizing it, as in [`NTuples::value`]). This is the TD(0) gradient
    /// step for a linear model: every active feature moves by the full
    /// `delta` (typically `learning_rate * td_error`).
    pub fn update(&mut self, board: Board, delta: f32) {
        let board = board.normalize();
        for (def, table) in TUPLE_DEFS.iter().zip(self.weights.iter_mut()) {
            table[tuple_index(board, def)] += delta;
        }
    }

    /// Writes all weight tables to `path` as raw little-endian `f32` bytes,
    /// in [`TUPLE_DEFS`] order.
    pub fn save(&self, path: &str) -> io::Result<()> {
        let mut f = File::create(path)?;
        for table in &self.weights {
            for &w in table {
                f.write_all(&w.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// Loads weight tables previously written by [`NTuples::save`] from `path`.
    pub fn load(path: &str) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut buf = [0u8; 4];
        let mut weights = Vec::with_capacity(TUPLE_DEFS.len());
        for _ in TUPLE_DEFS {
            let mut table = vec![0.0f32; TABLE_SIZE];
            for w in table.iter_mut() {
                f.read_exact(&mut buf)?;
                *w = f32::from_le_bytes(buf);
            }
            weights.push(table);
        }
        Ok(NTuples { weights })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks that `update()` moves `value()` by the expected amount and
    /// doesn't leak into boards with disjoint tuple values.
    #[test]
    fn value_and_update() {
        let mut net = NTuples::new();
        let board = Board(0x1234_5678_9abc_def0);
        assert_eq!(net.value(board), 0.0);

        net.update(board, 1.5);
        assert_eq!(net.value(board), TUPLE_DEFS.len() as f32 * 1.5);

        // A different board with disjoint tuple values doesn't share weights.
        let other = Board(0);
        assert_eq!(net.value(other), 0.0);
    }

    /// Checks that `save()` followed by `load()` reproduces the same values.
    #[test]
    fn save_and_load_roundtrip() {
        let dir = std::env::temp_dir();
        let path = dir.join("ntuple_test_weights.bin");
        let path = path.to_str().unwrap();

        let mut net = NTuples::new();
        net.update(Board(0x1234_5678_9abc_def0), 2.5);
        net.save(path).unwrap();

        let loaded = NTuples::load(path).unwrap();
        assert_eq!(net.value(Board(0x1234_5678_9abc_def0)), loaded.value(Board(0x1234_5678_9abc_def0)));

        std::fs::remove_file(path).unwrap();
    }
}

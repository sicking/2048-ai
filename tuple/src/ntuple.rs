use crate::board::Board;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::sync::atomic::{AtomicU32, Ordering};

/// The board positions (see [`Board`] layout) making up each tuple: a mix of
/// L-shaped and rectangular hexominoes plus 2x2 squares, rather than plain
/// rows/columns, so each tuple captures 2D adjacency instead of a single
/// straight line. Tuples may have different lengths; each tuple's weight
/// table size is derived from its own length (see [`table_size`]).
pub const TUPLE_DEFS: &[&[usize]] = &[
    &[0, 1, 2, 3, 4, 5],
    &[0, 1, 2, 3, 7, 6],
    &[4, 5, 6, 7],
    &[8, 9, 10, 12, 13, 14],
    &[9, 10, 11, 13, 14, 15],
    &[4, 5, 8, 9],
    &[5, 6, 9, 10],
    &[6, 7, 10, 11],
];

/// Number of distinct weight-table entries for a tuple of the given length:
/// one per possible combination of tile values (16 possible log2 values per
/// position).
fn table_size(def: &[usize]) -> usize {
    1 << (4 * def.len())
}

/// Computes the weight-table index for one tuple on a given board, by
/// packing that tuple's tile values (4 bits each) into a single integer.
fn tuple_index(board: Board, positions: &[usize]) -> usize {
    positions.iter().fold(0usize, |idx, &p| {
        (idx << 4) | board.get_tile(p as i32) as usize
    })
}

/// Number of tuples in [`TUPLE_DEFS`], and thus the fixed length of an
/// [`BoardEntries`].
const NUM_TUPLES: usize = TUPLE_DEFS.len();

/// The weight-table index each tuple in [`TUPLE_DEFS`] activates for one
/// (normalized) board — `entries[tuple]` is the table index for tuple
/// number `tuple`. Returned by [`NTuples::active_entries`]; consumed by
/// [`NTuples::update_entries`] and `train.rs`'s TD(lambda) trace replay
/// (`Trace`), which keeps a short history of these to spread credit back
/// across recently-visited afterstates. A newtype (rather than a bare
/// `[usize; NUM_TUPLES]`/`Vec<usize>`) so it's unambiguous, wherever it's
/// passed around, that these are per-tuple weight-table indices and not
/// some other array of `usize` — and, being a fixed-size array under the
/// hood, avoids a heap allocation per board (unlike the `Vec<usize>` this
/// used to be).
#[derive(Clone)]
pub struct BoardEntries([usize; NUM_TUPLES]);

impl std::ops::Deref for BoardEntries {
    type Target = [usize; NUM_TUPLES];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// An `f32` stored atomically, with relaxed (unsynchronized) loads/stores —
/// used so `NTuples`'s weight tables can be shared and updated concurrently
/// across threads without locks. `Relaxed` is fine here: training doesn't
/// need any ordering guarantees relative to other memory, just a
/// well-defined (non-torn) read/write of each individual value. Concurrent
/// updates from different threads can still race and lose or clobber each
/// other's changes — that's an accepted tradeoff for lock-free parallel
/// training (the "Hogwild!" approach to parallel SGD), not something this
/// type tries to prevent.
#[derive(Default)]
struct AtomicF32(AtomicU32);

impl AtomicF32 {
    fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }

    fn set(&self, value: f32) {
        self.0.store(value.to_bits(), Ordering::Relaxed);
    }
}

/// One weight table entry: the learned value plus the Temporal Coherence
/// bookkeeping for it, stored together (rather than in separate parallel
/// arrays) so that a lookup/update touches one contiguous chunk of memory
/// instead of scattering across multiple large tables.
#[derive(Default)]
struct Entry {
    /// The learned weight.
    value: AtomicF32,
    /// Running sum of every signed delta ever applied to `value`.
    e: AtomicF32,
    /// Running sum of the absolute value of every delta ever applied.
    a: AtomicF32,
}

/// A linear n-tuple network value function: the estimated value of a board
/// is the sum, over each tuple in [`TUPLE_DEFS`], of that tuple's weight for
/// the tile values currently at its board positions.
///
/// `value()`/`update()` both take `&self`, not `&mut self`: weight entries
/// are stored atomically (see [`AtomicF32`]), so an `NTuples` can be shared
/// across threads (e.g. via `Arc<NTuples>`) and updated concurrently by all
/// of them with no locking, for lock-free parallel training.
pub struct NTuples {
    weights: Vec<Vec<Entry>>,
}

impl NTuples {
    /// Creates a new network with all weights initialized to zero.
    pub fn new() -> Self {
        NTuples {
            weights: TUPLE_DEFS
                .iter()
                .map(|def| (0..table_size(def)).map(|_| Entry::default()).collect())
                .collect(),
        }
    }

    /// Returns, for each tuple in [`TUPLE_DEFS`] (in order), the weight-table
    /// index `board` (after normalizing) activates. Used by
    /// [`NTuples::value`]/[`NTuples::update`], and by `train.rs`'s
    /// TD(lambda)/TC(lambda) learning, which needs to record a state's
    /// active entries now and re-apply updates to them again on later steps
    /// without re-normalizing the board each time.
    pub fn active_entries(board: Board) -> BoardEntries {
        let board = board.normalize();
        BoardEntries(std::array::from_fn(|tuple| tuple_index(board, TUPLE_DEFS[tuple])))
    }

    /// Returns the network's estimated value for `board`: the sum of each
    /// tuple's weight for its active entry on this board (see
    /// [`NTuples::active_entries`]).
    pub fn value(&self, board: Board) -> f32 {
        Self::active_entries(board)
            .iter()
            .enumerate()
            .map(|(tuple, &index)| self.weights[tuple][index].value.get())
            .sum()
    }

    /// Adds `delta` to each of `entries`' weight-table entries (`entries` as
    /// returned by [`NTuples::active_entries`] — `entries[tuple]` is the
    /// table index for tuple number `tuple`), using Temporal Coherence
    /// learning (Thill, Bagheri, Koch & Konen 2014) on each individually:
    /// every entry tracks the running sum of deltas ever applied to it
    /// (`e`) and the running sum of their absolute values (`a`), and the
    /// actual step applied is `delta` scaled by `coherence = |e| / a`.
    /// Updates that consistently push the same direction keep `coherence`
    /// near 1 (a full step, as in plain TD(0)); updates that keep flipping
    /// sign shrink `coherence` toward 0, damping the step. An entry's
    /// first-ever update always gets `coherence == 1` (`e == delta`, `a ==
    /// |delta|`), so this is a pure generalization of the plain fixed-rate
    /// update.
    ///
    /// The low-level primitive both [`NTuples::update`] and `train.rs`'s
    /// TD(lambda) trace replay build on — `update()` applies one evenly
    /// split delta across a single board's entries; the trace replay calls
    /// this once per recently-visited afterstate, each with a different,
    /// already lambda-weighted delta.
    ///
    /// Each entry's fields are read and written independently (see
    /// [`AtomicF32`]), so concurrent calls from multiple threads updating
    /// the same entry can interleave — e.g. compute `coherence` from a
    /// stale `e`/`a` pair, or have one thread's write overwrite another's.
    /// That's an accepted source of noise for lock-free parallel training,
    /// not a correctness bug to fix here.
    pub fn update_entries(&self, entries: &BoardEntries, delta: f32) {
        for (tuple, &index) in entries.iter().enumerate() {
            let entry = &self.weights[tuple][index];
            let e = entry.e.get() + delta;
            let a = entry.a.get() + delta.abs();
            let coherence = if a > 0.0 { (e / a).abs() } else { 1.0 };
            entry.value.set(entry.value.get() + coherence * delta);
            entry.e.set(e);
            entry.a.set(a);
        }
    }

    /// Adds `delta` to `board`'s active entries (see
    /// [`NTuples::active_entries`]), split evenly across all of them so the
    /// total movement of `value(board)` is `delta` (not `delta` times the
    /// tuple count) regardless of how many tuples the network has —
    /// Jaśkowski (2017)'s normalization for combining Temporal Coherence
    /// learning with multiple tuples (see [`NTuples::update_entries`]).
    pub fn update(&self, board: Board, delta: f32) {
        let entries = Self::active_entries(board);
        let per_tuple = delta / entries.len() as f32;
        self.update_entries(&entries, per_tuple);
    }

    /// Writes all weight values to `path` as raw little-endian `f32` bytes,
    /// in [`TUPLE_DEFS`] order. Temporal Coherence bookkeeping (`e`/`a`) is
    /// training-only state and is not persisted.
    ///
    /// Buffered (see [`BufWriter`]): with tables now in the tens of millions
    /// of entries (the hexomino tuples' `16^6` tables), writing one raw
    /// syscall per 4-byte value was the dominant cost.
    pub fn save(&self, path: &str) -> io::Result<()> {
        let mut f = BufWriter::new(File::create(path)?);
        for table in &self.weights {
            for entry in table {
                f.write_all(&entry.value.get().to_le_bytes())?;
            }
        }
        f.flush()
    }

    /// Loads weight values previously written by [`NTuples::save`] from
    /// `path`. Temporal Coherence bookkeeping starts fresh (as in
    /// [`NTuples::new`]), so the first update to each entry after loading
    /// again gets `coherence == 1`.
    ///
    /// Buffered (see [`BufReader`]), for the same reason as [`NTuples::save`].
    pub fn load(path: &str) -> io::Result<Self> {
        let mut f = BufReader::new(File::open(path)?);
        let mut buf = [0u8; 4];
        let mut weights = Vec::with_capacity(TUPLE_DEFS.len());
        for def in TUPLE_DEFS {
            let table: Vec<Entry> = (0..table_size(def)).map(|_| Entry::default()).collect();
            for entry in &table {
                f.read_exact(&mut buf)?;
                entry.value.set(f32::from_le_bytes(buf));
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
        let net = NTuples::new();
        let board = Board(0x1234_5678_9abc_def0);
        assert_eq!(net.value(board), 0.0);

        net.update(board, 1.5);
        assert_eq!(net.value(board), 1.5);

        // A different board with disjoint tuple values doesn't share weights.
        let other = Board(0);
        assert_eq!(net.value(other), 0.0);
    }

    /// Checks Temporal Coherence behavior: consistent (same-sign) updates
    /// keep `coherence` at 1, matching a plain sum of the deltas; an update
    /// that exactly cancels a previous one gets fully damped instead of
    /// moving the value back down.
    #[test]
    fn temporal_coherence() {
        let board = Board(0x1234_5678_9abc_def0);

        // Two same-sign updates: coherence stays 1 throughout, so the value
        // is just the sum of the deltas.
        let consistent = NTuples::new();
        consistent.update(board, 1.0);
        consistent.update(board, 1.0);
        assert_eq!(consistent.value(board), 2.0);

        // Two opposite-sign, equal-magnitude updates: the second update's
        // `e` exactly cancels to 0, so its coherence is 0 and it's fully
        // damped — the value stays at what the first update alone produced
        // (1.0 per tuple), not 0.0 as a plain (non-TC) update would give.
        let oscillating = NTuples::new();
        oscillating.update(board, 1.0);
        oscillating.update(board, -1.0);
        assert_eq!(oscillating.value(board), 1.0);
    }

    /// Checks that `save()` followed by `load()` reproduces the same values.
    #[test]
    fn save_and_load_roundtrip() {
        let dir = std::env::temp_dir();
        let path = dir.join("ntuple_test_weights.bin");
        let path = path.to_str().unwrap();

        let net = NTuples::new();
        net.update(Board(0x1234_5678_9abc_def0), 2.5);
        net.save(path).unwrap();

        let loaded = NTuples::load(path).unwrap();
        assert_eq!(
            net.value(Board(0x1234_5678_9abc_def0)),
            loaded.value(Board(0x1234_5678_9abc_def0))
        );

        std::fs::remove_file(path).unwrap();
    }
}

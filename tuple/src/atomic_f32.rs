//! An `f32` cell with relaxed atomic access, shared by [`crate::ntuple`] and
//! the `nneo` binary.

use std::sync::atomic::{AtomicU32, Ordering};

/// An `f32` stored atomically, with relaxed (unsynchronized) loads/stores.
///
/// `Relaxed` means each individual value is read and written without tearing,
/// and nothing more: no ordering is established relative to any other memory,
/// so concurrent writers can still race and lose or clobber each other's
/// changes. Callers that share one of these across threads have to be fine
/// with that (see [`crate::ntuple::NTuples::update`], which is).
///
/// Its two uses in this crate are quite different. `ntuple` shares weight
/// tables across training threads and really does write them concurrently.
/// `nneo` is single-threaded and only wants safe interior mutability for a
/// lookup table that lives in a `static` — it fills the table once at
/// startup, then only reads it.
#[derive(Default)]
pub struct AtomicF32(AtomicU32);

impl AtomicF32 {
    /// Creates a cell holding `value`. A `const fn` rather than just
    /// [`Default`] so that a `static` array of these can be initialized
    /// (`Default::default()` isn't const).
    pub const fn new(value: f32) -> Self {
        AtomicF32(AtomicU32::new(value.to_bits()))
    }

    /// Reads the current value.
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }

    /// Overwrites the current value.
    pub fn set(&self, value: f32) {
        self.0.store(value.to_bits(), Ordering::Relaxed);
    }
}

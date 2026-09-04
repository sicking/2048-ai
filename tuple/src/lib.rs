//! Board mechanics and n-tuple network AI for 2048.

/// An `f32` cell with relaxed atomic access, shared by `ntuple` and `nneo`.
pub mod atomic_f32;
/// Board representation and game mechanics (sliding, scoring, symmetries).
pub mod board;
/// N-tuple network value function used by the TD(0) trainer.
pub mod ntuple;

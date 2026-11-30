//! The `Instant` type for times that pass between the UI, the player and the tracker.
//!
//! Under `cfg(test)` it is `mock_instant`'s thread-local `Instant`, so a unit
//! test controls `Instant::now()` with `MockClock::set_time` and
//! `MockClock::advance`; otherwise it is `std::time::Instant`. Mock time is
//! per thread and starts at zero, so a test that subtracts a duration from
//! `Instant::now()` sets the clock first.

#[cfg(test)]
pub use mock_instant::thread_local::Instant;
#[cfg(not(test))]
pub use std::time::Instant;

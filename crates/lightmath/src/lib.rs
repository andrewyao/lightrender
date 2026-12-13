//! lightmath: the plane geometry and seeded randomness the three games'
//! deterministic cores share. No I/O, no clock, no OS randomness, and the
//! same result from the same seed and inputs on every platform.

pub mod geom;
pub mod rng;

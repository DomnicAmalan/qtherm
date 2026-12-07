//! # qtherm
//!
//! Physics-first **Quantum & Thermal** algorithms, **Quantum/Thermal Compiler IR**,
//! **Crypto primitives**, and **`cargo test` verification diagnostics** — with zero external dependencies.
//!
//! ## Flag-Driven Execution
//! Toggle physical backends without rewriting your problem or tests:
//! - Cargo features: `--no-default-features --features classical|thermal|quantum`
//! - Runtime env var: `QTHERM_MODE=classical|thermal|quantum`

pub mod asserts;
pub mod compiler;
pub mod crypto;
pub mod error;
pub mod hamiltonian;
pub mod math;
pub mod qec;
pub mod qstore;
pub mod solver;
pub mod verify;

#[cfg(feature = "quantum")]
pub mod chip;
#[cfg(feature = "quantum")]
pub mod quantum;

#[cfg(feature = "thermal")]
pub mod thermal;

pub use error::PhysicsError;
pub use hamiltonian::{IsingHamiltonian, ThermalObservables};
pub use math::Complex64;
pub use solver::{ExecutionMode, SolveReport, Solver};

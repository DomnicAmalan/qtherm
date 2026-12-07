//! Flag-driven unified execution engine (`Classical` | `Thermal` | `Quantum`).
//!
//! Switch execution seamlessly via:
//! - Cargo feature flags (`--no-default-features --features quantum|thermal|classical`)
//! - Runtime environment variable `QTHERM_MODE=classical|thermal|quantum`
//! - Explicit `ExecutionMode` selection in Rust code or CLI `--mode` flag.

use std::fmt;

use crate::error::PhysicsError;
use crate::hamiltonian::IsingHamiltonian;

#[cfg(feature = "quantum")]
use crate::quantum::{QaoaConfig, solve_qaoa};
#[cfg(feature = "thermal")]
use crate::thermal::{ParallelTemperingConfig, parallel_tempering};

/// Selects which physical execution backend solves a problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Classical,
    Thermal,
    Quantum,
}

impl ExecutionMode {
    pub fn parse(s: &str) -> Result<Self, PhysicsError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "classical" | "exact" => Ok(Self::Classical),
            "thermal" | "anneal" | "pt" => Ok(Self::Thermal),
            "quantum" | "qaoa" => Ok(Self::Quantum),
            other => Err(PhysicsError::InvalidInput(format!(
                "Unknown execution mode '{other}' (expected: classical | thermal | quantum)"
            ))),
        }
    }

    /// Resolves execution mode from `QTHERM_MODE` env var, or picks the highest enabled Cargo feature
    /// (`quantum` -> `thermal` -> `classical`).
    pub fn from_env() -> Result<Self, PhysicsError> {
        if let Ok(val) = std::env::var("QTHERM_MODE") {
            return Self::parse(&val);
        }
        #[cfg(feature = "quantum")]
        {
            return Ok(Self::Quantum);
        }
        #[cfg(all(not(feature = "quantum"), feature = "thermal"))]
        {
            return Ok(Self::Thermal);
        }
        #[cfg(all(not(feature = "quantum"), not(feature = "thermal")))]
        {
            Ok(Self::Classical)
        }
    }
}

impl fmt::Display for ExecutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Classical => write!(f, "classical"),
            Self::Thermal => write!(f, "thermal"),
            Self::Quantum => write!(f, "quantum"),
        }
    }
}

/// Unified result returned identically across Classical, Thermal, and Quantum backends.
#[derive(Debug, Clone)]
pub struct SolveReport {
    pub mode: ExecutionMode,
    pub best_state: usize,
    pub best_energy: f64,
    pub summary: String,
}

impl SolveReport {
    /// Verifies that the solver reached the exact ground-state energy within `tol`.
    pub fn verify_ground_state(
        &self,
        h: &IsingHamiltonian,
        tol: f64,
    ) -> Result<(), PhysicsError> {
        let (exact_e, _) = h.exact_ground_state()?;
        let gap = (self.best_energy - exact_e).abs();
        if gap > tol {
            return Err(PhysicsError::GroundStateNotReached {
                mode: self.mode.to_string(),
                best_energy: self.best_energy,
                exact_ground_energy: exact_e,
                gap,
                tol,
            });
        }
        Ok(())
    }
}

/// Flag-driven unified solver over a shared `IsingHamiltonian`.
#[derive(Debug, Clone)]
pub struct Solver {
    pub mode: ExecutionMode,
    pub seed: u64,
}

impl Solver {
    pub fn new(mode: ExecutionMode) -> Self {
        Self { mode, seed: 42 }
    }

    pub fn from_env() -> Result<Self, PhysicsError> {
        Ok(Self::new(ExecutionMode::from_env()?))
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn solve(&self, h: &IsingHamiltonian) -> Result<SolveReport, PhysicsError> {
        match self.mode {
            ExecutionMode::Classical => {
                #[cfg(feature = "classical")]
                {
                    let (best_energy, ground_states) = h.exact_ground_state()?;
                    let best_state = ground_states[0];
                    Ok(SolveReport {
                        mode: ExecutionMode::Classical,
                        best_state,
                        best_energy,
                        summary: format!(
                            "exact enumeration over {} states ({} degenerate ground states)",
                            1usize << h.num_spins(),
                            ground_states.len()
                        ),
                    })
                }
                #[cfg(not(feature = "classical"))]
                {
                    Err(PhysicsError::FeatureDisabled {
                        mode: "classical".into(),
                        feature: "classical".into(),
                    })
                }
            }
            ExecutionMode::Thermal => {
                #[cfg(feature = "thermal")]
                {
                    let cfg = ParallelTemperingConfig {
                        seed: self.seed,
                        ..ParallelTemperingConfig::default()
                    };
                    let res = parallel_tempering(h, &cfg)?;
                    let avg_swap = if res.swap_acceptance_rates.is_empty() {
                        0.0
                    } else {
                        res.swap_acceptance_rates.iter().sum::<f64>()
                            / res.swap_acceptance_rates.len() as f64
                    };
                    Ok(SolveReport {
                        mode: ExecutionMode::Thermal,
                        best_state: res.best_state,
                        best_energy: res.best_energy,
                        summary: format!(
                            "parallel tempering ({} replicas, avg replica swap = {:.1}%)",
                            res.temperatures.len(),
                            avg_swap * 100.0
                        ),
                    })
                }
                #[cfg(not(feature = "thermal"))]
                {
                    Err(PhysicsError::FeatureDisabled {
                        mode: "thermal".into(),
                        feature: "thermal".into(),
                    })
                }
            }
            ExecutionMode::Quantum => {
                #[cfg(feature = "quantum")]
                {
                    let cfg = QaoaConfig {
                        depth_p: 2,
                        shots: 2048,
                        seed: self.seed,
                        ..QaoaConfig::default()
                    };
                    let res = solve_qaoa(h, &cfg)?;
                    Ok(SolveReport {
                        mode: ExecutionMode::Quantum,
                        best_state: res.best_state,
                        best_energy: res.best_energy,
                        summary: format!(
                            "QAOA (p={}, <H>={:.4}, {} shots)",
                            cfg.depth_p, res.expected_energy, cfg.shots
                        ),
                    })
                }
                #[cfg(not(feature = "quantum"))]
                {
                    Err(PhysicsError::FeatureDisabled {
                        mode: "quantum".into(),
                        feature: "quantum".into(),
                    })
                }
            }
        }
    }
}

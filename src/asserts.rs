//! Modern `cargo test` verification functions & assertion macros with readable ASCII failure diffs.
//!
//! Designed so quantum and thermal tests fail with exact physics diagnostics instead of raw float dumps.

use std::collections::BTreeMap;

use crate::error::PhysicsError;
use crate::math::{chi_squared_p_value, total_variation_distance};

#[cfg(feature = "quantum")]
use crate::quantum::{Gate1, ShotCounts, Statevector};

#[cfg(feature = "thermal")]
use crate::hamiltonian::IsingHamiltonian;
#[cfg(feature = "thermal")]
use crate::thermal::{ThermalSampleResult, verify_detailed_balance};

/// Formats an ASCII bar-chart diff table comparing expected vs observed probabilities.
pub fn format_distribution_diff(
    num_bits: usize,
    expected: &[f64],
    observed_counts: &BTreeMap<usize, usize>,
    total_samples: usize,
) -> String {
    let mut rows: Vec<(usize, f64, f64)> = expected
        .iter()
        .enumerate()
        .map(|(state, &exp_p)| {
            let obs_c = *observed_counts.get(&state).unwrap_or(&0);
            let obs_p = if total_samples > 0 {
                obs_c as f64 / total_samples as f64
            } else {
                0.0
            };
            (state, exp_p, obs_p)
        })
        .filter(|&(_, exp_p, obs_p)| exp_p > 1e-4 || obs_p > 1e-4)
        .collect();

    // Sort by largest discrepancy first so the worst bug is immediately visible
    rows.sort_by(|a, b| {
        let da = (a.1 - a.2).abs();
        let db = (b.1 - b.2).abs();
        db.partial_cmp(&da).unwrap()
    });
    rows.truncate(12);

    let mut out = String::from("  State       | Expected | Observed |   Diff   | Visual\n");
    out.push_str("  ------------+----------+----------+----------+--------------------\n");
    for (state, exp_p, obs_p) in rows {
        let label = format!("|{:0width$b}>", state, width = num_bits.max(1));
        let diff = (obs_p - exp_p) * 100.0;
        let bar_len = ((obs_p * 20.0).round() as usize).min(20);
        let bar = "#".repeat(bar_len);
        let flag = if exp_p < 1e-6 && obs_p > 0.01 {
            " <-- unexpected mass!"
        } else if obs_p < 1e-6 && exp_p > 0.05 {
            " <-- missing expected state!"
        } else {
            ""
        };
        out.push_str(&format!(
            "  {:<11} |  {:5.1}%  |  {:5.1}%  | {:+6.1}%  | {:<20}{}\n",
            label,
            exp_p * 100.0,
            obs_p * 100.0,
            diff,
            bar,
            flag
        ));
    }
    out
}

/// Performs a CI-safe Pearson chi-squared goodness-of-fit test on discrete counts vs expected probabilities.
///
/// Automatically detects zero-probability support violations and pools tiny tail bins (`expected < 5`)
/// so the chi-squared asymptotic p-value remains statistically valid.
pub fn check_distribution(
    num_bits: usize,
    counts: &BTreeMap<usize, usize>,
    total_samples: usize,
    expected_probs: &[f64],
    alpha: f64,
) -> Result<f64, PhysicsError> {
    if total_samples == 0 {
        return Err(PhysicsError::InvalidInput(
            "Cannot test statistical distribution with 0 samples".into(),
        ));
    }
    let n = total_samples as f64;
    let dim = expected_probs.len();
    let mut emp = vec![0.0; dim];
    for (&s, &c) in counts {
        if s < dim {
            emp[s] = c as f64 / n;
        }
    }
    let tvd = total_variation_distance(&emp, expected_probs);

    // Check for impossible outcomes (observed count where expected probability == 0)
    let mut impossible_mass = 0usize;
    for (&s, &c) in counts {
        let ep = expected_probs.get(s).copied().unwrap_or(0.0);
        if ep <= 1e-12 && c > 0 {
            impossible_mass += c;
        }
    }
    if impossible_mass > 0 {
        let report = format_distribution_diff(num_bits, expected_probs, counts, total_samples);
        return Err(PhysicsError::DistributionMismatch {
            chi2: f64::INFINITY,
            df: dim.saturating_sub(1),
            p_value: 0.0,
            alpha,
            tvd,
            report,
        });
    }

    // Pool low-expectation tail bins (< 5 expected counts) to keep Pearson chi2 well-calibrated
    let mut chi2 = 0.0;
    let mut active_bins = 0usize;
    let mut tail_exp = 0.0;
    let mut tail_obs = 0.0;

    for (state, &ep) in expected_probs.iter().enumerate() {
        let e = ep * n;
        let o = *counts.get(&state).unwrap_or(&0) as f64;
        if e >= 5.0 {
            chi2 += (o - e).powi(2) / e;
            active_bins += 1;
        } else if e > 0.0 {
            tail_exp += e;
            tail_obs += o;
        }
    }
    if tail_exp > 0.0 {
        chi2 += (tail_obs - tail_exp).powi(2) / tail_exp;
        active_bins += 1;
    }

    let df = active_bins.saturating_sub(1);
    let p_value = chi_squared_p_value(chi2, df);
    if p_value < alpha {
        let report = format_distribution_diff(num_bits, expected_probs, counts, total_samples);
        return Err(PhysicsError::DistributionMismatch {
            chi2,
            df,
            p_value,
            alpha,
            tvd,
            report,
        });
    }
    Ok(p_value)
}

/// Checks global-phase-invariant quantum state equivalence (`fidelity >= 1 - tol`).
#[cfg(feature = "quantum")]
pub fn check_state_equiv(
    actual: &Statevector,
    expected: &Statevector,
    tol: f64,
) -> Result<f64, PhysicsError> {
    let f = actual.fidelity(expected)?;
    if f < 1.0 - tol {
        let mut report = String::from("  Top amplitude comparison:\n");
        let n = actual.num_qubits();
        for (i, (a, e)) in actual
            .amplitudes()
            .iter()
            .zip(expected.amplitudes())
            .enumerate()
        {
            if a.norm_sq() > 1e-4 || e.norm_sq() > 1e-4 {
                report.push_str(&format!(
                    "    |{:0width$b}>  expected: {}  actual: {}\n",
                    i,
                    e,
                    a,
                    width = n
                ));
            }
        }
        return Err(PhysicsError::StateMismatch {
            fidelity: f,
            tol,
            report,
        });
    }
    Ok(f)
}

/// Checks that `subsystem_qubits` are completely unentangled (separable) from the rest (`Tr(rho_A^2) ≈ 1`).
#[cfg(feature = "quantum")]
pub fn check_separable(
    state: &Statevector,
    subsystem_qubits: &[usize],
    tol: f64,
) -> Result<f64, PhysicsError> {
    let purity = state.reduced_purity(subsystem_qubits)?;
    if (1.0 - purity).abs() > tol {
        return Err(PhysicsError::NotSeparable {
            qubits: subsystem_qubits.to_vec(),
            purity,
            tol,
        });
    }
    Ok(purity)
}

/// Checks quantum shot histogram against expected probabilities.
#[cfg(feature = "quantum")]
pub fn check_quantum_shots(
    shots: &ShotCounts,
    expected_probs: &[f64],
    alpha: f64,
) -> Result<f64, PhysicsError> {
    check_distribution(
        shots.num_qubits,
        &shots.counts,
        shots.total_shots,
        expected_probs,
        alpha,
    )
}

/// Checks that a single-qubit gate is strictly unitary (`U†U = I`).
#[cfg(feature = "quantum")]
pub fn check_unitary(gate: &Gate1, tol: f64) -> Result<(), PhysicsError> {
    gate.verify_unitary(tol)
}

/// Checks that thermal samples match the exact Boltzmann distribution `exp(-E/T)/Z` at significance `alpha`.
#[cfg(feature = "thermal")]
pub fn check_boltzmann(
    result: &ThermalSampleResult,
    h: &IsingHamiltonian,
    alpha: f64,
) -> Result<f64, PhysicsError> {
    let expected = h.exact_boltzmann_distribution(result.temperature)?;
    check_distribution(
        result.num_spins,
        &result.counts,
        result.total_samples,
        &expected,
        alpha,
    )
}

/// Checks MCMC thermalization health: Split-Rhat, Effective Sample Size (ESS), and acceptance window.
#[cfg(feature = "thermal")]
pub fn check_thermalized(
    result: &ThermalSampleResult,
    max_rhat: f64,
    min_ess: f64,
    accept_min: f64,
    accept_max: f64,
) -> Result<(), PhysicsError> {
    let mut reasons = Vec::new();
    if let Some(rhat) = result.split_rhat {
        if !rhat.is_finite() || rhat > max_rhat {
            reasons.push(format!(
                "Split-Rhat = {rhat:.4} > max_rhat {max_rhat:.4} (chains have not mixed to the same equilibrium)"
            ));
        }
    }
    if result.min_ess < min_ess {
        reasons.push(format!(
            "Minimum chain ESS = {:.1} < min_ess {:.1} (high autocorrelation; increase thinning or sweeps)",
            result.min_ess, min_ess
        ));
    }
    if result.acceptance_rate < accept_min || result.acceptance_rate > accept_max {
        reasons.push(format!(
            "Acceptance rate = {:.1}% outside healthy window [{:.1}%, {:.1}%]",
            result.acceptance_rate * 100.0,
            accept_min * 100.0,
            accept_max * 100.0
        ));
    }
    if !reasons.is_empty() {
        return Err(PhysicsError::NotThermalized {
            reasons,
            rhat: result.split_rhat,
            ess: result.min_ess,
            accept_rate: result.acceptance_rate,
        });
    }
    Ok(())
}

/// Checks exact detailed balance for the Metropolis kernel on `h` at temperature `temp`.
#[cfg(feature = "thermal")]
pub fn check_detailed_balance(
    h: &IsingHamiltonian,
    temp: f64,
    tol: f64,
) -> Result<(), PhysicsError> {
    verify_detailed_balance(h, temp, tol)
}

/// Asserts a single-qubit gate is strictly unitary (`U†U == I`).
#[macro_export]
macro_rules! assert_unitary {
    ($gate:expr, tol = $tol:expr) => {
        if let Err(e) = $crate::asserts::check_unitary(&$gate, $tol) {
            panic!("{e}");
        }
    };
    ($gate:expr) => {
        $crate::assert_unitary!($gate, tol = 1e-9);
    };
}

/// Asserts a quantum statevector is normalized (`sum |alpha_i|^2 == 1`).
#[macro_export]
macro_rules! assert_normalized {
    ($state:expr, tol = $tol:expr) => {
        if let Err(e) = $state.verify_normalized($tol) {
            panic!("{e}");
        }
    };
    ($state:expr) => {
        $crate::assert_normalized!($state, tol = 1e-9);
    };
}

/// Asserts two quantum states are physically equivalent up to global phase (`|<psi|phi>|^2 >= 1 - tol`).
#[macro_export]
macro_rules! assert_state_equiv {
    ($actual:expr, $expected:expr, tol = $tol:expr) => {
        if let Err(e) = $crate::asserts::check_state_equiv(&$actual, &$expected, $tol) {
            panic!("{e}");
        }
    };
    ($actual:expr, $expected:expr) => {
        $crate::assert_state_equiv!($actual, $expected, tol = 1e-6);
    };
}

/// Asserts a subset of qubits is unentangled (separable) from the rest (`Tr(rho_A^2) ≈ 1`).
#[macro_export]
macro_rules! assert_separable {
    ($state:expr, qubits = $qubits:expr, tol = $tol:expr) => {
        if let Err(e) = $crate::asserts::check_separable(&$state, &$qubits, $tol) {
            panic!("{e}");
        }
    };
    ($state:expr, qubits = $qubits:expr) => {
        $crate::assert_separable!($state, qubits = $qubits, tol = 1e-6);
    };
}

/// Asserts quantum shot counts statistically match `expected_probs` at significance `alpha`.
#[macro_export]
macro_rules! assert_distribution {
    ($shots:expr, $expected:expr, alpha = $alpha:expr) => {
        if let Err(e) = $crate::asserts::check_quantum_shots(&$shots, $expected.as_ref(), $alpha) {
            panic!("{e}");
        }
    };
    ($shots:expr, $expected:expr) => {
        $crate::assert_distribution!($shots, $expected, alpha = 0.005);
    };
}

/// Asserts exact detailed balance for an Ising Hamiltonian at temperature `temp`.
#[macro_export]
macro_rules! assert_detailed_balance {
    ($h:expr, temp = $temp:expr, tol = $tol:expr) => {
        if let Err(e) = $crate::asserts::check_detailed_balance(&$h, $temp, $tol) {
            panic!("{e}");
        }
    };
    ($h:expr, temp = $temp:expr) => {
        $crate::assert_detailed_balance!($h, temp = $temp, tol = 1e-12);
    };
}

/// Asserts thermal sampler output statistically matches the exact Boltzmann distribution `exp(-E/T)/Z`.
#[macro_export]
macro_rules! assert_boltzmann {
    ($samples:expr, $h:expr, alpha = $alpha:expr) => {
        if let Err(e) = $crate::asserts::check_boltzmann(&$samples, &$h, $alpha) {
            panic!("{e}");
        }
    };
    ($samples:expr, $h:expr) => {
        $crate::assert_boltzmann!($samples, $h, alpha = 0.005);
    };
}

/// Asserts MCMC chains passed Split-Rhat, ESS, and acceptance-rate thermalization checks.
#[macro_export]
macro_rules! assert_thermalized {
    ($samples:expr, max_rhat = $rhat:expr, min_ess = $ess:expr, accept = $range:expr) => {{
        let range = $range;
        if let Err(e) = $crate::asserts::check_thermalized(
            &$samples,
            $rhat,
            $ess,
            *range.start(),
            *range.end(),
        ) {
            panic!("{e}");
        }
    }};
}

//! Structured physics and verification errors with actionable diagnostics.

use std::fmt;

/// Typed error enum covering physical invariant violations, invalid inputs,
/// and statistical test failures across Quantum and Thermal modes.
#[derive(Debug, Clone)]
pub enum PhysicsError {
    InvalidInput(String),
    QubitOutOfRange {
        qubit: usize,
        num_qubits: usize,
    },
    DuplicateQubit {
        qubit: usize,
    },
    InvalidTemperature {
        temp: f64,
    },
    NotNormalized {
        norm_sq: f64,
        tol: f64,
    },
    NotUnitary {
        max_err: f64,
        row: usize,
        col: usize,
        tol: f64,
    },
    NotHermitian {
        max_err: f64,
        row: usize,
        col: usize,
        tol: f64,
    },
    StateMismatch {
        fidelity: f64,
        tol: f64,
        report: String,
    },
    NotSeparable {
        qubits: Vec<usize>,
        purity: f64,
        tol: f64,
    },
    DistributionMismatch {
        chi2: f64,
        df: usize,
        p_value: f64,
        alpha: f64,
        tvd: f64,
        report: String,
    },
    DetailedBalanceViolation {
        max_err: f64,
        state_a: usize,
        state_b: usize,
        lhs: f64,
        rhs: f64,
        tol: f64,
    },
    NotThermalized {
        reasons: Vec<String>,
        rhat: Option<f64>,
        ess: f64,
        accept_rate: f64,
    },
    GroundStateNotReached {
        mode: String,
        best_energy: f64,
        exact_ground_energy: f64,
        gap: f64,
        tol: f64,
    },
    FeatureDisabled {
        mode: String,
        feature: String,
    },
}

impl fmt::Display for PhysicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "Invalid physics input: {msg}"),
            Self::QubitOutOfRange { qubit, num_qubits } => write!(
                f,
                "Qubit/spin index {qubit} out of range for system of size {num_qubits} (valid: 0..{num_qubits})"
            ),
            Self::DuplicateQubit { qubit } => write!(
                f,
                "Multi-qubit gate received duplicate qubit index {qubit}; control and target must be distinct"
            ),
            Self::InvalidTemperature { temp } => write!(
                f,
                "Invalid temperature T = {temp}; physical temperature must be finite and strictly positive (T > 0)"
            ),
            Self::NotNormalized { norm_sq, tol } => write!(
                f,
                "Quantum state is not normalized: sum |alpha_i|^2 = {norm_sq:.12} (expected 1.0 ± {tol:.1e}).\n\
                 Hint: Every valid quantum state must conserve total Born probability = 1."
            ),
            Self::NotUnitary {
                max_err,
                row,
                col,
                tol,
            } => write!(
                f,
                "Gate matrix violates unitarity (U†U != I): max error {max_err:.3e} at ({row}, {col}) > tol {tol:.1e}.\n\
                 Hint: Quantum gates must be unitary (reversible & probability-preserving)."
            ),
            Self::NotHermitian {
                max_err,
                row,
                col,
                tol,
            } => write!(
                f,
                "Operator violates Hermiticity (H† != H): max error {max_err:.3e} at ({row}, {col}) > tol {tol:.1e}.\n\
                 Hint: Physical observables and Hamiltonians must have real eigenvalues (H = H†)."
            ),
            Self::StateMismatch {
                fidelity,
                tol,
                report,
            } => write!(
                f,
                "Quantum state mismatch (global-phase invariant): fidelity |<psi|phi>|^2 = {fidelity:.8} (required >= {:.8}).\n{report}",
                1.0 - tol
            ),
            Self::NotSeparable {
                qubits,
                purity,
                tol,
            } => write!(
                f,
                "Subsystem qubits {qubits:?} are ENTANGLED with the rest of the register: reduced purity Tr(rho_A^2) = {purity:.6} (expected 1.0 ± {tol:.1e}).\n\
                 Hint: If these are ancilla/helper qubits, you likely forgot to uncompute them before measurement."
            ),
            Self::DistributionMismatch {
                chi2,
                df,
                p_value,
                alpha,
                tvd,
                report,
            } => write!(
                f,
                "Statistical distribution mismatch: chi2 = {chi2:.2} (df = {df}), p-value = {p_value:.4e} < alpha = {alpha:.4}, TVD = {tvd:.4}\n{report}"
            ),
            Self::DetailedBalanceViolation {
                max_err,
                state_a,
                state_b,
                lhs,
                rhs,
                tol,
            } => write!(
                f,
                "Thermal kernel violates detailed balance between states {state_a} and {state_b}: \
                 pi(a)*T(a->b) = {lhs:.6e} vs pi(b)*T(b->a) = {rhs:.6e} (error {max_err:.3e} > tol {tol:.1e}).\n\
                 Hint: Check proposal symmetry or Metropolis acceptance min(1, exp(-dE / T))."
            ),
            Self::NotThermalized {
                reasons,
                rhat,
                ess,
                accept_rate,
            } => write!(
                f,
                "Thermal sampler failed convergence/health diagnostics:\n  - {}\n  \
                 Metrics: Split-Rhat = {:?}, ESS = {:.1}, acceptance_rate = {:.1}%",
                reasons.join("\n  - "),
                rhat,
                ess,
                accept_rate * 100.0
            ),
            Self::GroundStateNotReached {
                mode,
                best_energy,
                exact_ground_energy,
                gap,
                tol,
            } => write!(
                f,
                "[{mode}] Failed to reach ground state: best E = {best_energy:.6}, exact ground E = {exact_ground_energy:.6} (gap = {gap:.6} > tol = {tol:.1e})"
            ),
            Self::FeatureDisabled { mode, feature } => write!(
                f,
                "Execution mode '{mode}' requested, but Cargo feature '{feature}' is disabled.\n\
                 Hint: Re-run with `cargo test --features {feature}` (or default features)."
            ),
        }
    }
}

impl std::error::Error for PhysicsError {}

//! Physics-accurate statevector quantum mechanics, unitary gate verification,
//! QFT, Grover amplitude amplification, CHSH Bell/contextuality test, and QAOA.

use std::collections::BTreeMap;

use crate::error::PhysicsError;
use crate::hamiltonian::IsingHamiltonian;
use crate::math::{Complex64, Rng};

/// Single-qubit 2x2 operator matrix in computational basis `{|0>, |1>}`.
#[derive(Debug, Clone, Copy)]
pub struct Gate1 {
    pub name: &'static str,
    pub m: [[Complex64; 2]; 2],
}

impl Gate1 {
    pub const fn new(name: &'static str, m: [[Complex64; 2]; 2]) -> Self {
        Self { name, m }
    }

    pub fn x() -> Self {
        Self::new(
            "X",
            [
                [Complex64::ZERO, Complex64::ONE],
                [Complex64::ONE, Complex64::ZERO],
            ],
        )
    }

    pub fn y() -> Self {
        Self::new(
            "Y",
            [
                [Complex64::ZERO, -Complex64::I],
                [Complex64::I, Complex64::ZERO],
            ],
        )
    }

    pub fn z() -> Self {
        Self::new(
            "Z",
            [
                [Complex64::ONE, Complex64::ZERO],
                [Complex64::ZERO, -Complex64::ONE],
            ],
        )
    }

    pub fn h() -> Self {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        Self::new(
            "H",
            [
                [Complex64::new(s, 0.0), Complex64::new(s, 0.0)],
                [Complex64::new(s, 0.0), Complex64::new(-s, 0.0)],
            ],
        )
    }

    pub fn s() -> Self {
        Self::new(
            "S",
            [
                [Complex64::ONE, Complex64::ZERO],
                [Complex64::ZERO, Complex64::I],
            ],
        )
    }

    pub fn t() -> Self {
        Self::new(
            "T",
            [
                [Complex64::ONE, Complex64::ZERO],
                [
                    Complex64::ZERO,
                    Complex64::exp_i(std::f64::consts::FRAC_PI_4),
                ],
            ],
        )
    }

    /// Rotation around X axis: `RX(theta) = exp(-i * theta/2 * X)`.
    pub fn rx(theta: f64) -> Self {
        let c = (theta / 2.0).cos();
        let s = (theta / 2.0).sin();
        Self::new(
            "RX",
            [
                [Complex64::new(c, 0.0), Complex64::new(0.0, -s)],
                [Complex64::new(0.0, -s), Complex64::new(c, 0.0)],
            ],
        )
    }

    /// Rotation around Y axis: `RY(theta) = exp(-i * theta/2 * Y)`.
    pub fn ry(theta: f64) -> Self {
        let c = (theta / 2.0).cos();
        let s = (theta / 2.0).sin();
        Self::new(
            "RY",
            [
                [Complex64::new(c, 0.0), Complex64::new(-s, 0.0)],
                [Complex64::new(s, 0.0), Complex64::new(c, 0.0)],
            ],
        )
    }

    /// Rotation around Z axis: `RZ(theta) = exp(-i * theta/2 * Z)`.
    pub fn rz(theta: f64) -> Self {
        Self::new(
            "RZ",
            [
                [Complex64::exp_i(-theta / 2.0), Complex64::ZERO],
                [Complex64::ZERO, Complex64::exp_i(theta / 2.0)],
            ],
        )
    }

    /// Verifies exact unitarity `U† U = I` within `tol`.
    pub fn verify_unitary(&self, tol: f64) -> Result<(), PhysicsError> {
        let mut max_err = 0.0;
        let mut worst = (0, 0);
        for i in 0..2 {
            for j in 0..2 {
                let mut entry = Complex64::ZERO;
                for k in 0..2 {
                    entry += self.m[k][i].conj() * self.m[k][j];
                }
                let expected = if i == j { Complex64::ONE } else { Complex64::ZERO };
                let err = (entry - expected).norm();
                if err > max_err {
                    max_err = err;
                    worst = (i, j);
                }
            }
        }
        if max_err > tol || !max_err.is_finite() {
            return Err(PhysicsError::NotUnitary {
                max_err,
                row: worst.0,
                col: worst.1,
                tol,
            });
        }
        Ok(())
    }

    /// Verifies Hermiticity `H† = H` within `tol` (e.g. Pauli observables).
    pub fn verify_hermitian(&self, tol: f64) -> Result<(), PhysicsError> {
        let mut max_err = 0.0;
        let mut worst = (0, 0);
        for i in 0..2 {
            for j in 0..2 {
                let err = (self.m[i][j] - self.m[j][i].conj()).norm();
                if err > max_err {
                    max_err = err;
                    worst = (i, j);
                }
            }
        }
        if max_err > tol || !max_err.is_finite() {
            return Err(PhysicsError::NotHermitian {
                max_err,
                row: worst.0,
                col: worst.1,
                tol,
            });
        }
        Ok(())
    }
}

/// Measurement outcome histogram from Born-rule sampling.
#[derive(Debug, Clone)]
pub struct ShotCounts {
    pub num_qubits: usize,
    pub total_shots: usize,
    pub counts: BTreeMap<usize, usize>,
}

impl ShotCounts {
    pub fn probability(&self, state: usize) -> f64 {
        if self.total_shots == 0 {
            return 0.0;
        }
        *self.counts.get(&state).unwrap_or(&0) as f64 / self.total_shots as f64
    }

    /// Returns the most frequently observed basis bitstring and its count.
    pub fn most_frequent(&self) -> Option<(usize, usize)> {
        self.counts
            .iter()
            .max_by_key(|(_, c)| **c)
            .map(|(&s, &c)| (s, c))
    }

    /// Dense empirical probability vector of length `2^num_qubits`.
    pub fn empirical_distribution(&self) -> Vec<f64> {
        let dim = 1usize << self.num_qubits;
        let mut dist = vec![0.0; dim];
        if self.total_shots > 0 {
            for (&s, &c) in &self.counts {
                if s < dim {
                    dist[s] = c as f64 / self.total_shots as f64;
                }
            }
        }
        dist
    }
}

/// Pure quantum statevector `|psi> = sum_{x=0}^{2^n - 1} alpha_x |x>`.
#[derive(Debug, Clone)]
pub struct Statevector {
    num_qubits: usize,
    amps: Vec<Complex64>,
}

impl Statevector {
    /// Initializes `|0...0>` on `num_qubits` qubits (`1..=22`).
    pub fn zero(num_qubits: usize) -> Result<Self, PhysicsError> {
        if num_qubits == 0 || num_qubits > 22 {
            return Err(PhysicsError::InvalidInput(format!(
                "Statevector supports 1..=22 qubits, got {num_qubits}"
            )));
        }
        let mut amps = vec![Complex64::ZERO; 1usize << num_qubits];
        amps[0] = Complex64::ONE;
        Ok(Self { num_qubits, amps })
    }

    /// Initializes the uniform superposition `|+>^{\otimes n} = H^{\otimes n} |0...0>`.
    pub fn uniform(num_qubits: usize) -> Result<Self, PhysicsError> {
        let mut sv = Self::zero(num_qubits)?;
        let amp = Complex64::new(1.0 / ((1usize << num_qubits) as f64).sqrt(), 0.0);
        for a in &mut sv.amps {
            *a = amp;
        }
        Ok(sv)
    }

    /// Constructs a statevector from raw amplitudes (validates power-of-2 length and normalization).
    pub fn from_amplitudes(amps: Vec<Complex64>, tol: f64) -> Result<Self, PhysicsError> {
        let len = amps.len();
        if len < 2 || !len.is_power_of_two() {
            return Err(PhysicsError::InvalidInput(format!(
                "Amplitude vector length must be a power of 2 >= 2, got {len}"
            )));
        }
        let num_qubits = len.trailing_zeros() as usize;
        let sv = Self { num_qubits, amps };
        sv.verify_normalized(tol)?;
        Ok(sv)
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn amplitudes(&self) -> &[Complex64] {
        &self.amps
    }

    /// Total Born probability `sum_x |alpha_x|^2`.
    pub fn norm_sq(&self) -> f64 {
        self.amps.iter().map(|a| a.norm_sq()).sum()
    }

    pub fn verify_normalized(&self, tol: f64) -> Result<(), PhysicsError> {
        let n2 = self.norm_sq();
        if !n2.is_finite() || (n2 - 1.0).abs() > tol {
            return Err(PhysicsError::NotNormalized { norm_sq: n2, tol });
        }
        Ok(())
    }

    /// Exact Born probabilities `P(x) = |alpha_x|^2`.
    pub fn probabilities(&self) -> Vec<f64> {
        self.amps.iter().map(|a| a.norm_sq()).collect()
    }

    fn check_qubit(&self, q: usize) -> Result<(), PhysicsError> {
        if q >= self.num_qubits {
            return Err(PhysicsError::QubitOutOfRange {
                qubit: q,
                num_qubits: self.num_qubits,
            });
        }
        Ok(())
    }

    /// Applies a validated single-qubit unitary gate `U` to `qubit` in `O(2^n)`.
    pub fn apply_gate1(&mut self, qubit: usize, gate: &Gate1) -> Result<&mut Self, PhysicsError> {
        self.check_qubit(qubit)?;
        gate.verify_unitary(1e-9)?;
        let bit = 1usize << qubit;
        let dim = self.amps.len();
        let [[u00, u01], [u10, u11]] = gate.m;

        for base in (0..dim).step_by(bit << 1) {
            for offset in 0..bit {
                let i0 = base + offset;
                let i1 = i0 + bit;
                let a0 = self.amps[i0];
                let a1 = self.amps[i1];
                self.amps[i0] = u00 * a0 + u01 * a1;
                self.amps[i1] = u10 * a0 + u11 * a1;
            }
        }
        Ok(self)
    }

    pub fn h(&mut self, q: usize) -> Result<&mut Self, PhysicsError> {
        self.apply_gate1(q, &Gate1::h())
    }
    pub fn x(&mut self, q: usize) -> Result<&mut Self, PhysicsError> {
        self.apply_gate1(q, &Gate1::x())
    }
    pub fn y(&mut self, q: usize) -> Result<&mut Self, PhysicsError> {
        self.apply_gate1(q, &Gate1::y())
    }
    pub fn z(&mut self, q: usize) -> Result<&mut Self, PhysicsError> {
        self.apply_gate1(q, &Gate1::z())
    }
    pub fn rx(&mut self, q: usize, theta: f64) -> Result<&mut Self, PhysicsError> {
        self.apply_gate1(q, &Gate1::rx(theta))
    }
    pub fn ry(&mut self, q: usize, theta: f64) -> Result<&mut Self, PhysicsError> {
        self.apply_gate1(q, &Gate1::ry(theta))
    }
    pub fn rz(&mut self, q: usize, theta: f64) -> Result<&mut Self, PhysicsError> {
        self.apply_gate1(q, &Gate1::rz(theta))
    }

    /// Applies a 2-qubit `CNOT` (controlled-X) gate.
    pub fn cnot(&mut self, control: usize, target: usize) -> Result<&mut Self, PhysicsError> {
        self.check_qubit(control)?;
        self.check_qubit(target)?;
        if control == target {
            return Err(PhysicsError::DuplicateQubit { qubit: control });
        }
        let c_bit = 1usize << control;
        let t_bit = 1usize << target;
        let dim = self.amps.len();
        for x in 0..dim {
            if (x & c_bit) != 0 && (x & t_bit) == 0 {
                self.amps.swap(x, x | t_bit);
            }
        }
        Ok(self)
    }

    /// Applies a 2-qubit `CZ` (controlled-Z) gate.
    pub fn cz(&mut self, q0: usize, q1: usize) -> Result<&mut Self, PhysicsError> {
        self.check_qubit(q0)?;
        self.check_qubit(q1)?;
        if q0 == q1 {
            return Err(PhysicsError::DuplicateQubit { qubit: q0 });
        }
        let mask = (1usize << q0) | (1usize << q1);
        for (x, amp) in self.amps.iter_mut().enumerate() {
            if (x & mask) == mask {
                *amp = -*amp;
            }
        }
        Ok(self)
    }

    /// Applies a controlled phase gate `CP(theta)`: `|11> -> e^{i * theta} |11>`.
    pub fn cphase(&mut self, q0: usize, q1: usize, theta: f64) -> Result<&mut Self, PhysicsError> {
        self.check_qubit(q0)?;
        self.check_qubit(q1)?;
        if q0 == q1 {
            return Err(PhysicsError::DuplicateQubit { qubit: q0 });
        }
        let mask = (1usize << q0) | (1usize << q1);
        let phase = Complex64::exp_i(theta);
        for (x, amp) in self.amps.iter_mut().enumerate() {
            if (x & mask) == mask {
                *amp = *amp * phase;
            }
        }
        Ok(self)
    }

    /// Applies a 2-qubit SWAP gate.
    pub fn swap(&mut self, q0: usize, q1: usize) -> Result<&mut Self, PhysicsError> {
        self.check_qubit(q0)?;
        self.check_qubit(q1)?;
        if q0 == q1 {
            return Ok(self);
        }
        let b0 = 1usize << q0;
        let b1 = 1usize << q1;
        for x in 0..self.amps.len() {
            let v0 = (x & b0) != 0;
            let v1 = (x & b1) != 0;
            if v0 && !v1 {
                let y = (x ^ b0) | b1;
                self.amps.swap(x, y);
            }
        }
        Ok(self)
    }

    /// Applies exact diagonal Ising time evolution `U_C(gamma) = exp(-i * gamma * H)`.
    pub fn apply_ising_phase(
        &mut self,
        h: &IsingHamiltonian,
        gamma: f64,
    ) -> Result<&mut Self, PhysicsError> {
        if h.num_spins() != self.num_qubits {
            return Err(PhysicsError::InvalidInput(format!(
                "Hamiltonian size {} does not match statevector qubits {}",
                h.num_spins(),
                self.num_qubits
            )));
        }
        for (x, amp) in self.amps.iter_mut().enumerate() {
            let e = h.energy_bits(x);
            *amp = *amp * Complex64::exp_i(-gamma * e);
        }
        Ok(self)
    }

    /// Applies exact Quantum Fourier Transform (QFT) in-place across all qubits.
    /// Core subroutine of Shor's factoring/period-finding algorithm and Quantum Phase Estimation.
    pub fn apply_qft(&mut self) -> Result<&mut Self, PhysicsError> {
        let n = self.num_qubits;
        for j in (0..n).rev() {
            self.h(j)?;
            for k in (0..j).rev() {
                let angle = std::f64::consts::PI / (1usize << (j - k)) as f64;
                self.cphase(k, j, angle)?;
            }
        }
        for i in 0..(n / 2) {
            self.swap(i, n - 1 - i)?;
        }
        Ok(self)
    }

    /// Applies exact Inverse Quantum Fourier Transform (`QFT†`) in-place.
    pub fn apply_iqft(&mut self) -> Result<&mut Self, PhysicsError> {
        let n = self.num_qubits;
        for i in 0..(n / 2) {
            self.swap(i, n - 1 - i)?;
        }
        for j in 0..n {
            for k in 0..j {
                let angle = -std::f64::consts::PI / (1usize << (j - k)) as f64;
                self.cphase(k, j, angle)?;
            }
            self.h(j)?;
        }
        Ok(self)
    }

    /// Exact expectation value `<psi | H | psi>` for a diagonal Ising/Pauli-Z Hamiltonian.
    pub fn expectation_ising(&self, h: &IsingHamiltonian) -> Result<f64, PhysicsError> {
        if h.num_spins() != self.num_qubits {
            return Err(PhysicsError::InvalidInput(format!(
                "Hamiltonian size {} does not match statevector qubits {}",
                h.num_spins(),
                self.num_qubits
            )));
        }
        let mut exp_val = 0.0;
        for (x, amp) in self.amps.iter().enumerate() {
            exp_val += amp.norm_sq() * h.energy_bits(x);
        }
        Ok(exp_val)
    }

    /// Pure-state fidelity `F(|psi>, |phi>) = |<psi|phi>|^2 in [0, 1]`.
    /// Automatically invariant to unphysical global phase (`|psi>` and `e^{i*theta}|psi>` have F = 1).
    pub fn fidelity(&self, other: &Statevector) -> Result<f64, PhysicsError> {
        if self.num_qubits != other.num_qubits {
            return Err(PhysicsError::InvalidInput(format!(
                "Cannot compute fidelity between {}-qubit and {}-qubit states",
                self.num_qubits, other.num_qubits
            )));
        }
        let mut inner = Complex64::ZERO;
        for (&a, &b) in self.amps.iter().zip(&other.amps) {
            inner += a.conj() * b;
        }
        Ok(inner.norm_sq().clamp(0.0, 1.0))
    }

    /// Computes reduced density matrix purity `Tr(rho_A^2)` for `subsystem_qubits` by exact partial trace.
    ///
    /// - Equals `1.0` **if and only if** `subsystem_qubits` is completely unentangled (separable) from the rest.
    /// - Equals `1 / 2^{|A|}` for a maximally entangled subsystem (e.g., `0.5` for 1 qubit of a Bell pair).
    pub fn reduced_purity(&self, subsystem_qubits: &[usize]) -> Result<f64, PhysicsError> {
        if subsystem_qubits.is_empty() || subsystem_qubits.len() >= self.num_qubits {
            return Err(PhysicsError::InvalidInput(
                "Subsystem must be a strict non-empty subset of register qubits".into(),
            ));
        }
        let mut in_a = vec![false; self.num_qubits];
        for &q in subsystem_qubits {
            self.check_qubit(q)?;
            if in_a[q] {
                return Err(PhysicsError::DuplicateQubit { qubit: q });
            }
            in_a[q] = true;
        }

        let env_qubits: Vec<usize> = (0..self.num_qubits).filter(|&q| !in_a[q]).collect();
        let dim_a = 1usize << subsystem_qubits.len();
        let dim_b = 1usize << env_qubits.len();

        // Build reduced density matrix rho_A[i][j] = sum_b psi(i, b) * conj(psi(j, b))
        let mut rho = vec![Complex64::ZERO; dim_a * dim_a];

        // Map (a_idx, b_idx) -> full basis index
        let compose = |a_idx: usize, b_idx: usize| -> usize {
            let mut full = 0usize;
            for (pos, &q) in subsystem_qubits.iter().enumerate() {
                if (a_idx >> pos) & 1 != 0 {
                    full |= 1 << q;
                }
            }
            for (pos, &q) in env_qubits.iter().enumerate() {
                if (b_idx >> pos) & 1 != 0 {
                    full |= 1 << q;
                }
            }
            full
        };

        for b in 0..dim_b {
            for i in 0..dim_a {
                let psi_ib = self.amps[compose(i, b)];
                if psi_ib.norm_sq() == 0.0 {
                    continue;
                }
                for j in 0..dim_a {
                    let psi_jb = self.amps[compose(j, b)];
                    rho[i * dim_a + j] += psi_ib * psi_jb.conj();
                }
            }
        }

        // Tr(rho_A^2) = sum_{i,j} |rho_{ij}|^2 (since rho_A is Hermitian)
        let purity: f64 = rho.iter().map(|c| c.norm_sq()).sum();
        Ok(purity.clamp(0.0, 1.0))
    }

    /// Samples `shots` computational-basis bitstrings according to Born's rule `P(x) = |alpha_x|^2`.
    pub fn sample_shots(&self, shots: usize, seed: u64) -> ShotCounts {
        let mut cdf = Vec::with_capacity(self.amps.len());
        let mut acc = 0.0;
        for a in &self.amps {
            acc += a.norm_sq();
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }

        let mut rng = Rng::new(seed);
        let mut counts = BTreeMap::new();
        for _ in 0..shots {
            let u = rng.next_f64();
            let idx = cdf.partition_point(|&p| p < u).min(self.amps.len() - 1);
            *counts.entry(idx).or_insert(0) += 1;
        }
        ShotCounts {
            num_qubits: self.num_qubits,
            total_shots: shots,
            counts,
        }
    }
}

/// Result of running Grover's quantum search algorithm.
#[derive(Debug, Clone)]
pub struct GroverResult {
    pub num_qubits: usize,
    pub iterations: usize,
    pub state: Statevector,
    pub shots: ShotCounts,
    pub best_candidate: usize,
    pub success_probability: f64,
}

/// Runs exact Grover's amplitude amplification on an oracle predicate `is_marked(x)`.
///
/// Achieves quadratic `O(sqrt(N))` query complexity via alternating phase oracle `O`
/// and Grover diffusion operator `D = 2|s><s| - I`.
pub fn grover_search<F>(
    num_qubits: usize,
    is_marked: F,
    iterations: Option<usize>,
    shots: usize,
    seed: u64,
) -> Result<GroverResult, PhysicsError>
where
    F: Fn(usize) -> bool,
{
    let mut sv = Statevector::uniform(num_qubits)?;
    let dim = 1usize << num_qubits;

    let marked: Vec<bool> = (0..dim).map(&is_marked).collect();
    let num_marked = marked.iter().filter(|&&m| m).count();
    if num_marked == 0 {
        return Err(PhysicsError::InvalidInput(
            "Grover oracle matched 0 states".into(),
        ));
    }

    // Optimal Grover iteration count: floor(pi / 4 * sqrt(N / M))
    let iters = iterations.unwrap_or_else(|| {
        let opt = (std::f64::consts::FRAC_PI_4 * (dim as f64 / num_marked as f64).sqrt()).floor();
        (opt as usize).max(1)
    });

    for _ in 0..iters {
        // 1. Phase oracle: |x> -> -|x> for marked states
        for (x, &is_m) in marked.iter().enumerate() {
            if is_m {
                sv.amps[x] = -sv.amps[x];
            }
        }
        // 2. Grover diffusion operator: reflection about the mean amplitude
        let mean = sv
            .amps
            .iter()
            .fold(Complex64::ZERO, |acc, &a| acc + a)
            / (dim as f64);
        for a in &mut sv.amps {
            *a = mean * 2.0 - *a;
        }
    }

    let success_probability: f64 = sv
        .amps
        .iter()
        .enumerate()
        .filter(|(x, _)| marked[*x])
        .map(|(_, a)| a.norm_sq())
        .sum();
    let shot_counts = sv.sample_shots(shots, seed);
    let best_candidate = shot_counts
        .most_frequent()
        .map(|(s, _)| s)
        .unwrap_or(0);

    Ok(GroverResult {
        num_qubits,
        iterations: iters,
        state: sv,
        shots: shot_counts,
        best_candidate,
        success_probability,
    })
}

/// CHSH Bell-inequality / quantum contextuality stress test (inspired by Google Willow's
/// hardware contextuality verification methodology).
///
/// For any local hidden-variable (classical) theory, `|S| <= 2`.
/// Quantum mechanics reaches Tsirelson's bound `S = 2*sqrt(2) ≈ 2.8284` on a Bell state.
#[derive(Debug, Clone, Copy)]
pub struct ChshResult {
    pub e_ab: f64,
    pub e_ab_prime: f64,
    pub e_a_prime_b: f64,
    pub e_a_prime_b_prime: f64,
    pub s_value: f64,
    pub classical_bound: f64,
    pub tsirelson_bound: f64,
    pub violates_bell_inequality: bool,
}

/// Runs a Bell-state CHSH experiment with optional physical depolarizing noise `noise_p in [0, 1]`.
///
/// Measurement angles maximizing CHSH violation on `(|00> + |11>)/sqrt(2)`:
/// `a = 0`, `a' = pi/2`, `b = pi/4`, `b' = -pi/4` (rotated via `RY(-theta)` before Z readout).
pub fn chsh_bell_test(shots_per_setting: usize, noise_p: f64, seed: u64) -> Result<ChshResult, PhysicsError> {
    if !(0.0..=1.0).contains(&noise_p) || !noise_p.is_finite() {
        return Err(PhysicsError::InvalidInput(format!(
            "Depolarizing noise_p must be in [0, 1], got {noise_p}"
        )));
    }
    let correlator = |theta_a: f64, theta_b: f64, s: u64| -> Result<f64, PhysicsError> {
        let mut sv = Statevector::zero(2)?;
        sv.h(0)?.cnot(0, 1)?;
        sv.ry(0, -theta_a)?.ry(1, -theta_b)?;
        let shots = sv.sample_shots(shots_per_setting, s);
        let mut rng = Rng::new(s ^ 0xA5A5_5A5A);
        let mut sum = 0.0;
        for (&bits, &count) in &shots.counts {
            let z0 = if (bits & 1) == 0 { 1.0 } else { -1.0 };
            let z1 = if ((bits >> 1) & 1) == 0 { 1.0 } else { -1.0 };
            let corr = z0 * z1;
            for _ in 0..count {
                if noise_p > 0.0 && rng.next_f64() < noise_p {
                    // Depolarizing channel replaces outcome with maximally mixed ±1
                    sum += if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
                } else {
                    sum += corr;
                }
            }
        }
        Ok(sum / shots_per_setting as f64)
    };

    let pi = std::f64::consts::PI;
    let e_ab = correlator(0.0, pi / 4.0, seed)?;
    let e_ab_p = correlator(0.0, -pi / 4.0, seed.wrapping_add(1))?;
    let e_ap_b = correlator(pi / 2.0, pi / 4.0, seed.wrapping_add(2))?;
    let e_ap_bp = correlator(pi / 2.0, -pi / 4.0, seed.wrapping_add(3))?;

    let s_value = e_ab + e_ab_p + e_ap_b - e_ap_bp;
    Ok(ChshResult {
        e_ab,
        e_ab_prime: e_ab_p,
        e_a_prime_b: e_ap_b,
        e_a_prime_b_prime: e_ap_bp,
        s_value,
        classical_bound: 2.0,
        tsirelson_bound: 2.0 * std::f64::consts::SQRT_2,
        violates_bell_inequality: s_value.abs() > 2.0,
    })
}

/// Configuration for QAOA (Quantum Approximate Optimization Algorithm).
#[derive(Debug, Clone)]
pub struct QaoaConfig {
    pub depth_p: usize,
    pub shots: usize,
    pub seed: u64,
    pub restarts: usize,
    pub coord_iters: usize,
}

impl Default for QaoaConfig {
    fn default() -> Self {
        Self {
            depth_p: 2,
            shots: 2048,
            seed: 42,
            restarts: 12,
            coord_iters: 40,
        }
    }
}

/// Result of solving an Ising Hamiltonian via QAOA.
#[derive(Debug, Clone)]
pub struct QaoaResult {
    pub gammas: Vec<f64>,
    pub betas: Vec<f64>,
    pub expected_energy: f64,
    pub best_state: usize,
    pub best_energy: f64,
    pub statevector: Statevector,
    pub shots: ShotCounts,
}

/// Prepares the QAOA ansatz state `|psi(gamma, beta)> = prod_l exp(-i beta_l sum X_j) exp(-i gamma_l H) |+^n>`.
pub fn qaoa_state(
    h: &IsingHamiltonian,
    gammas: &[f64],
    betas: &[f64],
) -> Result<Statevector, PhysicsError> {
    if gammas.len() != betas.len() || gammas.is_empty() {
        return Err(PhysicsError::InvalidInput(
            "QAOA gammas and betas must be non-empty and have equal length".into(),
        ));
    }
    let mut sv = Statevector::uniform(h.num_spins())?;
    for (&gamma, &beta) in gammas.iter().zip(betas) {
        sv.apply_ising_phase(h, gamma)?;
        for q in 0..h.num_spins() {
            sv.rx(q, 2.0 * beta)?;
        }
    }
    Ok(sv)
}

/// Optimizes QAOA angles `(gamma, beta)` to minimize `<psi|H|psi>` and samples bitstring solutions.
pub fn solve_qaoa(h: &IsingHamiltonian, cfg: &QaoaConfig) -> Result<QaoaResult, PhysicsError> {
    let p = cfg.depth_p.max(1);
    let mut rng = Rng::new(cfg.seed);

    let mut global_best_e = f64::INFINITY;
    let mut global_gammas = vec![0.0; p];
    let mut global_betas = vec![0.0; p];

    let pi = std::f64::consts::PI;

    for r in 0..cfg.restarts.max(1) {
        let mut gammas: Vec<f64> = if r == 0 {
            // Smooth adiabatic-inspired initial schedule
            (0..p)
                .map(|l| 0.4 + 0.6 * (l as f64 + 0.5) / p as f64)
                .collect()
        } else {
            (0..p).map(|_| rng.next_f64() * pi).collect()
        };
        let mut betas: Vec<f64> = if r == 0 {
            (0..p)
                .map(|l| 0.5 * (1.0 - (l as f64 + 0.5) / p as f64) + 0.1)
                .collect()
        } else {
            (0..p).map(|_| rng.next_f64() * (pi / 2.0)).collect()
        };

        let mut cur_e = qaoa_state(h, &gammas, &betas)?.expectation_ising(h)?;
        let mut step = 0.4;

        // Pattern / coordinate descent optimization over variational parameters
        for _ in 0..cfg.coord_iters {
            let mut improved = false;
            for l in 0..p {
                for dir in [-1.0, 1.0] {
                    gammas[l] += dir * step;
                    let e = qaoa_state(h, &gammas, &betas)?.expectation_ising(h)?;
                    if e < cur_e - 1e-10 {
                        cur_e = e;
                        improved = true;
                        break;
                    } else {
                        gammas[l] -= dir * step;
                    }
                }
                for dir in [-1.0, 1.0] {
                    betas[l] += dir * step;
                    let e = qaoa_state(h, &gammas, &betas)?.expectation_ising(h)?;
                    if e < cur_e - 1e-10 {
                        cur_e = e;
                        improved = true;
                        break;
                    } else {
                        betas[l] -= dir * step;
                    }
                }
            }
            if !improved {
                step *= 0.5;
                if step < 1e-4 {
                    break;
                }
            }
        }

        if cur_e < global_best_e {
            global_best_e = cur_e;
            global_gammas = gammas;
            global_betas = betas;
        }
    }

    let statevector = qaoa_state(h, &global_gammas, &global_betas)?;
    let expected_energy = statevector.expectation_ising(h)?;
    let shots = statevector.sample_shots(cfg.shots, cfg.seed.wrapping_add(999));

    let mut best_state = 0usize;
    let mut best_energy = f64::INFINITY;
    for &state in shots.counts.keys() {
        let e = h.energy_bits(state);
        if e < best_energy {
            best_energy = e;
            best_state = state;
        }
    }

    Ok(QaoaResult {
        gammas: global_gammas,
        betas: global_betas,
        expected_energy,
        best_state,
        best_energy,
        statevector,
        shots,
    })
}

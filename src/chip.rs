//! Physics-accurate Quantum Chip Simulator:
//! - Exact `DensityMatrix` open-quantum-system simulator (CPTP Kraus channels)
//! - Physical decoherence: `T1` amplitude damping (energy relaxation), `T2` pure dephasing (`T2 <= 2*T1`),
//!   finite-temperature thermal excitation, depolarizing & noise-biased Pauli channels, and readout error
//! - Realistic hardware profiles modeled on Google Willow, IBM Heron, Quantinuum H2, and AWS Ocelot
//! - Full hardware pipeline: Circuit -> Commutation Opt -> Chip Topology Routing -> Timed Layer Noise -> Readout

use std::collections::BTreeMap;

use crate::compiler::{Circuit, HardwareTopology, Op, route_circuit};
use crate::error::PhysicsError;
use crate::math::{Complex64, Rng};
use crate::quantum::{Gate1, ShotCounts, Statevector};

/// Real physical hardware specification of a quantum processor chip.
#[derive(Debug, Clone)]
pub struct ChipProfile {
    pub name: String,
    pub topology: HardwareTopology,
    /// Energy relaxation time T1 in nanoseconds (`|1> -> |0>` decay).
    pub t1_ns: f64,
    /// Coherence / dephasing time T2 in nanoseconds (physical law: `T2 <= 2 * T1`).
    pub t2_ns: f64,
    /// Equilibrium excited-state thermal population `p_exc = 1 / (1 + exp(h*f / kB*T))`.
    pub thermal_excited_pop: f64,
    /// Single-qubit gate duration in nanoseconds.
    pub gate_1q_ns: f64,
    /// Two-qubit gate duration in nanoseconds.
    pub gate_2q_ns: f64,
    /// Single-qubit Pauli error rates `(px, py, pz)` per 1Q gate.
    pub err_1q: (f64, f64, f64),
    /// Two-qubit depolarizing error rate per 2Q gate (uniform over 15 non-identity 2Q Paulis).
    pub err_2q_depol: f64,
    /// Optional biased Z-noise rate applied on each qubit of a 2Q gate (for cat qubits).
    pub err_2q_z_bias: f64,
    /// Measurement readout assignment error `(p_0_given_1, p_1_given_0)`.
    pub readout_err: (f64, f64),
}

impl ChipProfile {
    /// Validates physical consistency constraints (`T1 > 0`, `0 < T2 <= 2 * T1`, valid probabilities).
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if !self.t1_ns.is_finite() || self.t1_ns <= 0.0 {
            return Err(PhysicsError::InvalidInput(format!(
                "Chip '{}': T1 must be > 0, got {}",
                self.name, self.t1_ns
            )));
        }
        if !self.t2_ns.is_finite() || self.t2_ns <= 0.0 || self.t2_ns > 2.0 * self.t1_ns + 1e-9 {
            return Err(PhysicsError::InvalidInput(format!(
                "Chip '{}': physical law requires 0 < T2 <= 2*T1 (got T2={} ns, 2*T1={} ns)",
                self.name,
                self.t2_ns,
                2.0 * self.t1_ns
            )));
        }
        if !(0.0..=0.5).contains(&self.thermal_excited_pop) {
            return Err(PhysicsError::InvalidInput(format!(
                "Chip '{}': thermal_excited_pop must be in [0, 0.5], got {}",
                self.name, self.thermal_excited_pop
            )));
        }
        Ok(())
    }

    /// Zero-noise ideal all-to-all reference chip.
    pub fn ideal(num_qubits: usize) -> Self {
        Self {
            name: format!("ideal-{num_qubits}q"),
            topology: all_to_all_topology(num_qubits),
            t1_ns: 1e15,
            t2_ns: 2e15,
            thermal_excited_pop: 0.0,
            gate_1q_ns: 20.0,
            gate_2q_ns: 40.0,
            err_1q: (0.0, 0.0, 0.0),
            err_2q_depol: 0.0,
            err_2q_z_bias: 0.0,
            readout_err: (0.0, 0.0),
        }
    }

    /// Google Willow-inspired superconducting 2D grid processor (`T1=68us, T2=89us, 2Q=34ns @ 0.3%`).
    pub fn willow_grid(rows: usize, cols: usize) -> Self {
        Self {
            name: format!("google-willow-{}x{}", rows, cols),
            topology: HardwareTopology::grid_2d(rows, cols),
            t1_ns: 68_000.0,
            t2_ns: 89_000.0,
            thermal_excited_pop: 0.005, // ~15 mK cryostat residual thermal population
            gate_1q_ns: 25.0,
            gate_2q_ns: 34.0,
            err_1q: (0.00017, 0.00017, 0.00017),
            err_2q_depol: 0.003,
            err_2q_z_bias: 0.0,
            readout_err: (0.008, 0.004),
        }
    }

    /// IBM Heron-inspired superconducting processor (`T1=150us, T2=120us, 2Q=68ns @ 0.15%`).
    pub fn ibm_heron(num_qubits: usize) -> Self {
        Self {
            name: format!("ibm-heron-{num_qubits}q"),
            topology: HardwareTopology::linear(num_qubits),
            t1_ns: 150_000.0,
            t2_ns: 120_000.0,
            thermal_excited_pop: 0.004,
            gate_1q_ns: 32.0,
            gate_2q_ns: 68.0,
            err_1q: (0.0001, 0.0001, 0.0001),
            err_2q_depol: 0.0015,
            err_2q_z_bias: 0.0,
            readout_err: (0.010, 0.005),
        }
    }

    /// Quantinuum H2-inspired trapped-ion QCCD processor (all-to-all connectivity, long coherence, slower gates).
    pub fn quantinuum_h2(num_qubits: usize) -> Self {
        Self {
            name: format!("quantinuum-h2-{num_qubits}q"),
            topology: all_to_all_topology(num_qubits),
            t1_ns: 10_000_000_000.0, // 10 s
            t2_ns: 2_000_000_000.0,  // 2 s
            thermal_excited_pop: 0.0001,
            gate_1q_ns: 50_000.0,  // 50 us
            gate_2q_ns: 500_000.0, // 500 us
            err_1q: (0.00001, 0.00001, 0.00001),
            err_2q_depol: 0.001,
            err_2q_z_bias: 0.0,
            readout_err: (0.0015, 0.0015),
        }
    }

    /// AWS Ocelot-inspired bosonic cat-qubit processor (exponentially suppressed X bit-flips, Z-biased noise).
    pub fn aws_ocelot_cat(rows: usize, cols: usize) -> Self {
        Self {
            name: format!("aws-ocelot-cat-{}x{}", rows, cols),
            topology: HardwareTopology::grid_2d(rows, cols),
            t1_ns: 10_000_000.0, // 10 ms bit-flip protection via cat-state photon stabilization
            t2_ns: 40_000.0,     // 40 us phase-flip dominated
            thermal_excited_pop: 0.0001,
            gate_1q_ns: 50.0,
            gate_2q_ns: 250.0,
            err_1q: (0.00001, 0.00001, 0.0025), // 250:1 Z-over-X noise bias!
            err_2q_depol: 0.00005,
            err_2q_z_bias: 0.004,
            readout_err: (0.005, 0.005),
        }
    }
}

fn all_to_all_topology(n: usize) -> HardwareTopology {
    let mut adj = vec![Vec::with_capacity(n.saturating_sub(1)); n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                adj[i].push(j);
            }
        }
    }
    HardwareTopology {
        name: format!("all-to-all-{n}"),
        num_qubits: n,
        adj,
    }
}

/// Exact open-quantum-system density matrix `rho` (`2^n x 2^n`, Hermitian, PSD, `Tr(rho) = 1`).
#[derive(Debug, Clone)]
pub struct DensityMatrix {
    num_qubits: usize,
    dim: usize,
    data: Vec<Complex64>,
}

impl DensityMatrix {
    /// Initializes `|0...0><0...0>` for `1..=8` qubits (exact `2^n x 2^n` mixed state).
    pub fn zero(num_qubits: usize) -> Result<Self, PhysicsError> {
        if num_qubits == 0 || num_qubits > 8 {
            return Err(PhysicsError::InvalidInput(format!(
                "Exact DensityMatrix supports 1..=8 qubits, got {num_qubits}"
            )));
        }
        let dim = 1usize << num_qubits;
        let mut data = vec![Complex64::ZERO; dim * dim];
        data[0] = Complex64::ONE;
        Ok(Self {
            num_qubits,
            dim,
            data,
        })
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Complex64 {
        self.data[r * self.dim + c]
    }

    #[inline]
    fn set(&mut self, r: usize, c: usize, val: Complex64) {
        self.data[r * self.dim + c] = val;
    }

    /// Trace `Tr(rho) = sum_i rho_{ii}` (must remain `1.0` under all CPTP Kraus channels).
    pub fn trace(&self) -> Complex64 {
        let mut tr = Complex64::ZERO;
        for i in 0..self.dim {
            tr += self.get(i, i);
        }
        tr
    }

    /// State purity `Tr(rho^2) in [1/2^n, 1.0]`. Equals `1.0` for pure states; drops under decoherence.
    pub fn purity(&self) -> f64 {
        let mut p = 0.0;
        for i in 0..self.dim {
            for j in 0..self.dim {
                p += (self.get(i, j) * self.get(j, i)).re;
            }
        }
        p.clamp(0.0, 1.0)
    }

    /// Exact state fidelity against a pure reference state `F = <psi | rho | psi>`.
    pub fn fidelity_with_pure(&self, psi: &Statevector) -> Result<f64, PhysicsError> {
        if psi.num_qubits() != self.num_qubits {
            return Err(PhysicsError::InvalidInput(format!(
                "Qubit count mismatch: DensityMatrix has {}, Statevector has {}",
                self.num_qubits,
                psi.num_qubits()
            )));
        }
        let amps = psi.amplitudes();
        let mut acc = Complex64::ZERO;
        for i in 0..self.dim {
            let ai_conj = amps[i].conj();
            if ai_conj.norm_sq() == 0.0 {
                continue;
            }
            for j in 0..self.dim {
                acc += ai_conj * self.get(i, j) * amps[j];
            }
        }
        Ok(acc.re.clamp(0.0, 1.0))
    }

    /// Diagonal Born measurement probabilities `P(x) = rho_{xx}.re`.
    pub fn probabilities(&self) -> Vec<f64> {
        (0..self.dim).map(|i| self.get(i, i).re.max(0.0)).collect()
    }

    /// Verifies physical density-matrix invariants: `Tr(rho) == 1` and `rho == rho†`.
    pub fn verify_physical(&self, tol: f64) -> Result<(), PhysicsError> {
        let tr = self.trace();
        if (tr.re - 1.0).abs() > tol || tr.im.abs() > tol {
            return Err(PhysicsError::NotNormalized {
                norm_sq: tr.re,
                tol,
            });
        }
        for i in 0..self.dim {
            for j in (i + 1)..self.dim {
                let err = (self.get(i, j) - self.get(j, i).conj()).norm();
                if err > tol {
                    return Err(PhysicsError::NotHermitian {
                        max_err: err,
                        row: i,
                        col: j,
                        tol,
                    });
                }
            }
        }
        Ok(())
    }

    /// Applies an arbitrary single-qubit CPTP Kraus channel `rho -> sum_k K_k rho K_k†`
    /// directly in `O(4^n)` without constructing full `2^n x 2^n` matrices.
    pub fn apply_kraus_1q(&mut self, qubit: usize, kraus_ops: &[[[Complex64; 2]; 2]]) -> Result<(), PhysicsError> {
        if qubit >= self.num_qubits {
            return Err(PhysicsError::QubitOutOfRange {
                qubit,
                num_qubits: self.num_qubits,
            });
        }
        let bit = 1usize << qubit;
        let dim = self.dim;
        let mut next = vec![Complex64::ZERO; dim * dim];

        // Iterate over pairs of (row_base, col_base) where bit `qubit` is 0
        for r0 in 0..dim {
            if (r0 & bit) != 0 {
                continue;
            }
            let r1 = r0 | bit;
            for c0 in 0..dim {
                if (c0 & bit) != 0 {
                    continue;
                }
                let c1 = c0 | bit;

                let block = [
                    [self.get(r0, c0), self.get(r0, c1)],
                    [self.get(r1, c0), self.get(r1, c1)],
                ];

                let mut out = [[Complex64::ZERO; 2]; 2];
                for k in kraus_ops {
                    // temp = K * block
                    let mut tmp = [[Complex64::ZERO; 2]; 2];
                    for a in 0..2 {
                        for b in 0..2 {
                            tmp[a][b] = k[a][0] * block[0][b] + k[a][1] * block[1][b];
                        }
                    }
                    // out += temp * K†
                    for a in 0..2 {
                        for b in 0..2 {
                            out[a][b] += tmp[a][0] * k[b][0].conj() + tmp[a][1] * k[b][1].conj();
                        }
                    }
                }

                next[r0 * dim + c0] = out[0][0];
                next[r0 * dim + c1] = out[0][1];
                next[r1 * dim + c0] = out[1][0];
                next[r1 * dim + c1] = out[1][1];
            }
        }

        self.data = next;
        Ok(())
    }

    /// Applies a single-qubit unitary gate `rho -> U rho U†`.
    pub fn apply_gate1(&mut self, qubit: usize, gate: &Gate1) -> Result<(), PhysicsError> {
        gate.verify_unitary(1e-9)?;
        self.apply_kraus_1q(qubit, &[gate.m])
    }

    /// Applies exact 2-qubit `CNOT(control, target)` (`rho -> U rho U†`).
    pub fn apply_cnot(&mut self, control: usize, target: usize) -> Result<(), PhysicsError> {
        if control >= self.num_qubits {
            return Err(PhysicsError::QubitOutOfRange {
                qubit: control,
                num_qubits: self.num_qubits,
            });
        }
        if target >= self.num_qubits {
            return Err(PhysicsError::QubitOutOfRange {
                qubit: target,
                num_qubits: self.num_qubits,
            });
        }
        if control == target {
            return Err(PhysicsError::DuplicateQubit { qubit: control });
        }
        let c_bit = 1usize << control;
        let t_bit = 1usize << target;
        let perm = |x: usize| if (x & c_bit) != 0 { x ^ t_bit } else { x };
        let dim = self.dim;
        let mut next = vec![Complex64::ZERO; dim * dim];
        for r in 0..dim {
            let nr = perm(r);
            for c in 0..dim {
                next[nr * dim + perm(c)] = self.get(r, c);
            }
        }
        self.data = next;
        Ok(())
    }

    /// Applies exact 2-qubit `CZ(a, b)`.
    pub fn apply_cz(&mut self, a: usize, b: usize) -> Result<(), PhysicsError> {
        if a >= self.num_qubits || b >= self.num_qubits {
            return Err(PhysicsError::QubitOutOfRange {
                qubit: a.max(b),
                num_qubits: self.num_qubits,
            });
        }
        let mask = (1usize << a) | (1usize << b);
        for r in 0..self.dim {
            let sr = if (r & mask) == mask { -1.0 } else { 1.0 };
            for c in 0..self.dim {
                let sc = if (c & mask) == mask { -1.0 } else { 1.0 };
                if sr * sc < 0.0 {
                    let v = self.get(r, c);
                    self.set(r, c, -v);
                }
            }
        }
        Ok(())
    }

    /// Applies exact 2-qubit `SWAP(a, b)`.
    pub fn apply_swap(&mut self, a: usize, b: usize) -> Result<(), PhysicsError> {
        if a == b {
            return Ok(());
        }
        self.apply_cnot(a, b)?;
        self.apply_cnot(b, a)?;
        self.apply_cnot(a, b)
    }

    /// Applies exact physical **Generalized Amplitude Damping + Pure Dephasing (`T1` + `T2` + cryostat `T`)**
    /// over elapsed duration `dt_ns` on `qubit`.
    ///
    /// - Relaxation rate: `gamma = 1 - exp(-dt / T1)`
    /// - Pure dephasing rate: `1/T_phi = max(0, 1/T2 - 1/(2*T1))`, `lambda = 1 - exp(-dt / T_phi)`
    pub fn apply_thermal_relaxation(
        &mut self,
        qubit: usize,
        dt_ns: f64,
        t1_ns: f64,
        t2_ns: f64,
        p_exc: f64,
    ) -> Result<(), PhysicsError> {
        if dt_ns <= 0.0 {
            return Ok(());
        }
        // 1. Generalized amplitude damping (exact finite-temperature T1 channel)
        let gamma = 1.0 - (-dt_ns / t1_ns).exp();
        if gamma > 1e-15 {
            let p0 = (1.0 - p_exc).clamp(0.0, 1.0);
            let p1 = p_exc.clamp(0.0, 1.0);
            let s_p0 = p0.sqrt();
            let s_p1 = p1.sqrt();
            let s_1mg = (1.0 - gamma).max(0.0).sqrt();
            let s_g = gamma.sqrt();

            let k0 = [
                [Complex64::new(s_p0, 0.0), Complex64::ZERO],
                [Complex64::ZERO, Complex64::new(s_p0 * s_1mg, 0.0)],
            ];
            let k1 = [
                [Complex64::ZERO, Complex64::new(s_p0 * s_g, 0.0)],
                [Complex64::ZERO, Complex64::ZERO],
            ];
            let k2 = [
                [Complex64::new(s_p1 * s_1mg, 0.0), Complex64::ZERO],
                [Complex64::ZERO, Complex64::new(s_p1, 0.0)],
            ];
            let k3 = [
                [Complex64::ZERO, Complex64::ZERO],
                [Complex64::new(s_p1 * s_g, 0.0), Complex64::ZERO],
            ];
            if p1 > 1e-15 {
                self.apply_kraus_1q(qubit, &[k0, k1, k2, k3])?;
            } else {
                self.apply_kraus_1q(qubit, &[k0, k1])?;
            }
        }

        // 2. Pure dephasing (1/T_phi = 1/T2 - 1/(2*T1))
        let inv_tphi = (1.0 / t2_ns) - (1.0 / (2.0 * t1_ns));
        if inv_tphi > 1e-18 {
            let decay = (-dt_ns * inv_tphi).exp();
            let pz = (0.5 * (1.0 - decay)).clamp(0.0, 0.5);
            if pz > 1e-15 {
                self.apply_pauli_noise_1q(qubit, 0.0, 0.0, pz)?;
            }
        }
        Ok(())
    }

    /// Applies an asymmetric / biased single-qubit Pauli noise channel `(px, py, pz)`.
    pub fn apply_pauli_noise_1q(
        &mut self,
        qubit: usize,
        px: f64,
        py: f64,
        pz: f64,
    ) -> Result<(), PhysicsError> {
        let p_tot = px + py + pz;
        if p_tot <= 1e-15 {
            return Ok(());
        }
        if p_tot > 1.0 + 1e-12 {
            return Err(PhysicsError::InvalidInput(format!(
                "Pauli noise probabilities sum to {p_tot} > 1"
            )));
        }
        let pi = (1.0 - p_tot).max(0.0);
        let mut kraus = Vec::with_capacity(4);
        let scale = |m: [[Complex64; 2]; 2], s: f64| {
            [
                [m[0][0] * s, m[0][1] * s],
                [m[1][0] * s, m[1][1] * s],
            ]
        };
        let id = [
            [Complex64::ONE, Complex64::ZERO],
            [Complex64::ZERO, Complex64::ONE],
        ];
        if pi > 0.0 {
            kraus.push(scale(id, pi.sqrt()));
        }
        if px > 0.0 {
            kraus.push(scale(Gate1::x().m, px.sqrt()));
        }
        if py > 0.0 {
            kraus.push(scale(Gate1::y().m, py.sqrt()));
        }
        if pz > 0.0 {
            kraus.push(scale(Gate1::z().m, pz.sqrt()));
        }
        self.apply_kraus_1q(qubit, &kraus)
    }

    /// Applies a 2-qubit depolarizing channel with total error probability `p` on `(q0, q1)`
    /// (exact 15-Pauli depolarizing map: `rho -> (1 - p) rho + (p/15) sum_{P != II} P rho P`).
    pub fn apply_depolarizing_2q(&mut self, q0: usize, q1: usize, p: f64) -> Result<(), PhysicsError> {
        if p <= 1e-15 {
            return Ok(());
        }
        // Exact implementation via local Pauli mixing:
        // (1 - 16p/15) rho + (p/15) sum_{A,B in {I,X,Y,Z}} (A⊗B) rho (A⊗B)
        let paulis = [
            [[Complex64::ONE, Complex64::ZERO], [Complex64::ZERO, Complex64::ONE]],
            Gate1::x().m,
            Gate1::y().m,
            Gate1::z().m,
        ];
        let orig = self.clone();
        let w_keep = 1.0 - (16.0 * p / 15.0);
        let w_mix = p / 15.0;
        let mut acc = vec![Complex64::ZERO; self.dim * self.dim];
        for (dst, &src) in acc.iter_mut().zip(&orig.data) {
            *dst = src * w_keep;
        }
        for pa in &paulis {
            let mut tmp_a = orig.clone();
            tmp_a.apply_kraus_1q(q0, &[*pa])?;
            for pb in &paulis {
                let mut tmp_ab = tmp_a.clone();
                tmp_ab.apply_kraus_1q(q1, &[*pb])?;
                for (dst, &src) in acc.iter_mut().zip(&tmp_ab.data) {
                    *dst += src * w_mix;
                }
            }
        }
        self.data = acc;
        Ok(())
    }

    /// Samples `shots` measurements from `rho`, applying physical readout assignment confusion `(p01, p10)`.
    pub fn sample_noisy_shots(
        &self,
        shots: usize,
        readout_err: (f64, f64),
        seed: u64,
    ) -> ShotCounts {
        let probs = self.probabilities();
        let mut cdf = Vec::with_capacity(self.dim);
        let mut acc = 0.0;
        for p in probs {
            acc += p;
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        let (p_0_given_1, p_1_given_0) = readout_err;
        let mut rng = Rng::new(seed);
        let mut counts = BTreeMap::new();

        for _ in 0..shots {
            let u = rng.next_f64();
            let mut bits = cdf.partition_point(|&p| p < u).min(self.dim - 1);
            if p_0_given_1 > 0.0 || p_1_given_0 > 0.0 {
                for q in 0..self.num_qubits {
                    let is_one = ((bits >> q) & 1) != 0;
                    if is_one && rng.next_f64() < p_0_given_1 {
                        bits ^= 1 << q;
                    } else if !is_one && rng.next_f64() < p_1_given_0 {
                        bits ^= 1 << q;
                    }
                }
            }
            *counts.entry(bits).or_insert(0) += 1;
        }

        ShotCounts {
            num_qubits: self.num_qubits,
            total_shots: shots,
            counts,
        }
    }
}

/// Complete physical execution telemetry from running a circuit on a simulated quantum chip.
#[derive(Debug, Clone)]
pub struct ChipRunReport {
    pub chip_name: String,
    pub num_qubits: usize,
    pub logical_gates: usize,
    pub compiled_gates: usize,
    pub inserted_swaps: usize,
    pub circuit_depth: usize,
    pub total_duration_ns: f64,
    pub state_fidelity: f64,
    pub state_purity: f64,
    pub density_matrix: DensityMatrix,
    pub shots: ShotCounts,
}

/// End-to-end physical Quantum Chip Simulator (compiler + topology router + timed Kraus noise).
#[derive(Debug, Clone)]
pub struct ChipSimulator {
    pub profile: ChipProfile,
}

impl ChipSimulator {
    pub fn new(profile: ChipProfile) -> Result<Self, PhysicsError> {
        profile.validate()?;
        Ok(Self { profile })
    }

    /// Compiles, routes onto the chip's physical coupling graph, schedules parallel gate layers,
    /// simulates exact `T1`/`T2`/gate/idle decoherence via `DensityMatrix`, and samples noisy readout shots.
    pub fn run(
        &self,
        logical_circuit: &Circuit,
        shots: usize,
        seed: u64,
    ) -> Result<ChipRunReport, PhysicsError> {
        let n = logical_circuit.num_qubits;
        if n > self.profile.topology.num_qubits {
            return Err(PhysicsError::InvalidInput(format!(
                "Circuit needs {n} qubits, chip '{}' has {}",
                self.profile.name, self.profile.topology.num_qubits
            )));
        }

        // 1. Ideal reference statevector (padded to chip size if needed)
        let ideal_sv = logical_circuit.simulate()?;

        // 2. Compile: decompose RZZ -> commutation optimize -> route onto physical chip topology
        let decomp = logical_circuit.decompose_rzz()?;
        let opt = decomp.optimize_with_commutation();
        // Restrict topology view to `n` qubits when exact density matrix runs on `n` active qubits
        let sub_topo = sub_topology(&self.profile.topology, n);
        let routed = route_circuit(&opt, &sub_topo, true)?;

        // Decompose hardware SWAPs into 3 native CNOTs (physical cost on superconducting/ion chips!)
        let mut native_ops = Vec::with_capacity(routed.circuit.ops.len());
        for op in &routed.circuit.ops {
            match *op {
                Op::Swap(a, b) => {
                    native_ops.push(Op::Cnot(a, b));
                    native_ops.push(Op::Cnot(b, a));
                    native_ops.push(Op::Cnot(a, b));
                }
                ref other => native_ops.push(other.clone()),
            }
        }
        let native_circuit = Circuit {
            num_qubits: n,
            ops: native_ops,
        };

        // 3. Schedule into parallel time layers (ASAP scheduling)
        let layers = schedule_layers(&native_circuit);
        let mut rho = DensityMatrix::zero(n)?;
        let mut total_duration_ns = 0.0;

        for layer in &layers {
            let layer_dt = layer
                .iter()
                .map(|op| {
                    if op.is_two_qubit() {
                        self.profile.gate_2q_ns
                    } else {
                        self.profile.gate_1q_ns
                    }
                })
                .fold(0.0f64, f64::max);
            total_duration_ns += layer_dt;

            // Execute ideal unitaries + gate noise in this layer
            for op in layer {
                match *op {
                    Op::H(q) => {
                        rho.apply_gate1(q, &Gate1::h())?;
                        self.apply_1q_err(&mut rho, q)?;
                    }
                    Op::X(q) => {
                        rho.apply_gate1(q, &Gate1::x())?;
                        self.apply_1q_err(&mut rho, q)?;
                    }
                    Op::Y(q) => {
                        rho.apply_gate1(q, &Gate1::y())?;
                        self.apply_1q_err(&mut rho, q)?;
                    }
                    Op::Z(q) => {
                        rho.apply_gate1(q, &Gate1::z())?;
                        self.apply_1q_err(&mut rho, q)?;
                    }
                    Op::Rx(q, t) => {
                        rho.apply_gate1(q, &Gate1::rx(t))?;
                        self.apply_1q_err(&mut rho, q)?;
                    }
                    Op::Ry(q, t) => {
                        rho.apply_gate1(q, &Gate1::ry(t))?;
                        self.apply_1q_err(&mut rho, q)?;
                    }
                    Op::Rz(q, t) => {
                        rho.apply_gate1(q, &Gate1::rz(t))?;
                        self.apply_1q_err(&mut rho, q)?;
                    }
                    Op::Cnot(a, b) => {
                        rho.apply_cnot(a, b)?;
                        self.apply_2q_err(&mut rho, a, b)?;
                    }
                    Op::Cz(a, b) => {
                        rho.apply_cz(a, b)?;
                        self.apply_2q_err(&mut rho, a, b)?;
                    }
                    Op::Swap(a, b) => {
                        rho.apply_swap(a, b)?;
                        self.apply_2q_err(&mut rho, a, b)?;
                    }
                    Op::Rzz(a, b, t) => {
                        rho.apply_cnot(a, b)?;
                        rho.apply_gate1(b, &Gate1::rz(t))?;
                        rho.apply_cnot(a, b)?;
                        self.apply_2q_err(&mut rho, a, b)?;
                    }
                }
            }

            // Apply physical T1 + T2 thermal decoherence across ALL qubits (active + idle!) for `layer_dt`
            for q in 0..n {
                rho.apply_thermal_relaxation(
                    q,
                    layer_dt,
                    self.profile.t1_ns,
                    self.profile.t2_ns,
                    self.profile.thermal_excited_pop,
                )?;
            }
        }

        rho.verify_physical(1e-7)?;
        let state_fidelity = rho.fidelity_with_pure(&ideal_sv)?;
        let state_purity = rho.purity();
        let shot_counts = rho.sample_noisy_shots(shots, self.profile.readout_err, seed);
        let stats = native_circuit.stats();

        Ok(ChipRunReport {
            chip_name: self.profile.name.clone(),
            num_qubits: n,
            logical_gates: logical_circuit.ops.len(),
            compiled_gates: stats.total_gates,
            inserted_swaps: routed.inserted_swaps,
            circuit_depth: layers.len(),
            total_duration_ns,
            state_fidelity,
            state_purity,
            density_matrix: rho,
            shots: shot_counts,
        })
    }

    fn apply_1q_err(&self, rho: &mut DensityMatrix, q: usize) -> Result<(), PhysicsError> {
        let (px, py, pz) = self.profile.err_1q;
        rho.apply_pauli_noise_1q(q, px, py, pz)
    }

    fn apply_2q_err(&self, rho: &mut DensityMatrix, a: usize, b: usize) -> Result<(), PhysicsError> {
        rho.apply_depolarizing_2q(a, b, self.profile.err_2q_depol)?;
        if self.profile.err_2q_z_bias > 0.0 {
            rho.apply_pauli_noise_1q(a, 0.0, 0.0, self.profile.err_2q_z_bias)?;
            rho.apply_pauli_noise_1q(b, 0.0, 0.0, self.profile.err_2q_z_bias)?;
        }
        Ok(())
    }
}

fn sub_topology(topo: &HardwareTopology, n: usize) -> HardwareTopology {
    if topo.num_qubits == n {
        return topo.clone();
    }
    let mut adj = vec![Vec::new(); n];
    for i in 0..n {
        for &nbr in &topo.adj[i] {
            if nbr < n {
                adj[i].push(nbr);
            }
        }
    }
    HardwareTopology {
        name: topo.name.clone(),
        num_qubits: n,
        adj,
    }
}

fn schedule_layers(circuit: &Circuit) -> Vec<Vec<Op>> {
    let mut qubit_layer = vec![0usize; circuit.num_qubits];
    let mut layers: Vec<Vec<Op>> = Vec::new();

    for op in &circuit.ops {
        let qs = op.qubits();
        let target_layer = qs.iter().map(|&q| qubit_layer[q]).max().unwrap_or(0);
        if layers.len() <= target_layer {
            layers.resize_with(target_layer + 1, Vec::new);
        }
        layers[target_layer].push(op.clone());
        for &q in &qs {
            qubit_layer[q] = target_layer + 1;
        }
    }
    layers
}

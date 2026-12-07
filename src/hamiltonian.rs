//! Shared physics bridge: Classical Ising / Quantum Pauli-Z Hamiltonian.
//!
//! $$H(\mathbf{s}) = \sum_i h_i s_i + \sum_{i < j} J_{ij} s_i s_j + c, \quad s_i \in \{+1, -1\}$$
//!
//! Under the standard computational-basis mapping:
//! - bit `0` (`|0⟩`) corresponds to spin `s_i = +1` (`Z|0⟩ = +|0⟩`)
//! - bit `1` (`|1⟩`) corresponds to spin `s_i = -1` (`Z|1⟩ = -|1⟩`)
//!
//! The exact same Hamiltonian drives:
//! - **Classical** exact diagonalization & Boltzmann thermodynamics
//! - **Thermal** Metropolis-Hastings, Block-Gibbs / p-bit sampling, Simulated Annealing, Parallel Tempering
//! - **Quantum** diagonal phase evolution `exp(-i * gamma * H)` in QAOA and energy expectation `<psi|H|psi>`

use crate::error::PhysicsError;
use crate::math::Rng;

/// Exact thermodynamic observables computed from the partition function `Z = sum_x exp(-E(x)/T)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalObservables {
    pub temperature: f64,
    pub ln_z: f64,
    pub free_energy: f64,
    pub mean_energy: f64,
    pub heat_capacity: f64,
    pub entropy: f64,
}

/// Sparse Ising / Pauli-Z Hamiltonian over `num_spins` binary/spin degrees of freedom.
#[derive(Debug, Clone)]
pub struct IsingHamiltonian {
    num_spins: usize,
    fields: Vec<f64>,
    couplings: Vec<(usize, usize, f64)>,
    neighbors: Vec<Vec<(usize, f64)>>,
    offset: f64,
}

impl IsingHamiltonian {
    /// Creates an empty Hamiltonian with `num_spins` spins (all fields/couplings zero).
    pub fn new(num_spins: usize) -> Result<Self, PhysicsError> {
        if num_spins == 0 {
            return Err(PhysicsError::InvalidInput(
                "Hamiltonian must have at least 1 spin/qubit".into(),
            ));
        }
        Ok(Self {
            num_spins,
            fields: vec![0.0; num_spins],
            couplings: Vec::new(),
            neighbors: vec![Vec::new(); num_spins],
            offset: 0.0,
        })
    }

    pub fn num_spins(&self) -> usize {
        self.num_spins
    }

    pub fn fields(&self) -> &[f64] {
        &self.fields
    }

    pub fn couplings(&self) -> &[(usize, usize, f64)] {
        &self.couplings
    }

    pub fn offset(&self) -> f64 {
        self.offset
    }

    /// Adds a constant energy shift `c`.
    pub fn add_offset(&mut self, c: f64) -> Result<&mut Self, PhysicsError> {
        if !c.is_finite() {
            return Err(PhysicsError::InvalidInput(format!(
                "Energy offset must be finite, got {c}"
            )));
        }
        self.offset += c;
        Ok(self)
    }

    /// Adds a local longitudinal field term `h * s_i` (quantum: `h * Z_i`).
    pub fn add_field(&mut self, i: usize, h: f64) -> Result<&mut Self, PhysicsError> {
        self.check_index(i)?;
        if !h.is_finite() {
            return Err(PhysicsError::InvalidInput(format!(
                "Local field h[{i}] must be finite, got {h}"
            )));
        }
        self.fields[i] += h;
        Ok(self)
    }

    /// Adds a two-body interaction term `j * s_i * s_k` (quantum: `j * Z_i Z_k`).
    pub fn add_coupling(&mut self, i: usize, k: usize, j: f64) -> Result<&mut Self, PhysicsError> {
        self.check_index(i)?;
        self.check_index(k)?;
        if i == k {
            return Err(PhysicsError::DuplicateQubit { qubit: i });
        }
        if !j.is_finite() {
            return Err(PhysicsError::InvalidInput(format!(
                "Coupling J[{i},{k}] must be finite, got {j}"
            )));
        }
        let (a, b) = if i < k { (i, k) } else { (k, i) };
        if let Some(existing) = self
            .couplings
            .iter_mut()
            .find(|(u, v, _)| *u == a && *v == b)
        {
            existing.2 += j;
            for (nbr, weight) in &mut self.neighbors[a] {
                if *nbr == b {
                    *weight += j;
                }
            }
            for (nbr, weight) in &mut self.neighbors[b] {
                if *nbr == a {
                    *weight += j;
                }
            }
        } else {
            self.couplings.push((a, b, j));
            self.neighbors[a].push((b, j));
            self.neighbors[b].push((a, j));
        }
        Ok(self)
    }

    fn check_index(&self, i: usize) -> Result<(), PhysicsError> {
        if i >= self.num_spins {
            return Err(PhysicsError::QubitOutOfRange {
                qubit: i,
                num_qubits: self.num_spins,
            });
        }
        Ok(())
    }

    /// Builds a MaxCut Hamiltonian:
    /// `H(s) = -0.5 * sum_{(u,v) in E} (1 - s_u * s_v) = 0.5 * sum J_uv s_u s_v - 0.5 * |E|`.
    /// Ground-state energy equals `-max_cut_weight`.
    pub fn maxcut(num_vertices: usize, edges: &[(usize, usize)]) -> Result<Self, PhysicsError> {
        let mut h = Self::new(num_vertices)?;
        for &(u, v) in edges {
            h.add_coupling(u, v, 0.5)?;
            h.add_offset(-0.5)?;
        }
        Ok(h)
    }

    /// 1D ferromagnetic chain (`J < 0` prefers aligned spins, so `add_coupling(i, i+1, -j.abs())`).
    pub fn ferromagnet_1d(n: usize, j_strength: f64) -> Result<Self, PhysicsError> {
        let mut h = Self::new(n)?;
        let j = -j_strength.abs();
        for i in 0..n.saturating_sub(1) {
            h.add_coupling(i, i + 1, j)?;
        }
        Ok(h)
    }

    /// 1D antiferromagnetic ring (`J > 0` prefers alternating spins; odd rings are frustrated!).
    pub fn antiferromagnet_ring(n: usize, j_strength: f64) -> Result<Self, PhysicsError> {
        let mut h = Self::new(n)?;
        let j = j_strength.abs();
        for i in 0..n {
            h.add_coupling(i, (i + 1) % n, j)?;
        }
        Ok(h)
    }

    /// 2D Edwards-Anderson ±1 spin glass on a `rows x cols` open lattice.
    pub fn spin_glass_grid(rows: usize, cols: usize, seed: u64) -> Result<Self, PhysicsError> {
        let n = rows.checked_mul(cols).ok_or_else(|| {
            PhysicsError::InvalidInput("Grid dimensions overflow usize".into())
        })?;
        let mut h = Self::new(n)?;
        let mut rng = Rng::new(seed);
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                if c + 1 < cols {
                    let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
                    h.add_coupling(idx, idx + 1, sign)?;
                }
                if r + 1 < rows {
                    let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
                    h.add_coupling(idx, idx + cols, sign)?;
                }
            }
        }
        Ok(h)
    }

    /// Spin value `s_i in {+1.0, -1.0}` for bit `i` of a packed computational basis index.
    #[inline]
    pub fn bit_to_spin(state: usize, i: usize) -> f64 {
        if (state >> i) & 1 == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Exact Hamiltonian energy `E(x)` for computational basis bitstring `state`.
    pub fn energy_bits(&self, state: usize) -> f64 {
        let mut e = self.offset;
        for (i, &hi) in self.fields.iter().enumerate() {
            if hi != 0.0 {
                e += hi * Self::bit_to_spin(state, i);
            }
        }
        for &(i, k, j) in &self.couplings {
            e += j * Self::bit_to_spin(state, i) * Self::bit_to_spin(state, k);
        }
        e
    }

    /// Exact Hamiltonian energy `E(s)` for explicit spin slice `s_i in {-1, +1}`.
    pub fn energy_spins(&self, spins: &[i8]) -> f64 {
        debug_assert_eq!(spins.len(), self.num_spins);
        let mut e = self.offset;
        for (i, &hi) in self.fields.iter().enumerate() {
            e += hi * (spins[i] as f64);
        }
        for &(i, k, j) in &self.couplings {
            e += j * (spins[i] as f64) * (spins[k] as f64);
        }
        e
    }

    /// Local effective field `l_i = h_i + sum_{k in N(i)} J_{ik} s_k` acting on spin `i`.
    ///
    /// - Single-spin flip energy change: `delta_E = -2 * s_i * l_i`.
    /// - Conditional Gibbs / p-bit probability: `P(s_i = +1 | s_{-i}) = sigmoid(-2 * beta * l_i)`.
    #[inline]
    pub fn local_field(&self, spins: &[i8], i: usize) -> f64 {
        let mut field = self.fields[i];
        for &(nbr, j) in &self.neighbors[i] {
            field += j * (spins[nbr] as f64);
        }
        field
    }

    /// Exact `O(degree)` energy change `E(flip i) - E(current)` when flipping spin `i`.
    #[inline]
    pub fn delta_energy_flip(&self, spins: &[i8], i: usize) -> f64 {
        -2.0 * (spins[i] as f64) * self.local_field(spins, i)
    }

    /// Packs a spin configuration (`+1 -> bit 0`, `-1 -> bit 1`) into a `usize` basis index.
    pub fn spins_to_bits(spins: &[i8]) -> usize {
        let mut bits = 0usize;
        for (i, &s) in spins.iter().enumerate() {
            if s < 0 {
                bits |= 1 << i;
            }
        }
        bits
    }

    /// Unpacks a basis bitstring into spins (`bit 0 -> +1`, `bit 1 -> -1`).
    pub fn bits_to_spins(&self, state: usize) -> Vec<i8> {
        (0..self.num_spins)
            .map(|i| if (state >> i) & 1 == 0 { 1 } else { -1 })
            .collect()
    }

    /// Partitions spins into independent color classes (no two spins in the same block share a coupling).
    /// Enables exact parallel **Block-Gibbs / TSU p-bit** updates (Extropic THRML style).
    pub fn greedy_coloring(&self) -> Vec<Vec<usize>> {
        let mut colors: Vec<Option<usize>> = vec![None; self.num_spins];
        let mut num_colors = 0usize;

        for v in 0..self.num_spins {
            let mut used = vec![false; num_colors + 1];
            for &(nbr, j) in &self.neighbors[v] {
                if j != 0.0 {
                    if let Some(c) = colors[nbr] {
                        used[c] = true;
                    }
                }
            }
            let color = used.iter().position(|&u| !u).unwrap();
            colors[v] = Some(color);
            if color == num_colors {
                num_colors += 1;
            }
        }

        let mut blocks = vec![Vec::new(); num_colors];
        for (v, c) in colors.into_iter().enumerate() {
            blocks[c.unwrap()].push(v);
        }
        blocks
    }

    /// Evaluates the exact ground-state energy and all degenerate ground bitstrings (for `num_spins <= 20`).
    pub fn exact_ground_state(&self) -> Result<(f64, Vec<usize>), PhysicsError> {
        if self.num_spins > 20 {
            return Err(PhysicsError::InvalidInput(format!(
                "Exact enumeration supports up to 20 spins, got {}",
                self.num_spins
            )));
        }
        let dim = 1usize << self.num_spins;
        let mut min_e = f64::INFINITY;
        let mut ground_states = Vec::new();
        for x in 0..dim {
            let e = self.energy_bits(x);
            if e < min_e - 1e-12 {
                min_e = e;
                ground_states.clear();
                ground_states.push(x);
            } else if (e - min_e).abs() <= 1e-12 {
                ground_states.push(x);
            }
        }
        Ok((min_e, ground_states))
    }

    /// Computes the exact equilibrium Boltzmann distribution `P(x) = exp(-E(x)/T) / Z`
    /// using log-sum-exp numerical stability (for `num_spins <= 20`).
    pub fn exact_boltzmann_distribution(&self, temp: f64) -> Result<Vec<f64>, PhysicsError> {
        if !temp.is_finite() || temp <= 0.0 {
            return Err(PhysicsError::InvalidTemperature { temp });
        }
        if self.num_spins > 20 {
            return Err(PhysicsError::InvalidInput(format!(
                "Exact Boltzmann distribution supports up to 20 spins, got {}",
                self.num_spins
            )));
        }
        let dim = 1usize << self.num_spins;
        let beta = 1.0 / temp;
        let mut log_weights = Vec::with_capacity(dim);
        let mut max_lw = f64::NEG_INFINITY;
        for x in 0..dim {
            let lw = -beta * self.energy_bits(x);
            if lw > max_lw {
                max_lw = lw;
            }
            log_weights.push(lw);
        }
        let z_shifted: f64 = log_weights.iter().map(|&lw| (lw - max_lw).exp()).sum();
        let probs = log_weights
            .into_iter()
            .map(|lw| (lw - max_lw).exp() / z_shifted)
            .collect();
        Ok(probs)
    }

    /// Computes exact canonical ensemble thermodynamic observables at temperature `T` (`k_B = 1`).
    pub fn exact_thermal_observables(&self, temp: f64) -> Result<ThermalObservables, PhysicsError> {
        let probs = self.exact_boltzmann_distribution(temp)?;
        let beta = 1.0 / temp;
        let dim = probs.len();

        let mut max_lw = f64::NEG_INFINITY;
        let mut energies = Vec::with_capacity(dim);
        for x in 0..dim {
            let e = self.energy_bits(x);
            energies.push(e);
            let lw = -beta * e;
            if lw > max_lw {
                max_lw = lw;
            }
        }
        let z_shifted: f64 = energies
            .iter()
            .map(|&e| (-beta * e - max_lw).exp())
            .sum();
        let ln_z = max_lw + z_shifted.ln();
        let free_energy = -temp * ln_z;

        let mean_energy: f64 = probs
            .iter()
            .zip(&energies)
            .map(|(&p, &e)| p * e)
            .sum();
        let mean_e2: f64 = probs
            .iter()
            .zip(&energies)
            .map(|(&p, &e)| p * e * e)
            .sum();
        let var_e = (mean_e2 - mean_energy * mean_energy).max(0.0);
        let heat_capacity = var_e / (temp * temp);
        let entropy = -probs
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| p * p.ln())
            .sum::<f64>();

        Ok(ThermalObservables {
            temperature: temp,
            ln_z,
            free_energy,
            mean_energy,
            heat_capacity,
            entropy,
        })
    }
}

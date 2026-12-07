//! Physics-based Quantum & Thermal Storage and Search (`qstore`):
//!
//! 1. **`QramStore`** — Persisted key-value record store queried via **QRAM + BBHT Grover Search**
//!    (handles unknown match counts `M = 0, 1, 2, ...` in `O(sqrt(N/M))` oracle queries).
//! 2. **`QuantumVectorStore`** — Amplitude-encodes `d`-dim vectors into `ceil(log2(d))` qubits and
//!    ranks similarity using the exact physical **Quantum SWAP Test** (`H -> CSWAP -> H -> Measure`).
//! 3. **`HopfieldThermalMemory`** — Stores binary patterns as Hebbian Ising couplings (`J_ij`) and
//!    recalls clean memories from corrupted/noisy queries via thermal Boltzmann relaxation.

use std::fs;
use std::path::Path;

use crate::error::PhysicsError;

#[cfg(feature = "thermal")]
use crate::hamiltonian::IsingHamiltonian;
#[cfg(feature = "quantum")]
use crate::math::{Complex64, Rng};

#[cfg(feature = "quantum")]
use crate::quantum::{Statevector, grover_search};

#[cfg(feature = "thermal")]
use crate::thermal::{AnnealingConfig, simulated_annealing};

/// A stored key-value record inside a `QramStore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub id: usize,
    pub key: String,
    pub value: String,
}

/// Telemetry & retrieved records from a QRAM + BBHT Grover search.
#[derive(Debug, Clone)]
pub struct QuantumSearchResult {
    pub address_qubits: usize,
    pub qram_capacity: usize,
    pub stored_records: usize,
    pub matched_records: Vec<Record>,
    pub quantum_oracle_queries: usize,
    pub classical_linear_scans: usize,
    pub peak_amplitude_prob: f64,
}

/// Key-value database backed by an addressable `2^n` QRAM space with on-disk persistence.
#[derive(Debug, Clone, Default)]
pub struct QramStore {
    records: Vec<Record>,
}

impl QramStore {
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
        }
    }

    /// Loads a tab-separated `.qdb` store file from disk (creates empty store if file does not exist).
    pub fn load_or_new<P: AsRef<Path>>(path: P) -> Result<Self, PhysicsError> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(Self::new());
        }
        let content = fs::read_to_string(path)
            .map_err(|e| PhysicsError::InvalidInput(format!("Failed to read store: {e}")))?;
        let mut store = Self::new();
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = line.split_once('\t') {
                store.put(k, v);
            }
        }
        Ok(store)
    }

    /// Saves the store to disk cleanly (escaping tabs/newlines).
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), PhysicsError> {
        let mut out = String::from("# qtherm QramStore v1 (key\\tvalue)\n");
        for r in &self.records {
            let k = r.key.replace(['\t', '\n', '\r'], " ");
            let v = r.value.replace(['\t', '\n', '\r'], " ");
            out.push_str(&format!("{k}\t{v}\n"));
        }
        fs::write(path, out)
            .map_err(|e| PhysicsError::InvalidInput(format!("Failed to save store: {e}")))
    }

    /// Inserts or updates a key-value record, returning its QRAM address `id`.
    pub fn put(&mut self, key: impl Into<String>, value: impl Into<String>) -> usize {
        let key = key.into();
        let value = value.into();
        if let Some(existing) = self.records.iter_mut().find(|r| r.key == key) {
            existing.value = value;
            return existing.id;
        }
        let id = self.records.len();
        self.records.push(Record { id, key, value });
        id
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Number of address qubits `n = max(2, ceil(log2(len)))` needed for QRAM superposition indexing.
    pub fn address_qubits(&self) -> usize {
        let cap = self.records.len().max(4).next_power_of_two();
        cap.trailing_zeros() as usize
    }

    /// Searches stored records using **BBHT (Boyer-Brassard-Høyer-Tapp) Unknown-Count Grover Search**
    /// over the QRAM address register!
    ///
    /// - Does **not** require knowing the number of matching records `M` in advance.
    /// - Iteratively discovers all matching records by excluding already-found addresses from the oracle.
    /// - Cleanly returns `matched_records = []` when no record satisfies `predicate`.
    #[cfg(feature = "quantum")]
    pub fn search_grover<F>(
        &self,
        predicate: F,
        shots_per_stage: usize,
        seed: u64,
    ) -> Result<QuantumSearchResult, PhysicsError>
    where
        F: Fn(&Record) -> bool,
    {
        let n_qubits = self.address_qubits();
        let cap = 1usize << n_qubits;
        let mut rng = Rng::new(seed);
        let mut found_ids: Vec<usize> = Vec::new();
        let mut total_oracle_queries = 0usize;
        let mut best_prob = 0.0f64;

        // BBHT search loop: find every matching address without knowing M beforehand
        let max_bbht_rounds = ((cap as f64).sqrt().ceil() as usize * 3).max(6);
        loop {
            let mut found_new = None;
            let mut m_limit: f64 = 1.0;
            let lambda = 6.0 / 5.0; // optimal BBHT exponential schedule factor
            let mut stage_queries = 0usize;

            while stage_queries < max_bbht_rounds {
                let upper = (m_limit.floor() as usize).max(1);
                let iters = 1 + rng.gen_range(upper);
                stage_queries += iters;
                total_oracle_queries += iters;

                let oracle_matches = |addr: usize| -> bool {
                    if found_ids.contains(&addr) {
                        return false;
                    }
                    self.records.get(addr).is_some_and(&predicate)
                };

                // Run Grover amplitude amplification for `iters` iterations
                let attempt = grover_search(
                    n_qubits,
                    oracle_matches,
                    Some(iters),
                    shots_per_stage.max(1),
                    rng.next_u64(),
                );

                match attempt {
                    Ok(res) => {
                        if res.success_probability > best_prob {
                            best_prob = res.success_probability;
                        }
                        // Inspect sampled addresses for a verified match
                        let mut hit = None;
                        if oracle_matches(res.best_candidate) {
                            hit = Some(res.best_candidate);
                        } else {
                            for (&cand, _) in &res.shots.counts {
                                if oracle_matches(cand) {
                                    hit = Some(cand);
                                    break;
                                }
                            }
                        }
                        if let Some(addr) = hit {
                            found_new = Some(addr);
                            break;
                        }
                        m_limit = (m_limit * lambda).min((cap as f64).sqrt());
                    }
                    Err(_) => {
                        // Oracle matched 0 remaining records — all matches have been retrieved!
                        break;
                    }
                }
            }

            match found_new {
                Some(addr) => found_ids.push(addr),
                None => break,
            }
        }

        found_ids.sort_unstable();
        let matched_records: Vec<Record> = found_ids
            .into_iter()
            .filter_map(|id| self.records.get(id).cloned())
            .collect();

        Ok(QuantumSearchResult {
            address_qubits: n_qubits,
            qram_capacity: cap,
            stored_records: self.records.len(),
            matched_records,
            quantum_oracle_queries: total_oracle_queries,
            classical_linear_scans: self.records.len(),
            peak_amplitude_prob: best_prob,
        })
    }

    /// Convenience substring search over record keys & values using BBHT Grover search.
    #[cfg(feature = "quantum")]
    pub fn search_text(
        &self,
        query: &str,
        shots: usize,
        seed: u64,
    ) -> Result<QuantumSearchResult, PhysicsError> {
        let q = query.to_ascii_lowercase();
        self.search_grover(
            |r| {
                r.key.to_ascii_lowercase().contains(&q)
                    || r.value.to_ascii_lowercase().contains(&q)
            },
            shots,
            seed,
        )
    }
}

/// Amplitude-encoded quantum vector entry (`d`-dim vector compressed into `ceil(log2(d))` qubits).
#[cfg(feature = "quantum")]
#[derive(Debug, Clone)]
pub struct QuantumVectorEntry {
    pub label: String,
    pub raw_vector: Vec<f64>,
    pub encoded_state: Statevector,
}

/// Similarity match returned by the physical Quantum SWAP Test.
#[cfg(feature = "quantum")]
#[derive(Debug, Clone)]
pub struct VectorMatch {
    pub label: String,
    pub swap_test_p0: f64,
    pub estimated_fidelity_sq: f64,
    pub exact_cosine_sq: f64,
}

/// **Quantum Vector Store** using logarithmic-qubit Amplitude Encoding + physical **Quantum SWAP Test**.
#[cfg(feature = "quantum")]
#[derive(Debug, Clone)]
pub struct QuantumVectorStore {
    pub feature_qubits: usize,
    pub entries: Vec<QuantumVectorEntry>,
}

#[cfg(feature = "quantum")]
impl QuantumVectorStore {
    pub fn new(feature_qubits: usize) -> Result<Self, PhysicsError> {
        if feature_qubits == 0 || feature_qubits > 5 {
            return Err(PhysicsError::InvalidInput(format!(
                "QuantumVectorStore supports 1..=5 feature qubits (up to 32-dim vectors, 11-qubit SWAP test), got {feature_qubits}"
            )));
        }
        Ok(Self {
            feature_qubits,
            entries: Vec::new(),
        })
    }

    /// Amplitude-encodes a real vector `v` into a normalized `feature_qubits`-qubit `Statevector`.
    pub fn amplitude_encode(&self, v: &[f64]) -> Result<Statevector, PhysicsError> {
        let dim = 1usize << self.feature_qubits;
        if v.is_empty() || v.len() > dim {
            return Err(PhysicsError::InvalidInput(format!(
                "Vector length {} must be in 1..={dim}",
                v.len()
            )));
        }
        let norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        if norm_sq <= 1e-18 || !norm_sq.is_finite() {
            return Err(PhysicsError::InvalidInput(
                "Cannot amplitude-encode zero or non-finite vector".into(),
            ));
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        let mut amps = vec![Complex64::ZERO; dim];
        for (i, &x) in v.iter().enumerate() {
            amps[i] = Complex64::new(x * inv_norm, 0.0);
        }
        Statevector::from_amplitudes(amps, 1e-9)
    }

    /// Inserts a labeled vector into the quantum vector store.
    pub fn insert(&mut self, label: impl Into<String>, vector: Vec<f64>) -> Result<(), PhysicsError> {
        let encoded_state = self.amplitude_encode(&vector)?;
        self.entries.push(QuantumVectorEntry {
            label: label.into(),
            raw_vector: vector,
            encoded_state,
        });
        Ok(())
    }

    /// Runs the **exact physical Quantum SWAP Test circuit**:
    /// - Register layout: `q[0]` = ancilla, `q[1..=k]` = `|psi>`, `q[k+1..=2k]` = `|phi>`
    /// - Circuit: `H(0)` → `CSWAP(0, 1+i, 1+k+i)` for `i in 0..k` → `H(0)` → sample `q[0]`!
    /// - Exact physics: `P(q[0] == 0) = (1 + |<psi|phi>|^2) / 2`!
    pub fn physical_swap_test(
        psi: &Statevector,
        phi: &Statevector,
        shots: usize,
        seed: u64,
    ) -> Result<(f64, f64), PhysicsError> {
        let k = psi.num_qubits();
        if phi.num_qubits() != k {
            return Err(PhysicsError::InvalidInput(
                "SWAP test requires equal-dimension states".into(),
            ));
        }
        let total_q = 1 + 2 * k;
        let dim_k = 1usize << k;
        let total_dim = 1usize << total_q;

        // Build product state |0>_anc ⊗ |psi> ⊗ |phi>
        let mut amps = vec![Complex64::ZERO; total_dim];
        let a_psi = psi.amplitudes();
        let a_phi = phi.amplitudes();
        for i in 0..dim_k {
            for j in 0..dim_k {
                let idx = (i << 1) | (j << (1 + k)); // ancilla bit 0 is 0
                amps[idx] = a_psi[i] * a_phi[j];
            }
        }
        let mut sv = Statevector::from_amplitudes(amps, 1e-9)?;

        // 1. Hadamard on ancilla q[0]
        sv.h(0)?;

        // 2. Controlled-SWAP between |psi> and |phi> registers conditioned on ancilla q[0] == 1
        let mut cur = sv.amplitudes().to_vec();
        let mask_k = dim_k - 1;
        for idx in 0..total_dim {
            if (idx & 1) == 1 {
                let reg_a = (idx >> 1) & mask_k;
                let reg_b = (idx >> (1 + k)) & mask_k;
                if reg_a < reg_b {
                    let swapped = 1 | (reg_b << 1) | (reg_a << (1 + k));
                    cur.swap(idx, swapped);
                }
            }
        }
        sv = Statevector::from_amplitudes(cur, 1e-9)?;

        // 3. Hadamard on ancilla q[0]
        sv.h(0)?;

        // 4. Sample Born-rule shots on ancilla q[0]
        let hist = sv.sample_shots(shots.max(1), seed);
        let mut count_zero = 0usize;
        for (&basis, &c) in &hist.counts {
            if (basis & 1) == 0 {
                count_zero += c;
            }
        }
        let p0 = count_zero as f64 / shots.max(1) as f64;
        let est_fid_sq = (2.0 * p0 - 1.0).clamp(0.0, 1.0);
        Ok((p0, est_fid_sq))
    }

    /// Searches stored amplitude-encoded vectors via physical SWAP Test and ranks by similarity!
    pub fn search_similar(
        &self,
        query: &[f64],
        shots: usize,
        seed: u64,
    ) -> Result<Vec<VectorMatch>, PhysicsError> {
        let q_state = self.amplitude_encode(query)?;
        let mut results = Vec::with_capacity(self.entries.len());

        for (idx, entry) in self.entries.iter().enumerate() {
            let (p0, est) = Self::physical_swap_test(
                &q_state,
                &entry.encoded_state,
                shots,
                seed.wrapping_add(idx as u64 * 97),
            )?;
            let exact = q_state.fidelity(&entry.encoded_state)?;
            results.push(VectorMatch {
                label: entry.label.clone(),
                swap_test_p0: p0,
                estimated_fidelity_sq: est,
                exact_cosine_sq: exact,
            });
        }

        results.sort_by(|a, b| {
            b.estimated_fidelity_sq
                .partial_cmp(&a.estimated_fidelity_sq)
                .unwrap()
        });
        Ok(results)
    }
}

/// **Thermal Hopfield Associative Memory**:
/// Stores binary patterns as Hebbian Ising couplings (`J_ij = -(1/N) sum_mu xi_i^mu xi_j^mu`)
/// and recalls clean stored patterns from corrupted/noisy queries via thermal energy minimization!
#[cfg(feature = "thermal")]
#[derive(Debug, Clone)]
pub struct HopfieldThermalMemory {
    pub num_bits: usize,
    pub patterns: Vec<(String, Vec<i8>)>,
    pub hamiltonian: IsingHamiltonian,
}

#[cfg(feature = "thermal")]
impl HopfieldThermalMemory {
    pub fn from_patterns(patterns: Vec<(String, Vec<i8>)>) -> Result<Self, PhysicsError> {
        if patterns.is_empty() {
            return Err(PhysicsError::InvalidInput(
                "Hopfield memory requires at least 1 pattern".into(),
            ));
        }
        let n = patterns[0].1.len();
        let mut h = IsingHamiltonian::new(n)?;
        let inv_n = 1.0 / (n as f64);

        // Exact Hebbian learning rule: J_ij = -(1/N) * sum_mu s_i^mu * s_j^mu
        for i in 0..n {
            for j in (i + 1)..n {
                let mut sum = 0.0;
                for (_, pat) in &patterns {
                    if pat.len() != n {
                        return Err(PhysicsError::InvalidInput(
                            "All Hopfield patterns must have equal length".into(),
                        ));
                    }
                    sum += (pat[i] as f64) * (pat[j] as f64);
                }
                let coupling = -inv_n * sum;
                if coupling.abs() > 1e-12 {
                    h.add_coupling(i, j, coupling)?;
                }
            }
        }
        Ok(Self {
            num_bits: n,
            patterns,
            hamiltonian: h,
        })
    }

    /// Recalls the closest stored pattern to a noisy/corrupted `query` spin vector by adding a
    /// gentle pinning field toward `query` and thermally relaxing on the Ising energy landscape!
    pub fn recall(
        &self,
        corrupted_query: &[i8],
        seed: u64,
    ) -> Result<(String, Vec<i8>, usize), PhysicsError> {
        if corrupted_query.len() != self.num_bits {
            return Err(PhysicsError::InvalidInput(format!(
                "Query length {} != memory size {}",
                corrupted_query.len(),
                self.num_bits
            )));
        }
        // Build query-biased associative Hamiltonian: H_recall = H_hebbian - h_pin * sum_i q_i s_i
        let mut h_query = self.hamiltonian.clone();
        let pin = 0.35;
        for (i, &qi) in corrupted_query.iter().enumerate() {
            h_query.add_field(i, -pin * (qi as f64))?;
        }

        let res = simulated_annealing(
            &h_query,
            &AnnealingConfig {
                t_start: 1.5,
                t_end: 0.02,
                sweeps: 300,
                reads: 8,
                seed,
            },
        )?;

        // Match relaxed spin vector against stored memories (checking sign/overlap)
        let mut best_label = String::from("<unknown>");
        let mut best_hamming = usize::MAX;
        for (label, pat) in &self.patterns {
            let hamming: usize = pat
                .iter()
                .zip(&res.best_spins)
                .filter(|(a, b)| a != b)
                .count();
            if hamming < best_hamming {
                best_hamming = hamming;
                best_label = label.clone();
            }
        }
        Ok((best_label, res.best_spins, best_hamming))
    }
}

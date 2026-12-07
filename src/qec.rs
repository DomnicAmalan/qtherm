//! Quantum Error Correction (QEC):
//! - Exact statevector 3-qubit repetition code (encoding, syndrome circuit, recovery)
//! - Google Willow-style **Rotated Planar Surface Code** (`d = 3, 5, 7, ...`)
//!   with CSS stabilizer invariant verification, syndrome-extraction `Circuit` compiler,
//!   exact Minimum-Weight Perfect Matching (MWPM) decoder, and below-threshold `Lambda` scaling.

use std::collections::VecDeque;

use crate::compiler::{Circuit, Op};
use crate::error::PhysicsError;
use crate::math::Rng;

#[cfg(feature = "quantum")]
use crate::quantum::Statevector;

/// Exact CSS stabilizer plaquette on a rotated surface code lattice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stabilizer {
    pub index: usize,
    pub row: isize,
    pub col: isize,
    pub data_qubits: Vec<usize>,
}

/// Exact decoding graph where nodes `0..num_stabs` are stabilizers, node `boundary_node`
/// is the virtual open boundary, and every edge is labeled with the exact physical data qubit `q`.
#[derive(Debug, Clone)]
struct DecodingGraph {
    num_stabs: usize,
    boundary_node: usize,
    /// `adj[u]` holds `(neighbor_node, data_qubit_index)`
    adj: Vec<Vec<(usize, usize)>>,
}

impl DecodingGraph {
    fn from_stabilizers(num_data: usize, stabs: &[Stabilizer]) -> Self {
        let num_stabs = stabs.len();
        let boundary_node = num_stabs;
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); num_data];
        for (s_idx, stab) in stabs.iter().enumerate() {
            for &q in &stab.data_qubits {
                incident[q].push(s_idx);
            }
        }

        let mut adj = vec![Vec::new(); num_stabs + 1];
        for (q, stabs_for_q) in incident.into_iter().enumerate() {
            match stabs_for_q.as_slice() {
                [a, b] => {
                    adj[*a].push((*b, q));
                    adj[*b].push((*a, q));
                }
                [a] => {
                    adj[*a].push((boundary_node, q));
                    adj[boundary_node].push((*a, q));
                }
                _ => {}
            }
        }

        Self {
            num_stabs,
            boundary_node,
            adj,
        }
    }

    /// Shortest path of physical data qubits from `src` to `dst` in the decoding graph.
    fn shortest_qubit_chain(&self, src: usize, dst: usize) -> Vec<usize> {
        if src == dst {
            return Vec::new();
        }
        let n = self.num_stabs + 1;
        let mut prev: Vec<Option<(usize, usize)>> = vec![None; n];
        let mut visited = vec![false; n];
        let mut q = VecDeque::new();
        visited[src] = true;
        q.push_back(src);

        while let Some(u) = q.pop_front() {
            if u == dst {
                let mut chain = Vec::new();
                let mut cur = dst;
                while let Some((p, qubit)) = prev[cur] {
                    chain.push(qubit);
                    cur = p;
                }
                return chain;
            }
            for &(v, qubit) in &self.adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    prev[v] = Some((u, qubit));
                    q.push_back(v);
                }
            }
        }
        Vec::new()
    }

    /// Runs exact Minimum-Weight Perfect Matching (MWPM) via bitmask DP for `k <= 16` defects
    /// (with greedy minimum-weight fallback for very high noise `k > 16`).
    fn decode(&self, num_data: usize, defects: &[usize]) -> Vec<bool> {
        let mut correction = vec![false; num_data];
        let k = defects.len();
        if k == 0 {
            return correction;
        }

        // Precompute exact shortest data-qubit paths between all defect pairs and to boundary
        let mut b_paths: Vec<Vec<usize>> = Vec::with_capacity(k);
        for &d in defects {
            b_paths.push(self.shortest_qubit_chain(d, self.boundary_node));
        }

        let mut pair_paths: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new(); k]; k];
        for i in 0..k {
            for j in (i + 1)..k {
                let path = self.shortest_qubit_chain(defects[i], defects[j]);
                pair_paths[i][j] = path.clone();
                pair_paths[j][i] = path;
            }
        }

        if k <= 16 {
            let states = 1usize << k;
            let mut dp = vec![usize::MAX / 4; states];
            // choice[mask] = None => match lowest bit to boundary; Some(j) => match lowest bit to j
            let mut choice: Vec<Option<usize>> = vec![None; states];
            dp[0] = 0;

            for mask in 1..states {
                let i = mask.trailing_zeros() as usize;
                let rest = mask ^ (1usize << i);

                // Option 1: match defect i to nearest open boundary
                let mut best = b_paths[i].len() + dp[rest];
                let mut best_choice = None;

                // Option 2: match defect i with another defect j in mask
                let mut sub = rest;
                while sub != 0 {
                    let j = sub.trailing_zeros() as usize;
                    sub ^= 1usize << j;
                    let cost = pair_paths[i][j].len() + dp[rest ^ (1usize << j)];
                    if cost < best {
                        best = cost;
                        best_choice = Some(j);
                    }
                }

                dp[mask] = best;
                choice[mask] = best_choice;
            }

            // Reconstruct optimal matching and XOR physical correction chains
            let mut mask = states - 1;
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                mask ^= 1usize << i;
                match choice[mask | (1usize << i)] {
                    None => {
                        for &q in &b_paths[i] {
                            correction[q] = !correction[q];
                        }
                    }
                    Some(j) => {
                        mask ^= 1usize << j;
                        for &q in &pair_paths[i][j] {
                            correction[q] = !correction[q];
                        }
                    }
                }
            }
        } else {
            // Greedy minimum-weight matching fallback for large defect counts
            let mut active = vec![true; k];
            let mut remaining = k;
            while remaining > 0 {
                let mut best_cost = usize::MAX;
                let mut best_move: (usize, Option<usize>) = (0, None);
                for i in 0..k {
                    if !active[i] {
                        continue;
                    }
                    if b_paths[i].len() < best_cost {
                        best_cost = b_paths[i].len();
                        best_move = (i, None);
                    }
                    for j in (i + 1)..k {
                        if active[j] && pair_paths[i][j].len() < best_cost {
                            best_cost = pair_paths[i][j].len();
                            best_move = (i, Some(j));
                        }
                    }
                }
                let (i, partner) = best_move;
                active[i] = false;
                remaining -= 1;
                match partner {
                    None => {
                        for &q in &b_paths[i] {
                            correction[q] = !correction[q];
                        }
                    }
                    Some(j) => {
                        active[j] = false;
                        remaining -= 1;
                        for &q in &pair_paths[i][j] {
                            correction[q] = !correction[q];
                        }
                    }
                }
            }
        }

        correction
    }
}

/// Rotated planar surface code of odd distance `d >= 3` (Google Willow architecture: `d = 3, 5, 7`).
///
/// Encodes `1` logical qubit in `d^2` data qubits + `d^2 - 1` ancilla stabilizer qubits.
#[derive(Debug, Clone)]
pub struct RotatedSurfaceCode {
    pub distance: usize,
    pub num_data_qubits: usize,
    pub z_stabilizers: Vec<Stabilizer>,
    pub x_stabilizers: Vec<Stabilizer>,
    pub logical_x: Vec<usize>,
    pub logical_z: Vec<usize>,
    z_graph: DecodingGraph,
    x_graph: DecodingGraph,
}

impl RotatedSurfaceCode {
    /// Constructs a rotated distance-`d` surface code (`d` odd, `d >= 3`).
    pub fn new(distance: usize) -> Result<Self, PhysicsError> {
        if distance < 3 || distance % 2 == 0 {
            return Err(PhysicsError::InvalidInput(format!(
                "Rotated surface code distance must be an odd integer >= 3, got {distance}"
            )));
        }
        let d = distance as isize;
        let num_data = distance * distance;
        let idx = |r: isize, c: isize| -> usize { (r as usize) * distance + (c as usize) };

        let mut z_stabs = Vec::new();
        let mut x_stabs = Vec::new();

        for pr in -1..d {
            for pc in -1..d {
                let mut qs = Vec::with_capacity(4);
                for (dr, dc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let r = pr + dr;
                    let c = pc + dc;
                    if r >= 0 && r < d && c >= 0 && c < d {
                        qs.push(idx(r, c));
                    }
                }
                if qs.len() == 4 {
                    if (pr + pc).rem_euclid(2) == 0 {
                        z_stabs.push(Stabilizer {
                            index: z_stabs.len(),
                            row: pr,
                            col: pc,
                            data_qubits: qs,
                        });
                    } else {
                        x_stabs.push(Stabilizer {
                            index: x_stabs.len(),
                            row: pr,
                            col: pc,
                            data_qubits: qs,
                        });
                    }
                } else if qs.len() == 2 {
                    // Top/bottom weight-2 Z boundaries where (pr + pc) is even
                    let is_tb = (pr == -1 || pr == d - 1) && (pc >= 0 && pc < d - 1);
                    // Left/right weight-2 X boundaries where (pr + pc) is odd
                    let is_lr = (pc == -1 || pc == d - 1) && (pr >= 0 && pr < d - 1);

                    if is_tb && (pr + pc).rem_euclid(2) == 0 {
                        z_stabs.push(Stabilizer {
                            index: z_stabs.len(),
                            row: pr,
                            col: pc,
                            data_qubits: qs,
                        });
                    } else if is_lr && (pr + pc).rem_euclid(2) == 1 {
                        x_stabs.push(Stabilizer {
                            index: x_stabs.len(),
                            row: pr,
                            col: pc,
                            data_qubits: qs,
                        });
                    }
                }
            }
        }

        // Logical X: horizontal chain across row 0 (commutes with all Z stabilizers)
        let logical_x: Vec<usize> = (0..distance).map(|c| c).collect();
        // Logical Z: vertical chain down col 0 (commutes with all X stabilizers, anticommutes with X_L)
        let logical_z: Vec<usize> = (0..distance).map(|r| r * distance).collect();

        let z_graph = DecodingGraph::from_stabilizers(num_data, &z_stabs);
        let x_graph = DecodingGraph::from_stabilizers(num_data, &x_stabs);

        let code = Self {
            distance,
            num_data_qubits: num_data,
            z_stabilizers: z_stabs,
            x_stabilizers: x_stabs,
            logical_x,
            logical_z,
            z_graph,
            x_graph,
        };
        code.verify_css_invariants()?;
        Ok(code)
    }

    /// Verifies exact CSS quantum error-correcting code algebra:
    /// 1. `n_data - |S_Z| - |S_X| == 1` (encodes exactly 1 logical qubit)
    /// 2. Every Z-stabilizer commutes with every X-stabilizer (even overlap)
    /// 3. `X_L` commutes with all Z-stabilizers; `Z_L` commutes with all X-stabilizers
    /// 4. `X_L` and `Z_L` anticommute (odd overlap)
    pub fn verify_css_invariants(&self) -> Result<(), PhysicsError> {
        let total_stabs = self.z_stabilizers.len() + self.x_stabilizers.len();
        if self.num_data_qubits != total_stabs + 1 {
            return Err(PhysicsError::InvalidInput(format!(
                "Surface code invariant broken: {} data qubits != {} stabilizers + 1",
                self.num_data_qubits, total_stabs
            )));
        }

        let overlap = |a: &[usize], b: &[usize]| -> usize {
            a.iter().filter(|q| b.contains(q)).count()
        };

        for zs in &self.z_stabilizers {
            for xs in &self.x_stabilizers {
                if overlap(&zs.data_qubits, &xs.data_qubits) % 2 != 0 {
                    return Err(PhysicsError::InvalidInput(format!(
                        "CSS commutation broken between Z-stab {} and X-stab {}",
                        zs.index, xs.index
                    )));
                }
            }
            if overlap(&zs.data_qubits, &self.logical_x) % 2 != 0 {
                return Err(PhysicsError::InvalidInput(format!(
                    "Logical X anticommutes with Z-stabilizer {}",
                    zs.index
                )));
            }
        }

        for xs in &self.x_stabilizers {
            if overlap(&xs.data_qubits, &self.logical_z) % 2 != 0 {
                return Err(PhysicsError::InvalidInput(format!(
                    "Logical Z anticommutes with X-stabilizer {}",
                    xs.index
                )));
            }
        }

        if overlap(&self.logical_x, &self.logical_z) % 2 != 1 {
            return Err(PhysicsError::InvalidInput(
                "Logical X and Logical Z must anticommute (odd overlap)".into(),
            ));
        }
        Ok(())
    }

    /// Compiles one full round of Z- and X-stabilizer syndrome extraction into `Circuit` IR
    /// (`d^2` data qubits followed by `d^2 - 1` ancilla qubits).
    pub fn syndrome_extraction_circuit(&self) -> Result<Circuit, PhysicsError> {
        let total_qubits = self.num_data_qubits + self.z_stabilizers.len() + self.x_stabilizers.len();
        let mut c = Circuit::new(total_qubits)?;

        // Z-stabilizer parity checks: CNOT(data -> ancilla)
        for (i, zs) in self.z_stabilizers.iter().enumerate() {
            let anc = self.num_data_qubits + i;
            for &dq in &zs.data_qubits {
                c.push(Op::Cnot(dq, anc))?;
            }
        }

        // X-stabilizer parity checks: H(anc) -> CNOT(anc -> data) -> H(anc)
        let x_offset = self.num_data_qubits + self.z_stabilizers.len();
        for (i, xs) in self.x_stabilizers.iter().enumerate() {
            let anc = x_offset + i;
            c.push(Op::H(anc))?;
            for &dq in &xs.data_qubits {
                c.push(Op::Cnot(anc, dq))?;
            }
            c.push(Op::H(anc))?;
        }

        Ok(c)
    }

    /// Computes active Z-stabilizer defects triggered by a physical X-error pattern.
    pub fn z_syndrome(&self, x_errors: &[bool]) -> Vec<usize> {
        self.z_stabilizers
            .iter()
            .filter(|s| {
                s.data_qubits
                    .iter()
                    .filter(|&&q| x_errors[q])
                    .count()
                    % 2
                    == 1
            })
            .map(|s| s.index)
            .collect()
    }

    /// Computes active X-stabilizer defects triggered by a physical Z-error pattern.
    pub fn x_syndrome(&self, z_errors: &[bool]) -> Vec<usize> {
        self.x_stabilizers
            .iter()
            .filter(|s| {
                s.data_qubits
                    .iter()
                    .filter(|&&q| z_errors[q])
                    .count()
                    % 2
                    == 1
            })
            .map(|s| s.index)
            .collect()
    }

    /// Decodes a Z-syndrome via MWPM into a physical X-correction pattern.
    pub fn decode_x_errors(&self, z_defects: &[usize]) -> Vec<bool> {
        self.z_graph.decode(self.num_data_qubits, z_defects)
    }

    /// Decodes an X-syndrome via MWPM into a physical Z-correction pattern.
    pub fn decode_z_errors(&self, x_defects: &[usize]) -> Vec<bool> {
        self.x_graph.decode(self.num_data_qubits, x_defects)
    }

    /// Returns `true` if `residual_x` causes a logical X flip (anticommutes with `Z_L`).
    pub fn is_logical_x_error(&self, residual_x: &[bool]) -> bool {
        self.logical_z
            .iter()
            .filter(|&&q| residual_x[q])
            .count()
            % 2
            == 1
    }

    /// Returns `true` if `residual_z` causes a logical Z flip (anticommutes with `X_L`).
    pub fn is_logical_z_error(&self, residual_z: &[bool]) -> bool {
        self.logical_x
            .iter()
            .filter(|&&q| residual_z[q])
            .count()
            % 2
            == 1
    }

    /// Runs `trials` Monte Carlo independent X-error decoding rounds at physical error rate `p_phys`.
    /// Returns `(logical_error_rate, logical_failures)`.
    pub fn simulate_x_memory(&self, p_phys: f64, trials: usize, seed: u64) -> Result<(f64, usize), PhysicsError> {
        if !(0.0..=1.0).contains(&p_phys) || !p_phys.is_finite() {
            return Err(PhysicsError::InvalidInput(format!(
                "Physical error rate p_phys must be in [0, 1], got {p_phys}"
            )));
        }
        let mut rng = Rng::new(seed);
        let mut failures = 0usize;
        let mut x_err = vec![false; self.num_data_qubits];
        let mut residual = vec![false; self.num_data_qubits];

        for _ in 0..trials {
            for e in &mut x_err {
                *e = rng.next_f64() < p_phys;
            }
            let defects = self.z_syndrome(&x_err);
            let corr = self.decode_x_errors(&defects);
            for i in 0..self.num_data_qubits {
                residual[i] = x_err[i] ^ corr[i];
            }
            // Invariant check: MWPM correction must ALWAYS clear the syndrome completely!
            debug_assert!(self.z_syndrome(&residual).is_empty());
            if self.is_logical_x_error(&residual) {
                failures += 1;
            }
        }
        Ok((failures as f64 / trials.max(1) as f64, failures))
    }
}

/// Result of a Willow-style below-threshold scaling scan across surface code distances.
#[derive(Debug, Clone)]
pub struct WillowScalingReport {
    pub p_phys: f64,
    pub trials_per_distance: usize,
    /// `(distance, num_total_qubits, logical_error_rate, logical_failures)`
    pub points: Vec<(usize, usize, f64, usize)>,
    /// Error suppression factors `Lambda = eps(d_i) / eps(d_{i+1})`. `Lambda > 1` => below threshold!
    pub lambdas: Vec<(usize, usize, f64)>,
}

/// Runs Google Willow's flagship below-threshold scaling experiment across odd distances (e.g. `[3, 5, 7]`).
pub fn willow_threshold_scan(
    distances: &[usize],
    p_phys: f64,
    trials: usize,
    seed: u64,
) -> Result<WillowScalingReport, PhysicsError> {
    let mut points = Vec::with_capacity(distances.len());
    for (idx, &d) in distances.iter().enumerate() {
        let code = RotatedSurfaceCode::new(d)?;
        let (rate, fails) = code.simulate_x_memory(p_phys, trials, seed.wrapping_add(idx as u64 * 1009))?;
        let total_qubits = 2 * d * d - 1;
        points.push((d, total_qubits, rate, fails));
    }
    let mut lambdas = Vec::new();
    for w in points.windows(2) {
        let (d1, _, e1, _) = w[0];
        let (d2, _, e2, _) = w[1];
        let lambda = if e2 > 0.0 { e1 / e2 } else { f64::INFINITY };
        lambdas.push((d1, d2, lambda));
    }
    Ok(WillowScalingReport {
        p_phys,
        trials_per_distance: trials,
        points,
        lambdas,
    })
}

/// Exact statevector verification of the 3-qubit bit-flip QEC code on an arbitrary
/// encoded superposition `alpha |0> + beta |1>` (prepared via `RY(theta)`).
///
/// Injects a physical Pauli-X flip on `error_qubit in 0..3`, runs unitary syndrome extraction
/// into ancillas `(3, 4)`, measures the syndrome, applies conditional recovery, and returns
/// the 5-qubit post-recovery statevector (which matches the ideal logical state with fidelity = 1.0!).
#[cfg(feature = "quantum")]
pub fn verify_bit_flip_code_statevector(
    theta: f64,
    error_qubit: Option<usize>,
) -> Result<(Statevector, Statevector, usize), PhysicsError> {
    if let Some(q) = error_qubit {
        if q >= 3 {
            return Err(PhysicsError::QubitOutOfRange {
                qubit: q,
                num_qubits: 3,
            });
        }
    }

    // 1. Ideal encoded logical state on qubits 0,1,2 + |00> ancillas on 3,4
    let mut ideal = Statevector::zero(5)?;
    ideal.ry(0, theta)?.cnot(0, 1)?.cnot(0, 2)?;

    // 2. Actual circuit with physical error injection + stabilizer syndrome extraction
    let mut actual = ideal.clone();
    if let Some(q) = error_qubit {
        actual.x(q)?;
    }
    // Extract Z0 Z1 -> ancilla 3, and Z1 Z2 -> ancilla 4
    actual.cnot(0, 3)?.cnot(1, 3)?;
    actual.cnot(1, 4)?.cnot(2, 4)?;

    // Read deterministic syndrome bits (3, 4) from support of statevector
    let syndrome_sample = actual
        .sample_shots(1, 1)
        .most_frequent()
        .map(|(s, _)| (s >> 3) & 0b11)
        .unwrap_or(0);

    // Apply classical lookup recovery on data qubits + reset ancillas back to |00>
    match syndrome_sample {
        0b01 => {
            actual.x(0)?;
            actual.x(3)?;
        }
        0b11 => {
            actual.x(1)?;
            actual.x(3)?;
            actual.x(4)?;
        }
        0b10 => {
            actual.x(2)?;
            actual.x(4)?;
        }
        _ => {}
    }

    Ok((actual, ideal, syndrome_sample))
}

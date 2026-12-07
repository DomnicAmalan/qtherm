//! Physics-accurate statistical mechanics & thermodynamic sampling:
//! - Single-spin Metropolis-Hastings MCMC with exact detailed-balance verification
//! - Extropic-style Block-Gibbs / CMOS p-bit (TSU) sampling over graph color classes
//! - Simulated Annealing with full per-sweep thermal trace diagnostics
//! - Parallel Tempering (Replica Exchange MCMC) with swap-rate diagnostics

use std::collections::BTreeMap;

use crate::error::PhysicsError;
use crate::hamiltonian::IsingHamiltonian;
use crate::math::{Rng, effective_sample_size, split_rhat};

/// Exact single-spin-flip Metropolis transition probability `T(from -> to)` at temperature `T`.
///
/// Proposes a uniformly random spin `i in 0..N` (probability `1/N`) and accepts with
/// `min(1, exp(-(E(to) - E(from)) / T))`.
pub fn metropolis_transition_prob(
    h: &IsingHamiltonian,
    from: usize,
    to: usize,
    temp: f64,
) -> Result<f64, PhysicsError> {
    if !temp.is_finite() || temp <= 0.0 {
        return Err(PhysicsError::InvalidTemperature { temp });
    }
    let n = h.num_spins();
    let diff = from ^ to;
    if diff == 0 {
        // Stay probability = 1 - sum_{neighbors} T(from -> neighbor)
        let mut leave = 0.0;
        let e_from = h.energy_bits(from);
        for i in 0..n {
            let nbr = from ^ (1usize << i);
            let de = h.energy_bits(nbr) - e_from;
            let acc = if de <= 0.0 { 1.0 } else { (-de / temp).exp() };
            leave += acc / (n as f64);
        }
        return Ok((1.0 - leave).max(0.0));
    }
    if diff.count_ones() != 1 {
        return Ok(0.0);
    }
    let de = h.energy_bits(to) - h.energy_bits(from);
    let acc = if de <= 0.0 { 1.0 } else { (-de / temp).exp() };
    Ok(acc / (n as f64))
}

/// Verifies exact detailed balance `pi(a) * T(a -> b) == pi(b) * T(b -> a)` across all
/// single-spin transitions against the exact Boltzmann measure `pi(x) = exp(-E(x)/T) / Z`.
pub fn verify_detailed_balance(
    h: &IsingHamiltonian,
    temp: f64,
    tol: f64,
) -> Result<(), PhysicsError> {
    let pi = h.exact_boltzmann_distribution(temp)?;
    let dim = pi.len();
    let n = h.num_spins();

    for a in 0..dim {
        for bit in 0..n {
            let b = a ^ (1usize << bit);
            if a < b {
                let t_ab = metropolis_transition_prob(h, a, b, temp)?;
                let t_ba = metropolis_transition_prob(h, b, a, temp)?;
                let lhs = pi[a] * t_ab;
                let rhs = pi[b] * t_ba;
                let err = (lhs - rhs).abs();
                if err > tol || !err.is_finite() {
                    return Err(PhysicsError::DetailedBalanceViolation {
                        max_err: err,
                        state_a: a,
                        state_b: b,
                        lhs,
                        rhs,
                        tol,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Output of equilibrium thermal sampling (Metropolis or Block-Gibbs / p-bit).
#[derive(Debug, Clone)]
pub struct ThermalSampleResult {
    pub num_spins: usize,
    pub temperature: f64,
    pub total_samples: usize,
    pub counts: BTreeMap<usize, usize>,
    pub energy_chains: Vec<Vec<f64>>,
    pub acceptance_rate: f64,
    pub split_rhat: Option<f64>,
    pub min_ess: f64,
}

impl ThermalSampleResult {
    pub fn mean_energy(&self) -> f64 {
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for c in &self.energy_chains {
            sum += c.iter().sum::<f64>();
            cnt += c.len();
        }
        if cnt == 0 {
            0.0
        } else {
            sum / cnt as f64
        }
    }
}

/// Samples the equilibrium Boltzmann distribution at temperature `T` using multi-chain
/// **Metropolis-Hastings** MCMC (1 sweep = `N` single-spin proposals).
pub fn sample_boltzmann_metropolis(
    h: &IsingHamiltonian,
    temp: f64,
    num_chains: usize,
    burn_in_sweeps: usize,
    sample_sweeps: usize,
    thin: usize,
    seed: u64,
) -> Result<ThermalSampleResult, PhysicsError> {
    if !temp.is_finite() || temp <= 0.0 {
        return Err(PhysicsError::InvalidTemperature { temp });
    }
    let n = h.num_spins();
    let num_chains = num_chains.max(1);
    let thin = thin.max(1);
    let beta = 1.0 / temp;

    let mut counts = BTreeMap::new();
    let mut energy_chains = Vec::with_capacity(num_chains);
    let mut accepted = 0usize;
    let mut proposed = 0usize;
    let mut total_samples = 0usize;

    for chain_idx in 0..num_chains {
        let mut rng = Rng::new(seed.wrapping_add((chain_idx as u64 + 1).wrapping_mul(0x9E37_79B9)));
        let mut spins: Vec<i8> = (0..n)
            .map(|_| if rng.next_u64() & 1 == 0 { 1 } else { -1 })
            .collect();
        let mut energy = h.energy_spins(&spins);
        let mut trace = Vec::with_capacity(sample_sweeps);

        let total_sweeps = burn_in_sweeps + sample_sweeps * thin;
        for sweep in 0..total_sweeps {
            for _ in 0..n {
                let i = rng.gen_range(n);
                let de = h.delta_energy_flip(&spins, i);
                proposed += 1;
                if de <= 0.0 || rng.next_f64() < (-beta * de).exp() {
                    spins[i] = -spins[i];
                    energy += de;
                    accepted += 1;
                }
            }
            if sweep >= burn_in_sweeps && (sweep - burn_in_sweeps) % thin == 0 {
                trace.push(energy);
                if n <= 20 {
                    let bits = IsingHamiltonian::spins_to_bits(&spins);
                    *counts.entry(bits).or_insert(0) += 1;
                }
                total_samples += 1;
            }
        }
        energy_chains.push(trace);
    }

    let rhat = split_rhat(&energy_chains);
    let min_ess = energy_chains
        .iter()
        .map(|c| effective_sample_size(c))
        .fold(f64::INFINITY, f64::min);

    Ok(ThermalSampleResult {
        num_spins: n,
        temperature: temp,
        total_samples,
        counts,
        energy_chains,
        acceptance_rate: if proposed == 0 {
            0.0
        } else {
            accepted as f64 / proposed as f64
        },
        split_rhat: rhat,
        min_ess: if min_ess.is_finite() { min_ess } else { 0.0 },
    })
}

/// Samples the equilibrium Boltzmann distribution using **Extropic-style Block-Gibbs / p-bit (TSU)** updates.
///
/// Colors the Ising interaction graph into independent blocks (no intra-block couplings) and samples
/// every p-bit in each block from its exact physical conditional probability:
/// `P(s_i = +1 | s_{-i}) = 1 / (1 + exp(2 * beta * l_i))`, where `l_i = h_i + sum_j J_{ij} s_j`.
pub fn sample_boltzmann_pbit_block_gibbs(
    h: &IsingHamiltonian,
    temp: f64,
    num_chains: usize,
    burn_in_sweeps: usize,
    sample_sweeps: usize,
    thin: usize,
    seed: u64,
) -> Result<ThermalSampleResult, PhysicsError> {
    if !temp.is_finite() || temp <= 0.0 {
        return Err(PhysicsError::InvalidTemperature { temp });
    }
    let n = h.num_spins();
    let num_chains = num_chains.max(1);
    let thin = thin.max(1);
    let beta = 1.0 / temp;
    let blocks = h.greedy_coloring();

    let mut counts = BTreeMap::new();
    let mut energy_chains = Vec::with_capacity(num_chains);
    let mut flips = 0usize;
    let mut updates = 0usize;
    let mut total_samples = 0usize;

    for chain_idx in 0..num_chains {
        let mut rng = Rng::new(seed.wrapping_add((chain_idx as u64 + 1).wrapping_mul(0xBF58_476D)));
        let mut spins: Vec<i8> = (0..n)
            .map(|_| if rng.next_u64() & 1 == 0 { 1 } else { -1 })
            .collect();
        let mut trace = Vec::with_capacity(sample_sweeps);

        let total_sweeps = burn_in_sweeps + sample_sweeps * thin;
        for sweep in 0..total_sweeps {
            for block in &blocks {
                // Every spin in `block` is conditionally independent given the other blocks
                for &i in block {
                    let field = h.local_field(&spins, i);
                    // Numerically stable sigmoid(-2 * beta * field)
                    let x = -2.0 * beta * field;
                    let p_plus = if x >= 0.0 {
                        1.0 / (1.0 + (-x).exp())
                    } else {
                        let ex = x.exp();
                        ex / (1.0 + ex)
                    };
                    let new_spin = if rng.next_f64() < p_plus { 1 } else { -1 };
                    if new_spin != spins[i] {
                        flips += 1;
                    }
                    spins[i] = new_spin;
                    updates += 1;
                }
            }
            if sweep >= burn_in_sweeps && (sweep - burn_in_sweeps) % thin == 0 {
                trace.push(h.energy_spins(&spins));
                if n <= 20 {
                    let bits = IsingHamiltonian::spins_to_bits(&spins);
                    *counts.entry(bits).or_insert(0) += 1;
                }
                total_samples += 1;
            }
        }
        energy_chains.push(trace);
    }

    let rhat = split_rhat(&energy_chains);
    let min_ess = energy_chains
        .iter()
        .map(|c| effective_sample_size(c))
        .fold(f64::INFINITY, f64::min);

    Ok(ThermalSampleResult {
        num_spins: n,
        temperature: temp,
        total_samples,
        counts,
        energy_chains,
        acceptance_rate: if updates == 0 {
            0.0
        } else {
            flips as f64 / updates as f64
        },
        split_rhat: rhat,
        min_ess: if min_ess.is_finite() { min_ess } else { 0.0 },
    })
}

/// Configuration for geometric Simulated Annealing.
#[derive(Debug, Clone)]
pub struct AnnealingConfig {
    pub t_start: f64,
    pub t_end: f64,
    pub sweeps: usize,
    pub reads: usize,
    pub seed: u64,
}

impl Default for AnnealingConfig {
    fn default() -> Self {
        Self {
            t_start: 5.0,
            t_end: 0.05,
            sweeps: 500,
            reads: 16,
            seed: 42,
        }
    }
}

/// Per-sweep diagnostic trace for Simulated Annealing.
#[derive(Debug, Clone)]
pub struct AnnealingResult {
    pub best_state: usize,
    pub best_spins: Vec<i8>,
    pub best_energy: f64,
    pub read_energies: Vec<f64>,
    pub mean_acceptance_rate: f64,
    pub final_sweep_acceptance: f64,
}

/// Runs multi-read geometric Simulated Annealing using exact Metropolis single-spin updates.
pub fn simulated_annealing(
    h: &IsingHamiltonian,
    cfg: &AnnealingConfig,
) -> Result<AnnealingResult, PhysicsError> {
    if !cfg.t_start.is_finite() || cfg.t_start <= 0.0 {
        return Err(PhysicsError::InvalidTemperature { temp: cfg.t_start });
    }
    if !cfg.t_end.is_finite() || cfg.t_end <= 0.0 {
        return Err(PhysicsError::InvalidTemperature { temp: cfg.t_end });
    }
    let n = h.num_spins();
    let sweeps = cfg.sweeps.max(1);
    let reads = cfg.reads.max(1);
    let ratio = cfg.t_end / cfg.t_start;

    let mut global_best_e = f64::INFINITY;
    let mut global_best_spins = vec![1i8; n];
    let mut read_energies = Vec::with_capacity(reads);
    let mut total_acc = 0usize;
    let mut total_prop = 0usize;
    let mut final_acc = 0usize;
    let mut final_prop = 0usize;

    for r in 0..reads {
        let mut rng = Rng::new(cfg.seed.wrapping_add((r as u64 + 1).wrapping_mul(0x517C_C1B7)));
        let mut spins: Vec<i8> = (0..n)
            .map(|_| if rng.next_u64() & 1 == 0 { 1 } else { -1 })
            .collect();
        let mut energy = h.energy_spins(&spins);
        let mut best_e = energy;
        let mut best_s = spins.clone();

        for sweep in 0..sweeps {
            let frac = if sweeps == 1 {
                1.0
            } else {
                sweep as f64 / (sweeps - 1) as f64
            };
            let temp = cfg.t_start * ratio.powf(frac);
            let beta = 1.0 / temp;

            let is_last = sweep + 1 == sweeps;
            for _ in 0..n {
                let i = rng.gen_range(n);
                let de = h.delta_energy_flip(&spins, i);
                total_prop += 1;
                if is_last {
                    final_prop += 1;
                }
                if de <= 0.0 || rng.next_f64() < (-beta * de).exp() {
                    spins[i] = -spins[i];
                    energy += de;
                    total_acc += 1;
                    if is_last {
                        final_acc += 1;
                    }
                    if energy < best_e {
                        best_e = energy;
                        best_s.clone_from(&spins);
                    }
                }
            }
        }

        read_energies.push(best_e);
        if best_e < global_best_e {
            global_best_e = best_e;
            global_best_spins = best_s;
        }
    }

    let best_state = if n <= 63 {
        IsingHamiltonian::spins_to_bits(&global_best_spins)
    } else {
        0
    };

    Ok(AnnealingResult {
        best_state,
        best_spins: global_best_spins,
        best_energy: global_best_e,
        read_energies,
        mean_acceptance_rate: total_acc as f64 / total_prop.max(1) as f64,
        final_sweep_acceptance: final_acc as f64 / final_prop.max(1) as f64,
    })
}

/// Configuration for Parallel Tempering (Replica Exchange MCMC).
#[derive(Debug, Clone)]
pub struct ParallelTemperingConfig {
    pub t_min: f64,
    pub t_max: f64,
    pub num_replicas: usize,
    pub sweeps: usize,
    pub seed: u64,
}

impl Default for ParallelTemperingConfig {
    fn default() -> Self {
        Self {
            t_min: 0.1,
            t_max: 4.0,
            num_replicas: 8,
            sweeps: 600,
            seed: 42,
        }
    }
}

/// Result and replica-exchange diagnostics for Parallel Tempering.
#[derive(Debug, Clone)]
pub struct ParallelTemperingResult {
    pub best_state: usize,
    pub best_spins: Vec<i8>,
    pub best_energy: f64,
    pub temperatures: Vec<f64>,
    pub swap_acceptance_rates: Vec<f64>,
    pub coldest_energy_trace: Vec<f64>,
}

/// Runs Parallel Tempering (Replica Exchange MCMC) across a geometric temperature ladder
/// with exact swap acceptance `min(1, exp((beta_i - beta_j) * (E_i - E_j)))`.
pub fn parallel_tempering(
    h: &IsingHamiltonian,
    cfg: &ParallelTemperingConfig,
) -> Result<ParallelTemperingResult, PhysicsError> {
    if !cfg.t_min.is_finite() || cfg.t_min <= 0.0 {
        return Err(PhysicsError::InvalidTemperature { temp: cfg.t_min });
    }
    if !cfg.t_max.is_finite() || cfg.t_max <= cfg.t_min {
        return Err(PhysicsError::InvalidTemperature { temp: cfg.t_max });
    }
    let m = cfg.num_replicas.max(2);
    let n = h.num_spins();
    let ratio = cfg.t_max / cfg.t_min;
    let temperatures: Vec<f64> = (0..m)
        .map(|k| cfg.t_min * ratio.powf(k as f64 / (m - 1) as f64))
        .collect();
    let betas: Vec<f64> = temperatures.iter().map(|&t| 1.0 / t).collect();

    let mut rng = Rng::new(cfg.seed);
    let mut replicas: Vec<Vec<i8>> = (0..m)
        .map(|_| {
            (0..n)
                .map(|_| if rng.next_u64() & 1 == 0 { 1 } else { -1 })
                .collect()
        })
        .collect();
    let mut energies: Vec<f64> = replicas.iter().map(|s| h.energy_spins(s)).collect();

    let mut best_energy = f64::INFINITY;
    let mut best_spins = replicas[0].clone();
    for (r, &e) in energies.iter().enumerate() {
        if e < best_energy {
            best_energy = e;
            best_spins = replicas[r].clone();
        }
    }

    let mut swap_acc = vec![0usize; m - 1];
    let mut swap_prop = vec![0usize; m - 1];
    let mut coldest_trace = Vec::with_capacity(cfg.sweeps);

    for sweep in 0..cfg.sweeps {
        // 1. Local Metropolis sweep on each replica
        for r in 0..m {
            let beta = betas[r];
            for _ in 0..n {
                let i = rng.gen_range(n);
                let de = h.delta_energy_flip(&replicas[r], i);
                if de <= 0.0 || rng.next_f64() < (-beta * de).exp() {
                    replicas[r][i] = -replicas[r][i];
                    energies[r] += de;
                    if energies[r] < best_energy {
                        best_energy = energies[r];
                        best_spins.clone_from(&replicas[r]);
                    }
                }
            }
        }

        // 2. Alternating even/odd adjacent replica exchanges
        let start = sweep % 2;
        let mut r = start;
        while r + 1 < m {
            swap_prop[r] += 1;
            let delta = (betas[r] - betas[r + 1]) * (energies[r] - energies[r + 1]);
            if delta >= 0.0 || rng.next_f64() < delta.exp() {
                replicas.swap(r, r + 1);
                energies.swap(r, r + 1);
                swap_acc[r] += 1;
            }
            r += 2;
        }

        coldest_trace.push(energies[0]);
    }

    let swap_acceptance_rates = swap_acc
        .iter()
        .zip(&swap_prop)
        .map(|(&a, &p)| if p == 0 { 0.0 } else { a as f64 / p as f64 })
        .collect();

    let best_state = if n <= 63 {
        IsingHamiltonian::spins_to_bits(&best_spins)
    } else {
        0
    };

    Ok(ParallelTemperingResult {
        best_state,
        best_spins,
        best_energy,
        temperatures,
        swap_acceptance_rates,
        coldest_energy_trace: coldest_trace,
    })
}

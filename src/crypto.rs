//! Physics-grounded cryptography & entropy verification primitives:
//! - Shannon & NIST-style Min-Entropy + Pearson chi-squared uniformity analysis
//! - Quantum Hadamard QRNG, Thermal p-bit RNG, and Classical PRNG generators
//! - Real single-qubit statevector BB84 Quantum Key Distribution with Eve QBER detection
//! - Grover O(sqrt(N)) toy key/preimage search & QFT period-finding (Shor's core)

use crate::error::PhysicsError;
use crate::math::{Rng, chi_squared_p_value, total_variation_distance};

/// Statistical entropy & uniformity diagnostics for RNG / PQC sampler byte streams.
#[derive(Debug, Clone)]
pub struct EntropyReport {
    pub num_bytes: usize,
    pub shannon_bits_per_byte: f64,
    pub min_entropy_bits_per_byte: f64,
    pub chi2: f64,
    pub p_value: f64,
    pub tvd: f64,
    pub uniform_pass: bool,
}

/// Computes Shannon entropy, NIST min-entropy, Pearson chi-squared p-value, and TVD
/// against the uniform distribution over `0..=255`.
pub fn analyze_bytes(data: &[u8], alpha: f64) -> Result<EntropyReport, PhysicsError> {
    if data.is_empty() {
        return Err(PhysicsError::InvalidInput(
            "Cannot analyze empty byte stream".into(),
        ));
    }
    let mut counts = [0usize; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let n = data.len() as f64;
    let expected = n / 256.0;
    let mut probs = [0.0f64; 256];
    let uniform = [1.0 / 256.0; 256];

    let mut shannon = 0.0;
    let mut max_p = 0.0f64;
    let mut chi2 = 0.0;

    for i in 0..256 {
        let p = counts[i] as f64 / n;
        probs[i] = p;
        if p > 0.0 {
            shannon -= p * p.log2();
            if p > max_p {
                max_p = p;
            }
        }
        let diff = counts[i] as f64 - expected;
        chi2 += (diff * diff) / expected;
    }

    let min_entropy = if max_p > 0.0 { -max_p.log2() } else { 0.0 };
    let p_value = chi_squared_p_value(chi2, 255);
    let tvd = total_variation_distance(&probs, &uniform);

    Ok(EntropyReport {
        num_bytes: data.len(),
        shannon_bits_per_byte: shannon,
        min_entropy_bits_per_byte: min_entropy,
        chi2,
        p_value,
        tvd,
        uniform_pass: p_value >= alpha,
    })
}

/// Generates `count` deterministic classical PRNG bytes (Xoshiro256++).
pub fn classical_random_bytes(count: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let v = rng.next_u64().to_le_bytes();
        let take = (count - out.len()).min(8);
        out.extend_from_slice(&v[..take]);
    }
    out
}

/// Generates `count` bytes via real 8-qubit Hadamard superposition `H^{\otimes 8}|0^8>` Born measurements.
#[cfg(feature = "quantum")]
pub fn quantum_random_bytes(count: usize, seed: u64) -> Result<Vec<u8>, PhysicsError> {
    use crate::quantum::Statevector;
    let mut sv = Statevector::zero(8)?;
    for q in 0..8 {
        sv.h(q)?;
    }
    let mut rng = Rng::new(seed);
    let probs = sv.probabilities();
    let mut cdf = Vec::with_capacity(256);
    let mut acc = 0.0;
    for p in probs {
        acc += p;
        cdf.push(acc);
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let u = rng.next_f64();
        let byte = cdf.partition_point(|&p| p < u).min(255) as u8;
        out.push(byte);
    }
    Ok(out)
}

/// Generates `count` bytes via 8 uncoupled thermal p-bits (zero-field Ising spins at equilibrium).
#[cfg(feature = "thermal")]
pub fn thermal_pbit_random_bytes(count: usize, seed: u64) -> Result<Vec<u8>, PhysicsError> {
    use crate::hamiltonian::IsingHamiltonian;
    let h = IsingHamiltonian::new(8)?;
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(count);
    let spins = [1i8; 8];
    let beta = 1.0;

    for _ in 0..count {
        let mut byte = 0u8;
        for i in 0..8 {
            let field = h.local_field(&spins, i);
            let p_plus = 1.0 / (1.0 + (2.0 * beta * field).exp());
            if rng.next_f64() >= p_plus {
                byte |= 1 << i;
            }
        }
        out.push(byte);
    }
    Ok(out)
}

/// Result of a real physics BB84 Quantum Key Distribution simulation.
#[cfg(feature = "quantum")]
#[derive(Debug, Clone)]
pub struct Bb84Result {
    pub transmitted_qubits: usize,
    pub sifted_key_len: usize,
    pub sifted_alice_key: Vec<u8>,
    pub sifted_bob_key: Vec<u8>,
    pub mismatches: usize,
    pub qber: f64,
    pub eavesdropper_detected: bool,
}

/// Simulates BB84 Quantum Key Distribution using single-qubit `Statevector` preparation and measurement.
///
/// - Bases: `0` = Z-basis (`|0>`, `|1>`), `1` = X-basis (`|+>`, `|->`).
/// - With `eve_intercept_rate = 0.0`, sifted keys match with `QBER = 0.0`.
/// - With `eve_intercept_rate = 1.0` (full intercept-resend attack), `QBER ≈ 0.25 > 0.11` (eavesdropper caught!).
#[cfg(feature = "quantum")]
pub fn simulate_bb84(
    num_qubits: usize,
    eve_intercept_rate: f64,
    seed: u64,
) -> Result<Bb84Result, PhysicsError> {
    use crate::quantum::Statevector;
    if !(0.0..=1.0).contains(&eve_intercept_rate) || !eve_intercept_rate.is_finite() {
        return Err(PhysicsError::InvalidInput(format!(
            "eve_intercept_rate must be in [0, 1], got {eve_intercept_rate}"
        )));
    }
    let mut rng = Rng::new(seed);
    let mut alice_key = Vec::new();
    let mut bob_key = Vec::new();
    let mut mismatches = 0usize;

    for idx in 0..num_qubits {
        let a_bit = (rng.next_u64() & 1) as u8;
        let a_basis = (rng.next_u64() & 1) as u8;
        let b_basis = (rng.next_u64() & 1) as u8;

        // Alice prepares physical qubit in Z or X basis
        let mut q = Statevector::zero(1)?;
        if a_bit == 1 {
            q.x(0)?;
        }
        if a_basis == 1 {
            q.h(0)?;
        }

        // Optional intercept-resend attack by Eve
        if eve_intercept_rate > 0.0 && rng.next_f64() < eve_intercept_rate {
            let e_basis = (rng.next_u64() & 1) as u8;
            if e_basis == 1 {
                q.h(0)?;
            }
            let e_meas = q
                .sample_shots(1, seed.wrapping_add(idx as u64 * 17 + 3))
                .most_frequent()
                .map(|(s, _)| s as u8)
                .unwrap_or(0);
            // Eve re-prepares collapsed state in her basis
            q = Statevector::zero(1)?;
            if e_meas == 1 {
                q.x(0)?;
            }
            if e_basis == 1 {
                q.h(0)?;
            }
        }

        // Bob measures in his chosen basis
        if b_basis == 1 {
            q.h(0)?;
        }
        let b_bit = q
            .sample_shots(1, seed.wrapping_add(idx as u64 * 31 + 11))
            .most_frequent()
            .map(|(s, _)| s as u8)
            .unwrap_or(0);

        // Public basis reconciliation (sifting)
        if a_basis == b_basis {
            alice_key.push(a_bit);
            bob_key.push(b_bit);
            if a_bit != b_bit {
                mismatches += 1;
            }
        }
    }

    let sifted_len = alice_key.len();
    let qber = if sifted_len == 0 {
        0.0
    } else {
        mismatches as f64 / sifted_len as f64
    };

    Ok(Bb84Result {
        transmitted_qubits: num_qubits,
        sifted_key_len: sifted_len,
        sifted_alice_key: alice_key,
        sifted_bob_key: bob_key,
        mismatches,
        qber,
        // Shor-Preskill asymptotic security threshold for BB84 is ~11% QBER
        eavesdropper_detected: qber > 0.11,
    })
}

/// Toy n-bit sponge/ARX-like hash function for testing Grover preimage search.
#[inline]
pub fn toy_hash(input: usize, num_bits: usize) -> usize {
    let mask = (1usize << num_bits) - 1;
    let mut x = (input as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 7;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 11;
    (x as usize) & mask
}

/// Result of comparing classical brute-force vs Grover quantum preimage search.
#[cfg(feature = "quantum")]
#[derive(Debug, Clone)]
pub struct PreimageSearchReport {
    pub num_bits: usize,
    pub target_digest: usize,
    pub recovered_preimage: usize,
    pub verified: bool,
    pub classical_expected_queries: usize,
    pub quantum_grover_queries: usize,
    pub success_probability: f64,
}

/// Runs real Grover amplitude amplification to invert `toy_hash(x, num_bits) == target_digest`.
#[cfg(feature = "quantum")]
pub fn grover_preimage_search(
    num_bits: usize,
    target_digest: usize,
    shots: usize,
    seed: u64,
) -> Result<PreimageSearchReport, PhysicsError> {
    use crate::quantum::grover_search;
    let res = grover_search(
        num_bits,
        |x| toy_hash(x, num_bits) == target_digest,
        None,
        shots,
        seed,
    )?;
    let recovered = res.best_candidate;
    Ok(PreimageSearchReport {
        num_bits,
        target_digest,
        recovered_preimage: recovered,
        verified: toy_hash(recovered, num_bits) == target_digest,
        classical_expected_queries: (1usize << num_bits) / 2,
        quantum_grover_queries: res.iterations,
        success_probability: res.success_probability,
    })
}

/// Runs the QFT period-finding core of Shor's algorithm on a periodic superposition
/// `|psi> = (1/sqrt(K)) sum_{k} |offset + k * true_period>` over `num_qubits` qubits.
///
/// Returns `(estimated_period, peak_frequency_bin, peak_probability)`.
#[cfg(feature = "quantum")]
pub fn qft_find_period(
    num_qubits: usize,
    true_period: usize,
    offset: usize,
) -> Result<(usize, usize, f64), PhysicsError> {
    use crate::math::Complex64;
    use crate::quantum::Statevector;

    let dim = 1usize << num_qubits;
    if true_period == 0 || true_period >= dim {
        return Err(PhysicsError::InvalidInput(format!(
            "Period must satisfy 1 <= r < 2^n ({dim}), got {true_period}"
        )));
    }
    let start = offset % true_period;
    let mut amps = vec![Complex64::ZERO; dim];
    let mut count = 0usize;
    let mut x = start;
    while x < dim {
        count += 1;
        x += true_period;
    }
    let norm = 1.0 / (count as f64).sqrt();
    let mut x = start;
    while x < dim {
        amps[x] = Complex64::new(norm, 0.0);
        x += true_period;
    }

    let mut sv = Statevector::from_amplitudes(amps, 1e-9)?;
    sv.apply_qft()?;

    // Find the fundamental non-zero harmonic peak s ≈ 2^n / r (first strong peak above half max)
    let probs = sv.probabilities();
    let max_prob = probs
        .iter()
        .skip(1)
        .copied()
        .fold(0.0f64, f64::max);
    let (peak_bin, peak_prob) = probs
        .iter()
        .enumerate()
        .skip(1)
        .find(|&(_, &p)| p >= max_prob * 0.8)
        .map(|(i, &p)| (i, p))
        .unwrap_or((1, 0.0));

    // Recover denominator r from convergent s / 2^n using continued fractions
    let est_r = continued_fraction_denominator(peak_bin, dim, dim / 2);
    Ok((est_r, peak_bin, peak_prob))
}

#[cfg(feature = "quantum")]
fn continued_fraction_denominator(num: usize, den: usize, max_den: usize) -> usize {
    let mut n = num;
    let mut d = den;
    let mut q_prev = 1usize;
    let mut q_curr = 0usize;
    while d != 0 {
        let a = n / d;
        let rem = n % d;
        let q_next = a.saturating_mul(q_curr).saturating_add(q_prev);
        if q_next > max_den {
            break;
        }
        q_prev = q_curr;
        q_curr = q_next;
        n = d;
        d = rem;
    }
    q_curr.max(1)
}

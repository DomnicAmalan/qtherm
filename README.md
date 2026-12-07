# qtherm

**Zero-dependency, physics-first Quantum & Thermal algorithms, Quantum Chip Simulator, Quantum/Thermal Compiler (OpenQASM 3 + QIR), Willow-style Surface-Code QEC, and `cargo test` verification diagnostics for Rust.**

[![CI](https://github.com/DomnicAmalan/qtherm/actions/workflows/ci.yml/badge.svg)](https://github.com/DomnicAmalan/qtherm/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/qtherm.svg)](https://crates.io/crates/qtherm)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

---

## Why `qtherm`?

Modern developers trust code through one tight loop: **write code → compiler checks → `cargo test` → readable failure diff → fix**. In quantum and thermodynamic computing, naive `assert_eq!` breaks because outputs are probabilistic, quantum states carry global phase, ancillas can leak entanglement, and thermal samplers can silently freeze.

`qtherm` brings **real, auditable physics** and **modern Rust DevX** together in a single zero-dependency crate + UNIX coreutils-style CLI:

* **Flag-Driven Execution (`classical` | `thermal` | `quantum`)**: Define an Ising/Pauli-Z problem once, then switch physical backends with a Cargo feature flag (`--features thermal`, `--features quantum`) or runtime env var (`QTHERM_MODE=quantum`).
* **Physical Quantum Chip Simulator**: Exact CPTP `DensityMatrix` open-quantum-system simulator with physical $T_1$ amplitude damping, $T_2$ pure dephasing ($T_2 \le 2 T_1$), finite-temperature cryostat excitation, biased Pauli & 2Q depolarizing noise, idle layer decoherence, and readout confusion — with presets modeled on **Google Willow**, **IBM Heron**, **Quantinuum H2**, and **AWS Ocelot**.
* **Quantum & Thermal Compiler**: Circuit IR, `RZZ` decomposition, Clifford/diagonal commutation-aware optimizer, BFS hardware topology SWAP router, **OpenQASM 3.0** + **QIR (LLVM IR Base Profile)** codegen, and **Extropic-style TSU chromatic Block-Gibbs schedule compiler**.
* **Willow-Style Rotated Surface Code QEC**: Odd-distance ($d = 3, 5, 7, \dots$) rotated surface codes with exact CSS stabilizer verification, syndrome-extraction circuit compiler, exact Minimum-Weight Perfect Matching (MWPM) decoder, and below-threshold $\Lambda$ error-suppression scans.
* **Statistical Mechanics & Thermal Sampling**: Metropolis-Hastings (with exact detailed-balance verification), Extropic-style CMOS **p-bit / Block-Gibbs** sampling, Simulated Annealing, and Parallel Tempering (with per-pair replica-swap diagnostics).
* **Quantum & Thermal Cryptography**: Quantum Hadamard QRNG, thermal p-bit RNG, NIST-style Shannon & min-entropy + Pearson $\chi^2$ uniformity checker, real single-qubit **BB84 QKD** with Eve QBER detection, **Grover** $O(\sqrt{N})$ preimage search, **QFT** period-finding (Shor's core), and **CHSH Bell-inequality** contextuality stress tests.
* **100% Exact Quantum Verification (`verify`)**: Zero-float-error cyclotomic ring $\mathbb{Z}[\frac{1}{\sqrt{2}}, i]$ (`DyadicOmega` / `ExactStatevector`), $O(N^2)$ **Clifford Stabilizer Tableau** prover (proves 100-qubit circuits across $2^{100}$ inputs in milliseconds), all-input full-unitary process fidelity checks, and compile-time linear move-only `QubitToken` ownership.
* **Quantum & Thermal Storage & Search (`qstore`)**: Persisted key-value `QramStore` with **BBHT unknown-count Grover search** ($O(\sqrt{N/M})$), **Amplitude-Encoded Quantum Vector Store** with physical 1-ancilla **Quantum SWAP Test** similarity ranking, and **Thermal Hopfield Ising Associative Memory** for noisy pattern recall.
* **`cargo test` Physics Assertion Macros**: `assert_unitary!`, `assert_normalized!`, `assert_state_equiv!`, `assert_separable!`, `assert_distribution!`, `assert_detailed_balance!`, `assert_boltzmann!`, and `assert_thermalized!` — with ASCII probability bar diffs on failure.

---

## Quick Start

Add `qtherm` to your `Cargo.toml`:

```toml
[dependencies]
qtherm = "0.3"
```

Or install the coreutils-style CLI:

```bash
cargo install qtherm
```

### Library Example: Physics-Verified `cargo test`

```rust
use qtherm::hamiltonian::IsingHamiltonian;
use qtherm::quantum::Statevector;
use qtherm::thermal::sample_boltzmann_pbit_block_gibbs;
use qtherm::{
    assert_boltzmann, assert_detailed_balance, assert_distribution,
    assert_separable, assert_state_equiv, assert_thermalized,
};

#[test]
fn verify_quantum_and_thermal_physics() {
    // 1. Bell state + clean ancilla verification
    let mut reg = Statevector::zero(3).unwrap();
    reg.h(0).unwrap().cnot(0, 1).unwrap().x(2).unwrap();
    assert_separable!(reg, qubits = [2]); // catches forgotten ancilla uncomputation!

    let shots = reg.sample_shots(4000, 42);
    let mut bell = Statevector::zero(2).unwrap();
    bell.h(0).unwrap().cnot(0, 1).unwrap();
    assert_distribution!(bell.sample_shots(4000, 7), [0.5, 0.0, 0.0, 0.5], alpha = 0.005);

    // 2. Shared Ising Hamiltonian: exact detailed balance & p-bit Block-Gibbs Boltzmann check
    let h = IsingHamiltonian::maxcut(4, &[(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
    assert_detailed_balance!(h, temp = 1.5);
    let thermal = sample_boltzmann_pbit_block_gibbs(&h, 1.5, 4, 300, 1500, 3, 42).unwrap();
    assert_boltzmann!(thermal, h, alpha = 0.005);
    assert_thermalized!(thermal, max_rhat = 1.05, min_ess = 200.0, accept = 0.15..=0.85);
}
```

### Flag-Driven Testing Across Backends

```bash
cargo test                                         # all backends (classical + thermal + quantum)
cargo test --no-default-features --features classical
cargo test --no-default-features --features thermal
cargo test --no-default-features --features quantum
```

---

## Coreutils-Style CLI Examples

```bash
# Compare Google Willow, IBM Heron, Quantinuum H2, and AWS Ocelot on a 4-qubit QAOA circuit
qtherm chip --profile all --circuit qaoa

# Run Willow-style rotated surface code MWPM threshold scan (d = 3, 5, 7)
qtherm qec --p 0.03 --trials 5000

# Compile QAOA -> commutation opt -> SWAP route -> OpenQASM 3.0 & QIR (LLVM IR)
qtherm compile --edges 0-1,1-2,2-3,3-0,0-2 --topology linear --qir

# Solve the exact same MaxCut Hamiltonian across classical, thermal, and quantum flags
qtherm solve --mode classical
qtherm solve --mode thermal
qtherm solve --mode quantum

# Pipe Quantum Hadamard QRNG bytes straight into the cryptographic entropy/chi2 verifier
qtherm rand --mode quantum --bytes 8192 --raw | qtherm check

# Run Grover preimage search, CHSH Bell contextuality test, and BB84 eavesdropper detection
qtherm search --bits 8 --target 42
qtherm chsh --shots 4000 --noise 0.0
qtherm bb84 --qubits 512 --eve 1.0

# Quantum & Thermal Storage and Search (QRAM + BBHT Grover, SWAP-Test Vector Search, Hopfield Recall)
qtherm store put --db my.qdb --key doc1 --value "quantum compiler notes"
qtherm store search --db my.qdb --query quantum
qtherm store vsearch
qtherm store recall

# 100% Exact Verification (Z[1/sqrt(2), i] ring, 100-qubit Clifford Tableau, all-input unitary check)
qtherm verify
```

### Sample Multi-Chip Output (`qtherm chip --profile all --circuit qaoa`)

```text
=== Quantum Chip Hardware Simulator (circuit = qaoa, 4q, 2048 shots) ===
  Chip Profile           | Gates | SWAPs | Depth |  Time (us) | Fidelity |  Purity
  -----------------------+-------+-------+-------+------------+----------+--------
  ideal-4q               |    23 |     0 |    17 |      0.540 | 100.000% | 100.000%
  google-willow-2x2      |    29 |     2 |    23 |      0.719 |  93.570% |  87.614%
  ibm-heron-4q           |    35 |     4 |    26 |      1.552 |  93.957% |  88.331%
  quantinuum-h2-4q       |    23 |     0 |    17 |   5350.000 |  98.557% |  97.138%
  aws-ocelot-cat-2x2     |    29 |     2 |    23 |      4.350 |  69.308% |  49.398%
```

### Sample Willow Surface Code Output (`qtherm qec --p 0.03 --trials 5000`)

```text
=== Rotated Surface Code QEC (MWPM Decoder, p_phys = 3.00%, 5000 trials/d) ===
  d=3 (17 qubits, syndrome circuit: 32 gates / depth 10):  logical_err =  1.260% (63/5000)
  d=5 (49 qubits, syndrome circuit: 104 gates / depth 18):  logical_err =  0.600% (30/5000)
  d=7 (97 qubits, syndrome circuit: 216 gates / depth 26):  logical_err =  0.200% (10/5000)
  Lambda (d=3 -> d=5): 2.10x error suppression
  Lambda (d=5 -> d=7): 3.00x error suppression
  regime: BELOW THRESHOLD (scaling suppresses logical errors!)
```

---

## Architecture

| Module | Purpose |
| :--- | :--- |
| `math` | `Complex64`, deterministic `Xoshiro256++` PRNG, Lanczos `ln_gamma`, exact $\chi^2$ p-values, TVD, Split-$\hat{R}$, ESS |
| `error` | Structured `PhysicsError` diagnostics with ASCII probability diff tables |
| `hamiltonian` | Shared Ising / Pauli-Z Hamiltonian, MaxCut, spin glasses, exact Boltzmann thermodynamics, graph coloring |
| `quantum` | Statevector simulator, unitary verification, QFT/IQFT, Grover, CHSH Bell test, QAOA, fidelity & partial-trace purity |
| `chip` | Exact `DensityMatrix` Kraus noise engine ($T_1$, $T_2$, thermal excitation, biased/depolarizing/readout error) + chip presets |
| `compiler` | Circuit IR, `RZZ` decomposition, Clifford commutation optimizer, BFS topology SWAP router, OpenQASM 3, QIR LLVM IR, TSU schedule compiler |
| `qec` | Rotated planar surface codes ($d = 3, 5, 7, \dots$), CSS invariant checker, syndrome circuits, exact MWPM decoder, $\Lambda$ threshold scans |
| `qstore` | Persisted QRAM + BBHT unknown-count Grover search, Amplitude-Encoded SWAP-Test vector store, Thermal Hopfield associative memory |
| `verify` | Zero-float `DyadicOmega` exact Clifford+T ring, $O(N^2)$ Clifford Tableau prover, all-input unitary prover, linear `QubitToken` API |
| `thermal` | Metropolis-Hastings + detailed-balance verifier, Extropic-style Block-Gibbs / p-bit sampler, Simulated Annealing, Parallel Tempering |
| `crypto` | Shannon & min-entropy + $\chi^2$ byte analyzer, QRNG/p-bit RNG, BB84 QKD, Grover preimage search, QFT period finding |
| `solver` & `asserts` | Unified flag-driven `Solver` and `cargo test` assertion macros |

---

## License

Dual-licensed under either of:

* Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
* MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.

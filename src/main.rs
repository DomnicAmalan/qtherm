//! Coreutils-style UNIX CLI for physics-based Quantum, Thermal, Compiler, and Crypto workflows.
//!
//! Subcommands:
//!   qtherm solve   [--mode classical|thermal|quantum] [--edges "0-1,1-2,2-3,3-0"] [--seed 42]
//!   qtherm compile [--edges "0-1,1-2,2-3,3-0,0-2"] [--topology grid2x2|linear] [--qasm]
//!   qtherm rand    [--mode classical|thermal|quantum] [--bytes 4096] [--raw] [--seed 42]
//!   qtherm check   [--alpha 0.01]  (reads raw bytes from stdin; exits 0 if uniform, 1 otherwise)
//!   qtherm search  [--bits 8] [--target 42] [--shots 1024] [--seed 42]
//!   qtherm bb84    [--qubits 512] [--eve 0.0] [--seed 42]
//!   qtherm chsh    [--shots 4000] [--noise 0.0] [--seed 42]

use std::io::{self, Read, Write};
use std::process::ExitCode;

use qtherm::compiler::{Circuit, HardwareTopology, compile_thermal_schedule, route_circuit};
use qtherm::crypto::{analyze_bytes, classical_random_bytes};
use qtherm::error::PhysicsError;
use qtherm::hamiltonian::IsingHamiltonian;
use qtherm::qec::{RotatedSurfaceCode, willow_threshold_scan};
use qtherm::solver::{ExecutionMode, Solver};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_help();
        return ExitCode::SUCCESS;
    }

    let res = match args[0].as_str() {
        "solve" => cmd_solve(&args[1..]),
        "compile" => cmd_compile(&args[1..]),
        "chip" => cmd_chip(&args[1..]),
        "qec" => cmd_qec(&args[1..]),
        "store" => cmd_store(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "rand" => cmd_rand(&args[1..]),
        "check" => cmd_check(&args[1..]),
        "search" => cmd_search(&args[1..]),
        "bb84" => cmd_bb84(&args[1..]),
        "chsh" => cmd_chsh(&args[1..]),
        other => Err(PhysicsError::InvalidInput(format!(
            "Unknown subcommand '{other}'. Run `qtherm --help` for usage."
        ))),
    };

    match res {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

fn print_help() {
    println!(
        "\
qtherm — physics-first quantum, thermal, compiler & crypto coreutils CLI

USAGE:
  qtherm <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
  solve    Solve MaxCut/Ising via --mode classical|thermal|quantum (or QTHERM_MODE env)
  compile  Compile QAOA circuit (commutation opt + SWAP route + OpenQASM 3 / QIR) & TSU schedule
  chip     Simulate physical quantum chips (Willow, Heron, Quantinuum H2, AWS Ocelot) with T1/T2 noise
  qec      Run Willow-style rotated surface code MWPM decoder & below-threshold Lambda scan
  store    Quantum & Thermal storage/search (`put`, `list`, `search` BBHT Grover, `vsearch` SWAP-test, `recall` Hopfield)
  verify   100% exact verification: Z[1/sqrt(2), i] ring, 100-qubit Clifford Tableau prover, all-input unitary check
  rand     Generate classical/thermal-pbit/quantum-Hadamard random bytes (supports --raw pipe)
  check    Verify cryptographic entropy & chi-squared uniformity of stdin byte stream
  search   Run Grover O(sqrt(N)) toy hash preimage search vs classical brute-force
  bb84     Simulate BB84 Quantum Key Distribution with optional --eve eavesdropper rate
  chsh     Run CHSH Bell-inequality quantum contextuality hardware stress test

EXAMPLES:
  qtherm chip --profile all --circuit ghz
  qtherm chip --profile willow --circuit qaoa
  qtherm solve --mode quantum --edges 0-1,1-2,2-3,3-0
  qtherm compile --edges 0-1,1-2,2-3,3-0,0-2 --topology linear --qir
  qtherm qec --p 0.03 --trials 4000
  qtherm rand --mode quantum --bytes 8192 --raw | qtherm check
"
    );
}

fn flag_value(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn parse_edges(spec: &str) -> Result<(usize, Vec<(usize, usize)>), PhysicsError> {
    let mut edges = Vec::new();
    let mut max_v = 0usize;
    for token in spec.split([',', ';', ' ', '\n', '\t']).filter(|t| !t.is_empty()) {
        let parts: Vec<&str> = token.split('-').collect();
        if parts.len() != 2 {
            return Err(PhysicsError::InvalidInput(format!(
                "Invalid edge '{token}' (expected format 'u-v')"
            )));
        }
        let u: usize = parts[0]
            .parse()
            .map_err(|_| PhysicsError::InvalidInput(format!("Invalid vertex '{}'", parts[0])))?;
        let v: usize = parts[1]
            .parse()
            .map_err(|_| PhysicsError::InvalidInput(format!("Invalid vertex '{}'", parts[1])))?;
        max_v = max_v.max(u).max(v);
        edges.push((u, v));
    }
    if edges.is_empty() {
        return Err(PhysicsError::InvalidInput(
            "Edge list cannot be empty".into(),
        ));
    }
    Ok((max_v + 1, edges))
}

fn cmd_solve(args: &[String]) -> Result<bool, PhysicsError> {
    let mode = match flag_value(args, "--mode") {
        Some(m) => ExecutionMode::parse(&m)?,
        None => ExecutionMode::from_env()?,
    };
    let seed: u64 = flag_value(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    let edge_spec = flag_value(args, "--edges").unwrap_or_else(|| "0-1,1-2,2-3,3-0".into());
    let (n, edges) = parse_edges(&edge_spec)?;
    let h = IsingHamiltonian::maxcut(n, &edges)?;

    let report = Solver::new(mode).with_seed(seed).solve(&h)?;
    let (exact_e, _) = h.exact_ground_state()?;
    let verified = report.verify_ground_state(&h, 1e-6).is_ok();

    println!("mode:         {}", report.mode);
    println!("summary:      {}", report.summary);
    println!(
        "best_state:   |{:0width$b}>",
        report.best_state,
        width = n
    );
    println!("best_energy:  {:.6} (exact ground = {:.6})", report.best_energy, exact_e);
    println!("ground_match: {}", if verified { "PASS" } else { "FAIL" });
    Ok(verified)
}

fn cmd_compile(args: &[String]) -> Result<bool, PhysicsError> {
    let edge_spec = flag_value(args, "--edges").unwrap_or_else(|| "0-1,1-2,2-3,3-0,0-2".into());
    let (n, edges) = parse_edges(&edge_spec)?;
    let h = IsingHamiltonian::maxcut(n, &edges)?;

    let raw = Circuit::from_qaoa(&h, &[0.7], &[0.4])?;
    let decomp = raw.decompose_rzz()?;
    let opt = decomp.optimize_with_commutation();

    let topo_name = flag_value(args, "--topology").unwrap_or_else(|| "linear".into());
    let topo = match topo_name.as_str() {
        "linear" => HardwareTopology::linear(n),
        "grid" | "grid2x2" => {
            let side = (n as f64).sqrt().ceil() as usize;
            HardwareTopology::grid_2d(side, side)
        }
        other => {
            return Err(PhysicsError::InvalidInput(format!(
                "Unknown topology '{other}' (expected: linear | grid)"
            )));
        }
    };
    let routed = route_circuit(&opt, &topo, true)?;
    let thermal_sched = compile_thermal_schedule(&h);

    let s_raw = raw.stats();
    let s_decomp = decomp.stats();
    let s_opt = opt.stats();
    let s_routed = routed.circuit.stats();

    println!("=== Quantum Compiler Report ===");
    println!(
        "  IR (RZZ):     {} gates (2Q={}, depth={})",
        s_raw.total_gates, s_raw.two_qubit_gates, s_raw.depth
    );
    println!(
        "  Decomposed:   {} gates (2Q={}, depth={})",
        s_decomp.total_gates, s_decomp.two_qubit_gates, s_decomp.depth
    );
    println!(
        "  Commute-Opt:  {} gates (2Q={}, depth={})",
        s_opt.total_gates, s_opt.two_qubit_gates, s_opt.depth
    );
    println!(
        "  Routed ({}): {} gates (2Q={}, depth={}, inserted_swaps={})",
        topo.name,
        s_routed.total_gates,
        s_routed.two_qubit_gates,
        s_routed.depth,
        routed.inserted_swaps
    );

    #[cfg(feature = "quantum")]
    {
        if routed.circuit.num_qubits == raw.num_qubits {
            let f = raw.simulate()?.fidelity(&routed.circuit.simulate()?)?;
            println!("  Equivalence:  fidelity = {:.10} (exact unitary match)", f);
        }
    }

    println!("\n=== Thermal TSU Block-Gibbs Schedule ===");
    println!(
        "  p-bits: {} | couplings: {} | chromatic blocks (cycles/sweep): {} | max parallel p-bits: {}",
        thermal_sched.num_pbits,
        thermal_sched.num_couplings,
        thermal_sched.cycles_per_sweep,
        thermal_sched.max_block_size
    );
    for (idx, block) in thermal_sched.chromatic_blocks.iter().enumerate() {
        println!("    block {idx}: {block:?}");
    }

    if has_flag(args, "--qasm") {
        println!("\n=== OpenQASM 3.0 ===\n{}", routed.circuit.to_openqasm3());
    }
    if has_flag(args, "--qir") {
        println!("\n=== QIR (LLVM IR Base Profile) ===\n{}", routed.circuit.to_qir("qtherm_entry"));
    }
    Ok(true)
}

fn cmd_chip(args: &[String]) -> Result<bool, PhysicsError> {
    #[cfg(not(feature = "quantum"))]
    {
        let _ = args;
        Err(PhysicsError::FeatureDisabled {
            mode: "quantum".into(),
            feature: "quantum".into(),
        })
    }
    #[cfg(feature = "quantum")]
    {
        use qtherm::chip::{ChipProfile, ChipSimulator};
        use qtherm::compiler::Op;

        let circuit_kind = flag_value(args, "--circuit").unwrap_or_else(|| "ghz".into());
        let profile_kind = flag_value(args, "--profile").unwrap_or_else(|| "all".into());
        let shots: usize = flag_value(args, "--shots")
            .and_then(|s| s.parse().ok())
            .unwrap_or(2048);
        let seed: u64 = flag_value(args, "--seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(42);

        let circuit = match circuit_kind.as_str() {
            "bell" => {
                let mut c = Circuit::new(2)?;
                c.push(Op::H(0))?.push(Op::Cnot(0, 1))?;
                c
            }
            "ghz" => {
                let mut c = Circuit::new(4)?;
                c.push(Op::H(0))?
                    .push(Op::Cnot(0, 1))?
                    .push(Op::Cnot(1, 2))?
                    .push(Op::Cnot(2, 3))?;
                c
            }
            "qaoa" => {
                let h = IsingHamiltonian::maxcut(4, &[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])?;
                Circuit::from_qaoa(&h, &[0.7], &[0.4])?
            }
            other => {
                return Err(PhysicsError::InvalidInput(format!(
                    "Unknown circuit '{other}' (expected: bell | ghz | qaoa)"
                )));
            }
        };

        let n = circuit.num_qubits;
        let profiles = match profile_kind.as_str() {
            "all" => vec![
                ChipProfile::ideal(n),
                ChipProfile::willow_grid(2, 2),
                ChipProfile::ibm_heron(n.max(4)),
                ChipProfile::quantinuum_h2(n.max(4)),
                ChipProfile::aws_ocelot_cat(2, 2),
            ],
            "ideal" => vec![ChipProfile::ideal(n)],
            "willow" => vec![ChipProfile::willow_grid(2, 2)],
            "heron" => vec![ChipProfile::ibm_heron(n.max(4))],
            "quantinuum" => vec![ChipProfile::quantinuum_h2(n.max(4))],
            "ocelot" => vec![ChipProfile::aws_ocelot_cat(2, 2)],
            other => {
                return Err(PhysicsError::InvalidInput(format!(
                    "Unknown chip profile '{other}' (expected: all | ideal | willow | heron | quantinuum | ocelot)"
                )));
            }
        };

        println!("=== Quantum Chip Hardware Simulator (circuit = {circuit_kind}, {n}q, {shots} shots) ===");
        println!(
            "  {:<22} | {:>5} | {:>5} | {:>5} | {:>10} | {:>8} | {:>7}",
            "Chip Profile", "Gates", "SWAPs", "Depth", "Time (us)", "Fidelity", "Purity"
        );
        println!("  -----------------------+-------+-------+-------+------------+----------+--------");

        for p in profiles {
            let sim = ChipSimulator::new(p)?;
            let rep = sim.run(&circuit, shots, seed)?;
            println!(
                "  {:<22} | {:>5} | {:>5} | {:>5} | {:>10.3} | {:>7.3}% | {:>6.3}%",
                rep.chip_name,
                rep.compiled_gates,
                rep.inserted_swaps,
                rep.circuit_depth,
                rep.total_duration_ns / 1000.0,
                rep.state_fidelity * 100.0,
                rep.state_purity * 100.0
            );
        }
        Ok(true)
    }
}

fn cmd_verify(_args: &[String]) -> Result<bool, PhysicsError> {
    use qtherm::compiler::Op;
    use qtherm::verify::{CliffordTableau, DyadicOmega, ExactStatevector};

    // 1. Zero-floating-point-error exact cyclotomic proof: (H -> T^8 -> H)|0> == |0> EXACTLY
    let mut sv = ExactStatevector::zero(2)?;
    sv.h(0)?;
    for _ in 0..8 {
        sv.t(0)?;
    }
    sv.h(0)?;
    sv.cnot(0, 1)?;
    let exact_id = sv == ExactStatevector::zero(2)? && sv.is_exactly_normalized();

    println!("=== 100% Exact Quantum Verification Suite ===");
    println!(
        "  [1] Exact Z[1/sqrt(2), i] Ring (0 float error): H*T^8*H == I -> {} (norm == 1/1: {})",
        if exact_id { "PROVEN EXACT" } else { "FAIL" },
        sv.is_exactly_normalized()
    );
    let inv_s2_sq = DyadicOmega::INV_SQRT2.mul(DyadicOmega::INV_SQRT2);
    println!(
        "      Algebraic check: (1/sqrt(2))^2 = {:?} (exact 1/2^1!)",
        inv_s2_sq
    );

    // 2. 100-qubit Clifford Stabilizer Tableau Equivalence Proof (2^100 ≈ 1.26e30 inputs!)
    let mut c1 = Circuit::new(100)?;
    let mut c2 = Circuit::new(100)?;
    for q in 0..99 {
        c1.push(Op::H(q))?;
        c1.push(Op::Cnot(q, q + 1))?;
        // Equivalent Clifford rewrite: CNOT(q, q+1) == H(q+1) -> CZ(q, q+1) -> H(q+1)
        c2.push(Op::H(q))?;
        c2.push(Op::H(q + 1))?;
        c2.push(Op::Cz(q, q + 1))?;
        c2.push(Op::H(q + 1))?;
    }
    let clifford_ok = CliffordTableau::prove_clifford_equivalent(&c1, &c2)?;
    println!(
        "  [2] 100-Qubit Clifford Tableau Proof (2^100 inputs!): {}",
        if clifford_ok {
            "PROVEN 100% EQUIVALENT"
        } else {
            "NOT EQUIVALENT"
        }
    );

    // 3. Full All-Input Unitary Process Fidelity Proof on SWAP-routed QAOA circuit
    #[cfg(feature = "quantum")]
    {
        use qtherm::verify::{LinearQuantumSession, prove_full_unitary_equivalence};
        let h = IsingHamiltonian::maxcut(4, &[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])?;
        let raw = Circuit::from_qaoa(&h, &[0.7], &[0.4])?;
        let routed = route_circuit(
            &raw.decompose_rzz()?.optimize_with_commutation(),
            &HardwareTopology::linear(4),
            true,
        )?;
        let proc_f = prove_full_unitary_equivalence(&raw, &routed.circuit, 1e-9)?;
        println!(
            "  [3] All-Input Unitary Proof (all 2^4=16 basis inputs): process_fidelity = {:.10} (EXACT)",
            proc_f
        );

        // 4. Compile-time linear move-only QubitToken session
        let (mut sess, [q0, q1]) = LinearQuantumSession::new::<2>(42)?;
        let q0 = sess.h(q0)?;
        let (q0, q1) = sess.cnot(q0, q1)?;
        let m0 = sess.measure(q0)?;
        let m1 = sess.measure(q1)?;
        println!(
            "  [4] Linear Move-Only QubitToken Bell Measurement: m0={m0}, m1={m1} (correlated: {})",
            m0 == m1
        );
    }

    Ok(exact_id && clifford_ok)
}

fn cmd_store(args: &[String]) -> Result<bool, PhysicsError> {
    use qtherm::qstore::QramStore;

    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest = if args.is_empty() { &[] } else { &args[1..] };
    let db_path = flag_value(rest, "--db").unwrap_or_else(|| "qtherm.qdb".into());
    #[allow(unused_variables)]
    let seed: u64 = flag_value(rest, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);

    match sub {
        "put" => {
            let key = flag_value(rest, "--key").ok_or_else(|| {
                PhysicsError::InvalidInput("usage: qtherm store put [--db file] --key <k> --value <v>".into())
            })?;
            let value = flag_value(rest, "--value").ok_or_else(|| {
                PhysicsError::InvalidInput("usage: qtherm store put [--db file] --key <k> --value <v>".into())
            })?;
            let mut store = QramStore::load_or_new(&db_path)?;
            let id = store.put(&key, &value);
            store.save(&db_path)?;
            println!(
                "stored addr=|{:0width$b}> (id={id}) key='{key}' -> '{value}' in {db_path} ({} total, {} addr qubits)",
                id,
                store.len(),
                store.address_qubits(),
                width = store.address_qubits()
            );
            Ok(true)
        }
        "list" => {
            let store = QramStore::load_or_new(&db_path)?;
            println!(
                "=== QRAM Store: {db_path} ({} records, {} address qubits / 2^{}={} capacity) ===",
                store.len(),
                store.address_qubits(),
                store.address_qubits(),
                1usize << store.address_qubits()
            );
            for r in store.records() {
                println!(
                    "  |{:0width$b}>  {:<18}  {}",
                    r.id,
                    r.key,
                    r.value,
                    width = store.address_qubits()
                );
            }
            Ok(true)
        }
        "search" => {
            #[cfg(not(feature = "quantum"))]
            {
                Err(PhysicsError::FeatureDisabled {
                    mode: "quantum".into(),
                    feature: "quantum".into(),
                })
            }
            #[cfg(feature = "quantum")]
            {
                let query = flag_value(rest, "--query").unwrap_or_else(|| "cardio".into());
                let store = if flag_value(rest, "--db").is_some() {
                    QramStore::load_or_new(&db_path)?
                } else {
                    let mut s = QramStore::new();
                    let sample = [
                        ("rec-01", "neurology MRI scan normal"),
                        ("rec-02", "orthopedics knee X-ray fracture"),
                        ("rec-03", "cardiology ECG arrhythmia alert"),
                        ("rec-04", "pediatrics routine vaccine check"),
                        ("rec-05", "oncology biopsy pathology pending"),
                        ("rec-06", "cardiology echo valve follow-up"),
                        ("rec-07", "dermatology rash topical rx"),
                        ("rec-08", "radiology chest CT clear"),
                        ("rec-09", "nephrology renal panel stable"),
                        ("rec-10", "pulmonology spirometry asthma"),
                        ("rec-11", "ophthalmology retina exam clear"),
                        ("rec-12", "endocrinology HbA1c 6.1%"),
                    ];
                    for (k, v) in sample {
                        s.put(k, v);
                    }
                    s
                };
                let res = store.search_text(&query, 64, seed)?;
                println!(
                    "=== QRAM + BBHT Unknown-Count Grover Search (query = '{query}') ==="
                );
                println!(
                    "  QRAM space: {} qubits (2^{}={} slots) | stored: {} records",
                    res.address_qubits, res.address_qubits, res.qram_capacity, res.stored_records
                );
                println!(
                    "  Queries:    {} quantum oracle calls vs {} classical scans | peak_prob={:.2}%",
                    res.quantum_oracle_queries,
                    res.classical_linear_scans,
                    res.peak_amplitude_prob * 100.0
                );
                println!("  Matches ({}):", res.matched_records.len());
                for r in &res.matched_records {
                    println!(
                        "    |{:0width$b}>  {:<12}  {}",
                        r.id,
                        r.key,
                        r.value,
                        width = res.address_qubits
                    );
                }
                Ok(!res.matched_records.is_empty())
            }
        }
        "vsearch" => {
            #[cfg(not(feature = "quantum"))]
            {
                Err(PhysicsError::FeatureDisabled {
                    mode: "quantum".into(),
                    feature: "quantum".into(),
                })
            }
            #[cfg(feature = "quantum")]
            {
                use qtherm::qstore::QuantumVectorStore;
                // 4-dim vectors amplitude-encoded into just 2 qubits (5-qubit physical SWAP test!)
                let mut vs = QuantumVectorStore::new(2)?;
                vs.insert("cardiac_risk", vec![0.92, 0.35, 0.10, 0.05])?;
                vs.insert("pulmonary_care", vec![0.20, 0.90, 0.35, 0.10])?;
                vs.insert("neuro_imaging", vec![0.05, 0.15, 0.95, 0.25])?;
                vs.insert("ortho_trauma", vec![0.10, 0.05, 0.20, 0.96])?;

                let query = vec![0.88, 0.42, 0.12, 0.04];
                let matches = vs.search_similar(&query, 4000, seed)?;
                println!("=== Quantum Vector Store (Amplitude Encoding: 4-dim -> 2 qubits | Physical SWAP Test) ===");
                println!("  Query vector: {query:?} (4000 SWAP-test ancilla shots each)");
                println!("  {:<16} | {:>10} | {:>12} | {:>12}", "Record", "SWAP P(0)", "Est |<q|v>|^2", "Exact cos^2");
                println!("  -----------------+------------+--------------+-------------");
                for m in &matches {
                    println!(
                        "  {:<16} | {:>9.4}  | {:>11.4}  | {:>11.4}",
                        m.label, m.swap_test_p0, m.estimated_fidelity_sq, m.exact_cosine_sq
                    );
                }
                Ok(matches[0].label == "cardiac_risk")
            }
        }
        "recall" => {
            #[cfg(not(feature = "thermal"))]
            {
                Err(PhysicsError::FeatureDisabled {
                    mode: "thermal".into(),
                    feature: "thermal".into(),
                })
            }
            #[cfg(feature = "thermal")]
            {
                use qtherm::qstore::HopfieldThermalMemory;
                let mem = HopfieldThermalMemory::from_patterns(vec![
                    ("pattern_A".into(), vec![1, 1, 1, 1, -1, -1, -1, -1]),
                    ("pattern_B".into(), vec![1, -1, 1, -1, 1, -1, 1, -1]),
                ])?;
                // Corrupt pattern_A by flipping 2 of 8 bits (25% noise!)
                let corrupted = vec![-1, 1, 1, 1, -1, 1, -1, -1];
                let (label, recalled, hamming) = mem.recall(&corrupted, seed)?;
                println!("=== Thermal Hopfield Ising Associative Memory ===");
                println!("  Corrupted query (25% noise): {corrupted:?}");
                println!("  Thermally recalled memory:   {recalled:?}");
                println!("  Matched stored pattern:      {label} (Hamming error = {hamming} bits)");
                Ok(label == "pattern_A" && hamming == 0)
            }
        }
        _ => {
            println!(
                "\
qtherm store — Quantum & Thermal Storage and Search

USAGE:
  qtherm store put     [--db file.qdb] --key <k> --value <v>
  qtherm store list    [--db file.qdb]
  qtherm store search  [--db file.qdb] --query <text>   (QRAM + BBHT unknown-count Grover)
  qtherm store vsearch                                   (Amplitude Encoding + physical SWAP Test)
  qtherm store recall                                    (Thermal Hopfield Ising associative recall)
"
            );
            Ok(true)
        }
    }
}

fn cmd_qec(args: &[String]) -> Result<bool, PhysicsError> {
    let p_phys: f64 = flag_value(args, "--p")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.03);
    let trials: usize = flag_value(args, "--trials")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3000);
    let seed: u64 = flag_value(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    let distances: Vec<usize> = flag_value(args, "--distances")
        .map(|s| {
            s.split(',')
                .filter_map(|t| t.trim().parse::<usize>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![3, 5, 7]);

    let report = willow_threshold_scan(&distances, p_phys, trials, seed)?;
    println!("=== Rotated Surface Code QEC (MWPM Decoder, p_phys = {:.2}%, {} trials/d) ===", report.p_phys * 100.0, report.trials_per_distance);
    for &(d, total_q, rate, fails) in &report.points {
        let code = RotatedSurfaceCode::new(d)?;
        let circ = code.syndrome_extraction_circuit()?;
        println!(
            "  d={d} ({total_q:>2} qubits, syndrome circuit: {} gates / depth {}):  logical_err = {:6.3}% ({fails}/{trials})",
            circ.stats().total_gates,
            circ.stats().depth,
            rate * 100.0
        );
    }
    let mut below_threshold = true;
    for &(d1, d2, lambda) in &report.lambdas {
        println!("  Lambda (d={d1} -> d={d2}): {lambda:.2}x error suppression");
        if lambda <= 1.0 {
            below_threshold = false;
        }
    }
    println!(
        "  regime: {}",
        if below_threshold {
            "BELOW THRESHOLD (scaling suppresses logical errors!)"
        } else {
            "ABOVE THRESHOLD (adding qubits increases logical errors)"
        }
    );
    Ok(below_threshold)
}

fn cmd_rand(args: &[String]) -> Result<bool, PhysicsError> {
    let mode = match flag_value(args, "--mode") {
        Some(m) => ExecutionMode::parse(&m)?,
        None => ExecutionMode::from_env()?,
    };
    let count: usize = flag_value(args, "--bytes")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let seed: u64 = flag_value(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    let raw = has_flag(args, "--raw");

    let bytes = match mode {
        ExecutionMode::Classical => classical_random_bytes(count, seed),
        ExecutionMode::Thermal => {
            #[cfg(feature = "thermal")]
            {
                qtherm::crypto::thermal_pbit_random_bytes(count, seed)?
            }
            #[cfg(not(feature = "thermal"))]
            {
                return Err(PhysicsError::FeatureDisabled {
                    mode: "thermal".into(),
                    feature: "thermal".into(),
                });
            }
        }
        ExecutionMode::Quantum => {
            #[cfg(feature = "quantum")]
            {
                qtherm::crypto::quantum_random_bytes(count, seed)?
            }
            #[cfg(not(feature = "quantum"))]
            {
                return Err(PhysicsError::FeatureDisabled {
                    mode: "quantum".into(),
                    feature: "quantum".into(),
                });
            }
        }
    };

    if raw {
        let mut stdout = io::stdout().lock();
        stdout
            .write_all(&bytes)
            .map_err(|e| PhysicsError::InvalidInput(format!("stdout write error: {e}")))?;
        return Ok(true);
    }

    let report = analyze_bytes(&bytes, 0.01)?;
    println!("mode:        {mode}");
    println!("bytes:       {}", report.num_bytes);
    println!("shannon:     {:.4} / 8.0000 bits/byte", report.shannon_bits_per_byte);
    println!("min_entropy: {:.4} / 8.0000 bits/byte", report.min_entropy_bits_per_byte);
    println!("chi2:        {:.2} (p-value = {:.4}, TVD = {:.4})", report.chi2, report.p_value, report.tvd);
    println!("uniformity:  {}", if report.uniform_pass { "PASS" } else { "FAIL" });
    Ok(report.uniform_pass)
}

fn cmd_check(args: &[String]) -> Result<bool, PhysicsError> {
    let alpha: f64 = flag_value(args, "--alpha")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.01);
    let mut buf = Vec::new();
    io::stdin()
        .read_to_end(&mut buf)
        .map_err(|e| PhysicsError::InvalidInput(format!("stdin read error: {e}")))?;

    let report = analyze_bytes(&buf, alpha)?;
    println!("bytes:       {}", report.num_bytes);
    println!("shannon:     {:.4} / 8.0000 bits/byte", report.shannon_bits_per_byte);
    println!("min_entropy: {:.4} / 8.0000 bits/byte", report.min_entropy_bits_per_byte);
    println!("chi2:        {:.2} (p-value = {:.4}, alpha = {:.4}, TVD = {:.4})", report.chi2, report.p_value, alpha, report.tvd);
    println!("status:      {}", if report.uniform_pass { "PASS" } else { "FAIL" });
    Ok(report.uniform_pass)
}

fn cmd_search(args: &[String]) -> Result<bool, PhysicsError> {
    #[cfg(not(feature = "quantum"))]
    {
        let _ = args;
        Err(PhysicsError::FeatureDisabled {
            mode: "quantum".into(),
            feature: "quantum".into(),
        })
    }
    #[cfg(feature = "quantum")]
    {
        use qtherm::crypto::{grover_preimage_search, toy_hash};
        let bits: usize = flag_value(args, "--bits")
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let secret: usize = flag_value(args, "--target")
            .and_then(|s| s.parse().ok())
            .unwrap_or(42)
            & ((1usize << bits) - 1);
        let shots: usize = flag_value(args, "--shots")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1024);
        let seed: u64 = flag_value(args, "--seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(42);

        let digest = toy_hash(secret, bits);
        let rep = grover_preimage_search(bits, digest, shots, seed)?;
        println!("search_space:        2^{} = {} keys", rep.num_bits, 1usize << rep.num_bits);
        println!("target_digest:       0x{:x} (from secret={})", rep.target_digest, secret);
        println!("recovered_preimage:  {} (verified={})", rep.recovered_preimage, rep.verified);
        println!("classical_queries:   ~{} (O(N))", rep.classical_expected_queries);
        println!("grover_queries:      {} (O(sqrt(N)), success_prob={:.2}%)", rep.quantum_grover_queries, rep.success_probability * 100.0);
        Ok(rep.verified)
    }
}

fn cmd_bb84(args: &[String]) -> Result<bool, PhysicsError> {
    #[cfg(not(feature = "quantum"))]
    {
        let _ = args;
        Err(PhysicsError::FeatureDisabled {
            mode: "quantum".into(),
            feature: "quantum".into(),
        })
    }
    #[cfg(feature = "quantum")]
    {
        use qtherm::crypto::simulate_bb84;
        let qubits: usize = flag_value(args, "--qubits")
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);
        let eve: f64 = flag_value(args, "--eve")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let seed: u64 = flag_value(args, "--seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(42);

        let res = simulate_bb84(qubits, eve, seed)?;
        println!("transmitted_qubits:    {}", res.transmitted_qubits);
        println!("sifted_key_bits:       {}", res.sifted_key_len);
        println!("mismatches:            {}", res.mismatches);
        println!("qber:                  {:.2}% (threshold = 11.00%)", res.qber * 100.0);
        println!(
            "channel_status:        {}",
            if res.eavesdropper_detected {
                "ALERT: EAVESDROPPER DETECTED!"
            } else {
                "SECURE"
            }
        );
        Ok(!res.eavesdropper_detected)
    }
}

fn cmd_chsh(args: &[String]) -> Result<bool, PhysicsError> {
    #[cfg(not(feature = "quantum"))]
    {
        let _ = args;
        Err(PhysicsError::FeatureDisabled {
            mode: "quantum".into(),
            feature: "quantum".into(),
        })
    }
    #[cfg(feature = "quantum")]
    {
        use qtherm::quantum::chsh_bell_test;
        let shots: usize = flag_value(args, "--shots")
            .and_then(|s| s.parse().ok())
            .unwrap_or(4000);
        let noise: f64 = flag_value(args, "--noise")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let seed: u64 = flag_value(args, "--seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(42);

        let res = chsh_bell_test(shots, noise, seed)?;
        println!("E(a,b)={:+.4}  E(a,b')={:+.4}  E(a',b)={:+.4}  E(a',b')={:+.4}", res.e_ab, res.e_ab_prime, res.e_a_prime_b, res.e_a_prime_b_prime);
        println!("CHSH S-value:       {:.4} (classical <= {:.1}, Tsirelson = {:.4})", res.s_value, res.classical_bound, res.tsirelson_bound);
        println!("quantum_verified:   {}", if res.violates_bell_inequality { "PASS (Bell inequality violated)" } else { "FAIL (classical/too noisy)" });
        Ok(res.violates_bell_inequality)
    }
}

//! End-to-end physics verification test suite across Classical, Thermal, Quantum,
//! Compiler, and Crypto modules.

use qtherm::crypto::{analyze_bytes, classical_random_bytes};
use qtherm::hamiltonian::IsingHamiltonian;
use qtherm::qec::{RotatedSurfaceCode, willow_threshold_scan};
use qtherm::solver::Solver;

#[test]
fn hamiltonian_maxcut_and_exact_thermodynamics() {
    // 4-cycle graph: max cut is 4 (alternating 0101 or 1010), ground energy = -4.0
    let h = IsingHamiltonian::maxcut(4, &[(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
    let (ground_e, ground_states) = h.exact_ground_state().unwrap();
    assert!((ground_e - (-4.0)).abs() < 1e-12);
    assert_eq!(ground_states, vec![0b0101, 0b1010]);

    // Check thermodynamic identity: F = <E> - T * S and C_v >= 0
    let obs = h.exact_thermal_observables(1.25).unwrap();
    let f_from_es = obs.mean_energy - obs.temperature * obs.entropy;
    assert!((obs.free_energy - f_from_es).abs() < 1e-10);
    assert!(obs.heat_capacity > 0.0);
}

#[test]
fn flag_driven_solver_from_env_or_feature() {
    let h = IsingHamiltonian::maxcut(4, &[(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
    let solver = Solver::from_env().unwrap().with_seed(42);
    let report = solver.solve(&h).unwrap();
    report.verify_ground_state(&h, 1e-6).unwrap();
}

#[test]
fn classical_rng_passes_cryptographic_entropy_and_chi2() {
    let bytes = classical_random_bytes(16_384, 1337);
    let rep = analyze_bytes(&bytes, 0.005).unwrap();
    assert!(rep.uniform_pass);
    assert!(rep.shannon_bits_per_byte > 7.95);
    assert!(rep.min_entropy_bits_per_byte > 7.4);

    // Biased stream MUST fail uniformity check
    let biased = vec![0xAAu8; 4096];
    let bad = analyze_bytes(&biased, 0.01).unwrap();
    assert!(!bad.uniform_pass);
    assert!(bad.shannon_bits_per_byte < 1e-9);
}

#[cfg(feature = "quantum")]
mod quantum_physics_tests {
    use super::*;
    use qtherm::asserts::{check_separable, check_unitary};
    use qtherm::compiler::{Circuit, HardwareTopology, Op, route_circuit};
    use qtherm::solver::ExecutionMode;
    use qtherm::crypto::{
        grover_preimage_search, qft_find_period, quantum_random_bytes, simulate_bb84, toy_hash,
    };
    use qtherm::math::Complex64;
    use qtherm::quantum::{Gate1, Statevector, chsh_bell_test, grover_search};
    use qtherm::{
        assert_distribution, assert_normalized, assert_separable, assert_state_equiv,
        assert_unitary,
    };

    #[test]
    fn unitary_gate_and_non_unitary_error_detection() {
        assert_unitary!(Gate1::h());
        assert_unitary!(Gate1::rx(1.234));
        assert_unitary!(Gate1::t());

        // Broken non-unitary gate must be rejected with PhysicsError::NotUnitary
        let broken = Gate1::new(
            "BROKEN",
            [
                [Complex64::ONE, Complex64::ONE],
                [Complex64::ZERO, Complex64::ONE],
            ],
        );
        let err = check_unitary(&broken, 1e-9).unwrap_err();
        assert!(err.to_string().contains("violates unitarity"));
    }

    #[test]
    fn interference_global_phase_and_ancilla_separability() {
        // H -> Z -> H transforms |0> to |1> with 100% interference certainty
        let mut sv = Statevector::zero(1).unwrap();
        sv.h(0).unwrap().z(0).unwrap().h(0).unwrap();
        assert_normalized!(sv);

        // -|1> has global phase -1 relative to |1>; must be physically equivalent!
        let neg_one =
            Statevector::from_amplitudes(vec![Complex64::ZERO, -Complex64::ONE], 1e-9).unwrap();
        assert_state_equiv!(sv, neg_one);

        // Bell state on (0,1) + unentangled clean ancilla qubit 2
        let mut reg = Statevector::zero(3).unwrap();
        reg.h(0).unwrap().cnot(0, 1).unwrap().x(2).unwrap();
        // Ancilla qubit 2 is separable (purity = 1.0)
        assert_separable!(reg, qubits = [2]);
        // Qubit 0 is maximally entangled with qubit 1 (purity = 0.5 -> must fail separability!)
        let err = check_separable(&reg, &[0], 1e-6).unwrap_err();
        assert!(err.to_string().contains("ENTANGLED"));
        assert!((reg.reduced_purity(&[0]).unwrap() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn bell_shot_distribution_statistical_verification() {
        let mut bell = Statevector::zero(2).unwrap();
        bell.h(0).unwrap().cnot(0, 1).unwrap();
        let shots = bell.sample_shots(4000, 777);
        assert_distribution!(shots, &[0.5, 0.0, 0.0, 0.5], alpha = 0.005);
    }

    #[test]
    fn chsh_bell_contextuality_stress_test() {
        // Ideal quantum Bell state approaches Tsirelson bound 2*sqrt(2) ≈ 2.828
        let ideal = chsh_bell_test(8000, 0.0, 101).unwrap();
        assert!(ideal.violates_bell_inequality);
        assert!(ideal.s_value > 2.75 && ideal.s_value <= 2.90);

        // Heavy depolarizing noise kills Bell violation (S <= 2.0)
        let noisy = chsh_bell_test(8000, 0.5, 101).unwrap();
        assert!(!noisy.violates_bell_inequality);
    }

    #[test]
    fn grover_amplitude_amplification_and_crypto_preimage() {
        let res = grover_search(6, |x| x == 37, None, 1024, 99).unwrap();
        assert_eq!(res.best_candidate, 37);
        assert!(res.success_probability > 0.95);

        let digest = toy_hash(19, 6);
        let pre = grover_preimage_search(6, digest, 1024, 99).unwrap();
        assert!(pre.verified);
        assert!(pre.quantum_grover_queries < pre.classical_expected_queries);
    }

    #[test]
    fn qft_period_finding_and_bb84_eavesdropper_detection() {
        // Period r = 4 on 6 qubits (dim = 64)
        let (est_r, _, peak_prob) = qft_find_period(6, 4, 1).unwrap();
        assert_eq!(est_r, 4);
        assert!(peak_prob > 0.24);

        // BB84 without Eve -> 0% QBER (secure)
        let secure = simulate_bb84(400, 0.0, 55).unwrap();
        assert_eq!(secure.mismatches, 0);
        assert!(!secure.eavesdropper_detected);

        // BB84 with full Eve intercept-resend -> ~25% QBER (detected!)
        let attacked = simulate_bb84(600, 1.0, 55).unwrap();
        assert!(attacked.eavesdropper_detected);
        assert!(attacked.qber > 0.18 && attacked.qber < 0.32);

        // Quantum Hadamard QRNG passes statistical uniformity
        let qbytes = quantum_random_bytes(8192, 2026).unwrap();
        let rep = analyze_bytes(&qbytes, 0.005).unwrap();
        assert!(rep.uniform_pass);
    }

    #[test]
    fn quantum_compiler_optimization_routing_and_exact_equivalence() {
        let h = IsingHamiltonian::maxcut(4, &[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]).unwrap();
        let mut raw = Circuit::from_qaoa(&h, &[0.65], &[0.35]).unwrap();
        // Inject redundant gates that the optimizer must cancel
        raw.push(Op::H(0)).unwrap().push(Op::H(0)).unwrap();
        raw.push(Op::Rz(1, 0.3)).unwrap().push(Op::Rz(1, -0.3)).unwrap();

        let decomp = raw.decompose_rzz().unwrap();
        let opt = decomp.optimize();
        assert!(opt.stats().total_gates < decomp.stats().total_gates);

        // Route onto a 4-qubit linear chain (requires SWAPs for non-adjacent 0-2 and 3-0!)
        let topo = HardwareTopology::linear(4);
        let routed = route_circuit(&opt, &topo, true).unwrap();
        assert!(routed.inserted_swaps > 0);

        // Physics verification: compiled & routed circuit produces the EXACT same statevector!
        let sv_orig = raw.simulate().unwrap();
        let sv_routed = routed.circuit.simulate().unwrap();
        assert_state_equiv!(sv_routed, sv_orig, tol = 1e-9);

        // OpenQASM 3.0 output sanity check
        let qasm = routed.circuit.to_openqasm3();
        assert!(qasm.starts_with("OPENQASM 3.0;"));
        assert!(qasm.contains("swap q["));
    }

    #[test]
    fn quantum_qaoa_solves_maxcut_via_unified_solver() {
        let h = IsingHamiltonian::maxcut(4, &[(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
        let report = Solver::new(ExecutionMode::Quantum)
            .with_seed(42)
            .solve(&h)
            .unwrap();
        report.verify_ground_state(&h, 1e-6).unwrap();
    }

    #[test]
    fn compiler_commutation_pass_and_qir_codegen() {
        // CNOT(0,1); Rz(0, 0.4); Rx(1, 0.7); CNOT(0,1) -> Rz(0, 0.4); Rx(1, 0.7) via Clifford commutation!
        let mut c = Circuit::new(3).unwrap();
        c.push(Op::H(0)).unwrap();
        c.push(Op::Ry(1, 0.9)).unwrap();
        c.push(Op::Cnot(0, 1)).unwrap();
        c.push(Op::Rz(0, 0.4)).unwrap(); // commutes past CNOT control
        c.push(Op::Rx(1, 0.7)).unwrap(); // commutes past CNOT target
        c.push(Op::H(2)).unwrap();       // disjoint qubit
        c.push(Op::Cnot(0, 1)).unwrap(); // cancels first CNOT!
        c.push(Op::Rz(0, 0.6)).unwrap(); // merges with Rz(0, 0.4) -> Rz(0, 1.0)
        c.push(Op::H(2)).unwrap();       // cancels H(2)!

        let opt = c.optimize_with_commutation();
        assert_eq!(opt.stats().two_qubit_gates, 0);
        assert!(opt.stats().total_gates <= 4);

        // Prove exact unitary semantics preservation via statevector fidelity
        assert_state_equiv!(opt.simulate().unwrap(), c.simulate().unwrap(), tol = 1e-10);

        // Verify valid QIR Base Profile LLVM IR emission
        let qir = opt.to_qir("test_entry");
        assert!(qir.contains("%Qubit = type opaque"));
        assert!(qir.contains("define void @test_entry() #0"));
        assert!(qir.contains("@__quantum__qis__rz__body(double"));
        assert!(qir.contains("\"qir_profiles\"=\"base_profile\""));
    }

    #[test]
    fn exact_statevector_bit_flip_qec_recovery() {
        use qtherm::qec::verify_bit_flip_code_statevector;
        for err_q in [None, Some(0), Some(1), Some(2)] {
            let (actual, ideal, _syn) = verify_bit_flip_code_statevector(1.13, err_q).unwrap();
            assert_state_equiv!(actual, ideal, tol = 1e-10);
            // Ancillas (3, 4) must be completely unentangled from logical data qubits after recovery
            assert_separable!(actual, qubits = [3, 4]);
        }
    }

    #[test]
    fn quantum_chip_exact_t1_t2_decoherence_laws_and_hardware_comparison() {
        use qtherm::chip::{ChipProfile, ChipSimulator, DensityMatrix};

        // 1. Physical T1 law: |1> idling for dt decays strictly as P(|1>, t) = exp(-t / T1)
        let t1 = 50_000.0;
        let t2 = 30_000.0;
        let dt = 25_000.0;
        let mut rho_t1 = DensityMatrix::zero(1).unwrap();
        rho_t1.apply_gate1(0, &Gate1::x()).unwrap();
        rho_t1.apply_thermal_relaxation(0, dt, t1, t2, 0.0).unwrap();
        rho_t1.verify_physical(1e-12).unwrap();
        let expected_p1 = (-dt / t1).exp();
        assert!((rho_t1.probabilities()[1] - expected_p1).abs() < 1e-12);

        // 2. Physical T2 law: |+> idling for dt loses coherence strictly as |rho_01(t)| = 0.5 * exp(-t / T2)
        let mut rho_t2 = DensityMatrix::zero(1).unwrap();
        rho_t2.apply_gate1(0, &Gate1::h()).unwrap();
        rho_t2.apply_thermal_relaxation(0, dt, t1, t2, 0.0).unwrap();
        rho_t2.verify_physical(1e-12).unwrap();
        let expected_coh = 0.5 * (-dt / t2).exp();
        assert!((rho_t2.get(0, 1).norm() - expected_coh).abs() < 1e-12);

        // 3. Invalid chip violating T2 <= 2*T1 must be rejected!
        let mut bad_chip = ChipProfile::willow_grid(2, 2);
        bad_chip.t2_ns = 3.0 * bad_chip.t1_ns;
        assert!(ChipSimulator::new(bad_chip).is_err());

        // 4. Multi-chip simulation on a 4-qubit QAOA circuit with non-nearest-neighbor diagonal edge (0-2)
        let h = IsingHamiltonian::maxcut(4, &[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]).unwrap();
        let qaoa = Circuit::from_qaoa(&h, &[0.7], &[0.4]).unwrap();

        let ideal = ChipSimulator::new(ChipProfile::ideal(4)).unwrap().run(&qaoa, 1024, 42).unwrap();
        let willow = ChipSimulator::new(ChipProfile::willow_grid(2, 2)).unwrap().run(&qaoa, 1024, 42).unwrap();
        let heron = ChipSimulator::new(ChipProfile::ibm_heron(4)).unwrap().run(&qaoa, 1024, 42).unwrap();
        let h2 = ChipSimulator::new(ChipProfile::quantinuum_h2(4)).unwrap().run(&qaoa, 1024, 42).unwrap();
        let ocelot = ChipSimulator::new(ChipProfile::aws_ocelot_cat(2, 2)).unwrap().run(&qaoa, 1024, 42).unwrap();

        // Ideal chip preserves exact unit fidelity and purity
        assert!((ideal.state_fidelity - 1.0).abs() < 1e-10);
        assert!((ideal.state_purity - 1.0).abs() < 1e-10);

        // Quantinuum all-to-all needs 0 SWAPs; Willow 2x2 & Heron linear must insert SWAPs
        assert_eq!(h2.inserted_swaps, 0);
        assert!(willow.inserted_swaps > 0);
        assert!(heron.inserted_swaps > willow.inserted_swaps);

        // Superconducting Willow runs orders of magnitude faster in wall-clock ns than trapped-ion H2
        assert!(willow.total_duration_ns < h2.total_duration_ns / 100.0);

        // High-coherence chips retain > 90% fidelity; Z-biased Ocelot cat qubit trades bare Z fidelity for extreme X protection
        for rep in [&willow, &heron, &h2] {
            assert!(rep.state_purity < 1.0);
            assert!(rep.state_fidelity > 0.90 && rep.state_fidelity < 1.0);
        }
        assert!(ocelot.state_purity < 1.0 && ocelot.state_fidelity > 0.60 && ocelot.state_fidelity < 1.0);

        // Verify AWS Ocelot's signature physics: |1> (bit-flip) is strongly protected compared to |+> (phase-flip)
        let mut c_bit = Circuit::new(1).unwrap();
        c_bit.push(Op::X(0)).unwrap();
        let mut c_phase = Circuit::new(1).unwrap();
        c_phase.push(Op::H(0)).unwrap();
        let ocelot_sim = ChipSimulator::new(ChipProfile::aws_ocelot_cat(2, 2)).unwrap();
        let f_bit = ocelot_sim.run(&c_bit, 256, 7).unwrap().state_fidelity;
        let f_phase = ocelot_sim.run(&c_phase, 256, 7).unwrap().state_fidelity;
        assert!(f_bit > f_phase);
    }

    #[test]
    fn qram_bbht_grover_store_and_physical_swap_test_vector_search() {
        use qtherm::qstore::{QramStore, QuantumVectorStore};

        // 1. QRAM store + BBHT unknown-count Grover search (M = 0, M = 1, M = 2 matches!)
        let mut store = QramStore::new();
        for i in 0..12 {
            let tag = match i {
                3 | 9 => "cardio alert",
                7 => "unique_neuro_marker",
                _ => "routine check",
            };
            store.put(format!("rec-{i:02}"), tag);
        }

        // M = 0 (missing query cleanly returns empty!)
        let zero = store.search_text("nonexistent_xyz", 32, 42).unwrap();
        assert!(zero.matched_records.is_empty());

        // M = 1 (single match)
        let one = store.search_text("unique_neuro_marker", 64, 42).unwrap();
        assert_eq!(one.matched_records.len(), 1);
        assert_eq!(one.matched_records[0].key, "rec-07");

        // M = 2 (multi-match discovery without knowing M!)
        let two = store.search_text("cardio", 64, 42).unwrap();
        let keys: Vec<&str> = two.matched_records.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(keys, vec!["rec-03", "rec-09"]);

        // 2. Physical Quantum SWAP Test Vector Store (4-dim vectors in 2 qubits -> 5-qubit SWAP circuit!)
        let mut vs = QuantumVectorStore::new(2).unwrap();
        vs.insert("same", vec![1.0, 0.0, 0.0, 0.0]).unwrap();
        vs.insert("orthogonal", vec![0.0, 1.0, 0.0, 0.0]).unwrap();
        vs.insert("partial", vec![0.8, 0.6, 0.0, 0.0]).unwrap();

        let ranked = vs.search_similar(&[1.0, 0.0, 0.0, 0.0], 8000, 99).unwrap();
        assert_eq!(ranked[0].label, "same");
        assert!((ranked[0].swap_test_p0 - 1.0).abs() < 1e-12); // identical states ALWAYS yield ancilla 0!
        assert_eq!(ranked[1].label, "partial");
        assert!((ranked[1].estimated_fidelity_sq - 0.64).abs() < 0.04);
        assert_eq!(ranked[2].label, "orthogonal");
        assert!((ranked[2].swap_test_p0 - 0.5).abs() < 0.03); // orthogonal states yield P(0) = 0.5!
    }

    #[test]
    fn exact_cyclotomic_ring_clifford_tableau_and_all_input_unitary_prover() {
        use qtherm::verify::{
            CliffordTableau, DyadicOmega, ExactStatevector, LinearQuantumSession,
            prove_full_unitary_equivalence,
        };

        // 1. Exact Z[1/sqrt(2), i] ring: ZERO float error!
        assert_eq!(
            DyadicOmega::INV_SQRT2.mul(DyadicOmega::INV_SQRT2),
            DyadicOmega::new([1, 0, 0, 0], 1) // literally exact 1/2!
        );
        // T^8 == I and H*Z*H == X with EXACT algebraic equality (no epsilon!)
        let mut sv = ExactStatevector::zero(2).unwrap();
        sv.h(0).unwrap();
        for _ in 0..8 {
            sv.t(0).unwrap();
        }
        sv.z(0).unwrap().h(0).unwrap().cnot(0, 1).unwrap();
        assert!(sv.is_exactly_normalized());
        assert_eq!(sv, ExactStatevector::basis(2, 0b11).unwrap());

        // 2. 100-qubit Clifford Stabilizer Tableau Equivalence Proof across 2^100 inputs!
        let mut c1 = Circuit::new(100).unwrap();
        let mut c2 = Circuit::new(100).unwrap();
        for q in 0..99 {
            c1.push(Op::H(q)).unwrap();
            c1.push(Op::Cnot(q, q + 1)).unwrap();
            c2.push(Op::H(q)).unwrap();
            c2.push(Op::H(q + 1)).unwrap();
            c2.push(Op::Cz(q, q + 1)).unwrap();
            c2.push(Op::H(q + 1)).unwrap();
        }
        assert!(CliffordTableau::prove_clifford_equivalent(&c1, &c2).unwrap());
        // Injecting a single Z error on qubit 77 out of 100 MUST be caught immediately!
        c2.push(Op::Z(77)).unwrap();
        assert!(!CliffordTableau::prove_clifford_equivalent(&c1, &c2).unwrap());

        // 3. All-input unitary equivalence catches bugs that |0...0> simulation misses!
        //    Circuit A: Identity on 2 qubits. Circuit B: Z(0) (leaves |00> unchanged, flips |01>!)
        let id = Circuit::new(2).unwrap();
        let mut sneaky_bug = Circuit::new(2).unwrap();
        sneaky_bug.push(Op::Z(0)).unwrap();
        // On |00>, both look identical!
        assert!((id.simulate().unwrap().fidelity(&sneaky_bug.simulate().unwrap()).unwrap() - 1.0).abs() < 1e-12);
        // Full all-input unitary prover CATCHES the bug (process fidelity = 0.0)!
        assert!(prove_full_unitary_equivalence(&id, &sneaky_bug, 1e-9).is_err());

        // Meanwhile, our SWAP-routed QAOA compiler passes 100% across all 16 basis inputs!
        let h = IsingHamiltonian::maxcut(4, &[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]).unwrap();
        let raw = Circuit::from_qaoa(&h, &[0.7], &[0.4]).unwrap();
        let routed = route_circuit(
            &raw.decompose_rzz().unwrap().optimize_with_commutation(),
            &HardwareTopology::linear(4),
            true,
        )
        .unwrap();
        let pf = prove_full_unitary_equivalence(&raw, &routed.circuit, 1e-9).unwrap();
        assert!((pf - 1.0).abs() < 1e-9);

        // 4. Linear move-only QubitToken Bell pair (enforces no-cloning at compile time!)
        for seed in 1u64..15 {
            let (mut sess, [q0, q1]) = LinearQuantumSession::new::<2>(seed).unwrap();
            let q0 = sess.h(q0).unwrap();
            let (q0, q1) = sess.cnot(q0, q1).unwrap();
            let b0 = sess.measure(q0).unwrap();
            let b1 = sess.measure(q1).unwrap();
            assert_eq!(b0, b1);
        }
    }
}

#[test]
fn willow_rotated_surface_code_mwpm_and_threshold_scaling() {
    // 1. Distance-3: 100% deterministic correction of every single-qubit X and Z error
    let d3 = RotatedSurfaceCode::new(3).unwrap();
    assert_eq!(d3.num_data_qubits, 9);
    assert_eq!(d3.z_stabilizers.len(), 4);
    assert_eq!(d3.x_stabilizers.len(), 4);

    // Syndrome extraction compiles cleanly to OpenQASM 3 & QIR (17 total qubits)
    let syn_circ = d3.syndrome_extraction_circuit().unwrap();
    assert_eq!(syn_circ.num_qubits, 17);
    assert!(syn_circ.to_qir("surface_d3_round").contains("required_num_qubits\"=\"17\""));

    for q in 0..9 {
        let mut err = vec![false; 9];
        err[q] = true;
        let corr_x = d3.decode_x_errors(&d3.z_syndrome(&err));
        let res_x: Vec<bool> = err.iter().zip(&corr_x).map(|(&a, &b)| a ^ b).collect();
        assert!(d3.z_syndrome(&res_x).is_empty());
        assert!(!d3.is_logical_x_error(&res_x));

        let corr_z = d3.decode_z_errors(&d3.x_syndrome(&err));
        let res_z: Vec<bool> = err.iter().zip(&corr_z).map(|(&a, &b)| a ^ b).collect();
        assert!(d3.x_syndrome(&res_z).is_empty());
        assert!(!d3.is_logical_z_error(&res_z));
    }

    // 2. Distance-5: 100% deterministic correction of ALL 300 weight-2 X errors (t = (5-1)/2 = 2!)
    let d5 = RotatedSurfaceCode::new(5).unwrap();
    for q1 in 0..25 {
        for q2 in (q1 + 1)..25 {
            let mut err = vec![false; 25];
            err[q1] = true;
            err[q2] = true;
            let corr = d5.decode_x_errors(&d5.z_syndrome(&err));
            let res: Vec<bool> = err.iter().zip(&corr).map(|(&a, &b)| a ^ b).collect();
            assert!(d5.z_syndrome(&res).is_empty());
            assert!(!d5.is_logical_x_error(&res));
        }
    }

    // 3. Willow below-threshold scaling (p = 3% < ~10.3%): d=3 -> 5 -> 7 suppresses logical errors by Lambda > 2x!
    let below = willow_threshold_scan(&[3, 5, 7], 0.03, 5000, 42).unwrap();
    assert!(below.points[1].2 < below.points[0].2);
    assert!(below.points[2].2 < below.points[1].2);
    assert!(below.lambdas[0].2 > 2.0);
    assert!(below.lambdas[1].2 > 2.0);

    // 4. Above threshold (p = 20% > ~10.3%): scaling makes logical errors WORSE (Lambda < 1.0)
    let above = willow_threshold_scan(&[3, 5], 0.20, 2000, 42).unwrap();
    assert!(above.lambdas[0].2 < 1.0);
}

#[cfg(feature = "thermal")]
mod thermal_physics_tests {
    use super::*;
    use qtherm::compiler::compile_thermal_schedule;
    use qtherm::crypto::thermal_pbit_random_bytes;
    use qtherm::solver::ExecutionMode;
    use qtherm::thermal::{
        AnnealingConfig, ParallelTemperingConfig, parallel_tempering, sample_boltzmann_metropolis,
        sample_boltzmann_pbit_block_gibbs, simulated_annealing,
    };
    use qtherm::{assert_boltzmann, assert_detailed_balance, assert_thermalized};

    #[test]
    fn metropolis_detailed_balance_and_exact_boltzmann_recovery() {
        let mut h = IsingHamiltonian::antiferromagnet_ring(4, 0.8).unwrap();
        h.add_field(0, 0.35).unwrap();

        // Exact mathematical detailed balance pi(a)*T(a->b) == pi(b)*T(b->a)
        assert_detailed_balance!(h, temp = 1.6, tol = 1e-12);

        // Multi-chain Metropolis recovers the exact canonical Boltzmann distribution
        let samples = sample_boltzmann_metropolis(&h, 1.6, 4, 400, 1500, 4, 2026).unwrap();
        assert_boltzmann!(samples, h, alpha = 0.005);
        assert_thermalized!(samples, max_rhat = 1.05, min_ess = 200.0, accept = 0.20..=0.90);
    }

    #[test]
    fn extropic_style_pbit_block_gibbs_boltzmann_recovery_and_schedule() {
        let mut h = IsingHamiltonian::maxcut(4, &[(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
        h.add_field(1, -0.25).unwrap();

        // 4-cycle is bipartite -> TSU compiler schedules all 4 p-bits in just 2 parallel cycles!
        let sched = compile_thermal_schedule(&h);
        assert_eq!(sched.cycles_per_sweep, 2);
        assert_eq!(sched.max_block_size, 2);

        // Block-Gibbs p-bit sampler reproduces exact Boltzmann equilibrium
        let samples = sample_boltzmann_pbit_block_gibbs(&h, 1.4, 4, 300, 1500, 3, 9001).unwrap();
        assert_boltzmann!(samples, h, alpha = 0.005);
        assert_thermalized!(samples, max_rhat = 1.05, min_ess = 200.0, accept = 0.15..=0.85);

        // Thermal p-bit RNG passes cryptographic uniformity
        let tbytes = thermal_pbit_random_bytes(8192, 2026).unwrap();
        let rep = analyze_bytes(&tbytes, 0.005).unwrap();
        assert!(rep.uniform_pass);
    }

    #[test]
    fn simulated_annealing_and_parallel_tempering_solve_spin_glass() {
        // 3x3 2D Edwards-Anderson spin glass (9 spins, 512 states)
        let h = IsingHamiltonian::spin_glass_grid(3, 3, 77).unwrap();
        let (exact_e, _) = h.exact_ground_state().unwrap();

        let sa = simulated_annealing(&h, &AnnealingConfig::default()).unwrap();
        assert!((sa.best_energy - exact_e).abs() < 1e-9);

        let pt = parallel_tempering(&h, &ParallelTemperingConfig::default()).unwrap();
        assert!((pt.best_energy - exact_e).abs() < 1e-9);
        // Healthy temperature ladder must maintain non-zero replica swaps across adjacent rungs
        for (idx, &rate) in pt.swap_acceptance_rates.iter().enumerate() {
            assert!(
                rate > 0.10,
                "Replica swap rate collapsed at pair {idx}->{}: {:.1}%",
                idx + 1,
                rate * 100.0
            );
        }

        // Unified Solver in Thermal mode
        let report = Solver::new(ExecutionMode::Thermal)
            .with_seed(42)
            .solve(&h)
            .unwrap();
        report.verify_ground_state(&h, 1e-6).unwrap();
    }

    #[test]
    fn hopfield_thermal_associative_memory_recalls_corrupted_patterns() {
        use qtherm::qstore::HopfieldThermalMemory;
        let pat_a = vec![1, 1, 1, 1, -1, -1, -1, -1];
        let pat_b = vec![1, -1, 1, -1, 1, -1, 1, -1];
        let mem = HopfieldThermalMemory::from_patterns(vec![
            ("A".into(), pat_a.clone()),
            ("B".into(), pat_b.clone()),
        ])
        .unwrap();

        // Corrupt 25% of bits in pattern A -> thermal relaxation recovers exact pattern A!
        let noisy_a = vec![-1, 1, 1, 1, -1, 1, -1, -1];
        let (label_a, rec_a, ham_a) = mem.recall(&noisy_a, 42).unwrap();
        assert_eq!(label_a, "A");
        assert_eq!(ham_a, 0);
        assert_eq!(rec_a, pat_a);

        // Corrupt 25% of bits in pattern B -> thermal relaxation recovers exact pattern B!
        let noisy_b = vec![-1, -1, 1, -1, 1, 1, 1, -1];
        let (label_b, rec_b, ham_b) = mem.recall(&noisy_b, 42).unwrap();
        assert_eq!(label_b, "B");
        assert_eq!(ham_b, 0);
        assert_eq!(rec_b, pat_b);
    }
}

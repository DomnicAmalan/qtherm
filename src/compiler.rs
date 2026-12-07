//! Quantum & Thermal Compiler Pipeline:
//! - Typed Quantum Circuit IR (`Circuit`, `Op`)
//! - Semantics-preserving optimization passes (self-inverse cancellation, rotation merging)
//! - Hardware topology routing (BFS shortest-path SWAP insertion for 2D grids / linear chips)
//! - OpenQASM 3.0 emission & exact unitary/statevector equivalence verification
//! - Thermal Block-Gibbs / TSU hardware schedule compiler (chromatic coloring + parallel cycles)

use std::collections::VecDeque;
use std::f64::consts::TAU;

use crate::error::PhysicsError;
use crate::hamiltonian::IsingHamiltonian;

#[cfg(feature = "quantum")]
use crate::quantum::Statevector;

/// Quantum circuit IR instruction.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    H(usize),
    X(usize),
    Y(usize),
    Z(usize),
    Rx(usize, f64),
    Ry(usize, f64),
    Rz(usize, f64),
    Cnot(usize, usize),
    Cz(usize, usize),
    Rzz(usize, usize, f64),
    Swap(usize, usize),
}

impl Op {
    pub fn qubits(&self) -> Vec<usize> {
        match *self {
            Self::H(q)
            | Self::X(q)
            | Self::Y(q)
            | Self::Z(q)
            | Self::Rx(q, _)
            | Self::Ry(q, _)
            | Self::Rz(q, _) => vec![q],
            Self::Cnot(a, b) | Self::Cz(a, b) | Self::Rzz(a, b, _) | Self::Swap(a, b) => {
                vec![a, b]
            }
        }
    }

    pub fn is_two_qubit(&self) -> bool {
        matches!(
            self,
            Self::Cnot(_, _) | Self::Cz(_, _) | Self::Rzz(_, _, _) | Self::Swap(_, _)
        )
    }

    fn remap(&self, map: &[usize]) -> Self {
        match *self {
            Self::H(q) => Self::H(map[q]),
            Self::X(q) => Self::X(map[q]),
            Self::Y(q) => Self::Y(map[q]),
            Self::Z(q) => Self::Z(map[q]),
            Self::Rx(q, t) => Self::Rx(map[q], t),
            Self::Ry(q, t) => Self::Ry(map[q], t),
            Self::Rz(q, t) => Self::Rz(map[q], t),
            Self::Cnot(a, b) => Self::Cnot(map[a], map[b]),
            Self::Cz(a, b) => Self::Cz(map[a], map[b]),
            Self::Rzz(a, b, t) => Self::Rzz(map[a], map[b], t),
            Self::Swap(a, b) => Self::Swap(map[a], map[b]),
        }
    }
}

/// Quantum Circuit Intermediate Representation (IR).
#[derive(Debug, Clone)]
pub struct Circuit {
    pub num_qubits: usize,
    pub ops: Vec<Op>,
}

/// Summary statistics for compiled circuits (depth, 1Q/2Q gate counts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CircuitStats {
    pub num_qubits: usize,
    pub total_gates: usize,
    pub single_qubit_gates: usize,
    pub two_qubit_gates: usize,
    pub depth: usize,
}

impl Circuit {
    pub fn new(num_qubits: usize) -> Result<Self, PhysicsError> {
        if num_qubits == 0 {
            return Err(PhysicsError::InvalidInput(
                "Circuit must have at least 1 qubit".into(),
            ));
        }
        Ok(Self {
            num_qubits,
            ops: Vec::new(),
        })
    }

    pub fn push(&mut self, op: Op) -> Result<&mut Self, PhysicsError> {
        let qs = op.qubits();
        for &q in &qs {
            if q >= self.num_qubits {
                return Err(PhysicsError::QubitOutOfRange {
                    qubit: q,
                    num_qubits: self.num_qubits,
                });
            }
        }
        if qs.len() == 2 && qs[0] == qs[1] {
            return Err(PhysicsError::DuplicateQubit { qubit: qs[0] });
        }
        self.ops.push(op);
        Ok(self)
    }

    /// Lowers a QAOA Ising ansatz into an explicit gate-level `Circuit` IR
    /// using exact `RZ(2 * gamma * h_i)`, `RZZ(2 * gamma * J_ij)`, and `RX(2 * beta)` gates.
    pub fn from_qaoa(
        h: &IsingHamiltonian,
        gammas: &[f64],
        betas: &[f64],
    ) -> Result<Self, PhysicsError> {
        if gammas.len() != betas.len() || gammas.is_empty() {
            return Err(PhysicsError::InvalidInput(
                "QAOA gammas and betas must be non-empty and have equal length".into(),
            ));
        }
        let n = h.num_spins();
        let mut c = Self::new(n)?;
        for q in 0..n {
            c.push(Op::H(q))?;
        }
        for (&gamma, &beta) in gammas.iter().zip(betas) {
            for (i, &hi) in h.fields().iter().enumerate() {
                if hi.abs() > 1e-12 {
                    c.push(Op::Rz(i, 2.0 * gamma * hi))?;
                }
            }
            for &(u, v, j) in h.couplings() {
                if j.abs() > 1e-12 {
                    c.push(Op::Rzz(u, v, 2.0 * gamma * j))?;
                }
            }
            for q in 0..n {
                c.push(Op::Rx(q, 2.0 * beta))?;
            }
        }
        Ok(c)
    }

    /// Decomposes `RZZ(a, b, theta)` into native `CNOT(a, b) -> RZ(b, theta) -> CNOT(a, b)`
    /// (exact physical identity up to global phase, ready for superconducting hardware).
    pub fn decompose_rzz(&self) -> Result<Self, PhysicsError> {
        let mut out = Self::new(self.num_qubits)?;
        for op in &self.ops {
            match *op {
                Op::Rzz(a, b, theta) => {
                    out.push(Op::Cnot(a, b))?;
                    out.push(Op::Rz(b, theta))?;
                    out.push(Op::Cnot(a, b))?;
                }
                ref other => {
                    out.push(other.clone())?;
                }
            }
        }
        Ok(out)
    }

    /// Computes exact circuit depth and single-/two-qubit gate counts.
    pub fn stats(&self) -> CircuitStats {
        let mut layer = vec![0usize; self.num_qubits];
        let mut one_q = 0usize;
        let mut two_q = 0usize;

        for op in &self.ops {
            let qs = op.qubits();
            if op.is_two_qubit() {
                two_q += 1;
            } else {
                one_q += 1;
            }
            let max_prev = qs.iter().map(|&q| layer[q]).max().unwrap_or(0);
            for &q in &qs {
                layer[q] = max_prev + 1;
            }
        }

        CircuitStats {
            num_qubits: self.num_qubits,
            total_gates: self.ops.len(),
            single_qubit_gates: one_q,
            two_qubit_gates: two_q,
            depth: layer.into_iter().max().unwrap_or(0),
        }
    }

    /// Runs semantics-preserving peephole optimization passes until fixed point:
    /// - Eliminates zero-angle rotations (`|theta mod 2pi| < 1e-12`)
    /// - Merges adjacent same-axis rotations (`RX/RY/RZ/RZZ`)
    /// - Cancels adjacent self-inverse gates (`H;H`, `X;X`, `Y;Y`, `Z;Z`, `CNOT;CNOT`, `CZ;CZ`, `SWAP;SWAP`)
    pub fn optimize(&self) -> Self {
        let mut ops = self.ops.clone();

        loop {
            let before = ops.len();
            let mut next: Vec<Op> = Vec::with_capacity(ops.len());

            for op in ops {
                // Drop trivial zero-angle rotations
                if is_zero_rotation(&op) {
                    continue;
                }
                if let Some(prev) = next.last() {
                    if let Some(merged) = try_combine(prev, &op) {
                        next.pop();
                        if let Some(new_op) = merged {
                            if !is_zero_rotation(&new_op) {
                                next.push(new_op);
                            }
                        }
                        continue;
                    }
                }
                next.push(op);
            }

            ops = next;
            if ops.len() == before {
                break;
            }
        }

        Self {
            num_qubits: self.num_qubits,
            ops,
        }
    }

    /// Commutation-aware circuit optimization pass (Clifford + diagonal + disjoint commutation).
    ///
    /// Looks past intervening gates that mathematically commute with `ops[i]`:
    /// - Disjoint-qubit operations always commute
    /// - Diagonal Z-basis gates (`Z`, `RZ`, `CZ`, `RZZ`) commute with each other
    /// - X-axis rotations (`X`, `RX`) commute on the same qubit
    /// - `Z` / `RZ` on the control qubit commutes past `CNOT(c, t)`
    /// - `X` / `RX` on the target qubit commutes past `CNOT(c, t)`
    ///
    /// Cancels or merges pairs separated by commuting layers until fixed point.
    pub fn optimize_with_commutation(&self) -> Self {
        let mut ops: Vec<Op> = self
            .ops
            .iter()
            .filter(|op| !is_zero_rotation(op))
            .cloned()
            .collect();

        loop {
            let mut changed = false;
            let mut i = 0usize;

            while i < ops.len() {
                let mut merged_j: Option<(usize, Option<Op>)> = None;
                for j in (i + 1)..ops.len() {
                    if let Some(combined) = try_combine(&ops[i], &ops[j]) {
                        merged_j = Some((j, combined));
                        break;
                    }
                    if !ops_commute(&ops[i], &ops[j]) {
                        break;
                    }
                }

                if let Some((j, combined)) = merged_j {
                    // Since ops[i] commuted past ops[i+1..j], moving ops[i] right next to ops[j]
                    // preserves exact unitary semantics.
                    ops.remove(j);
                    match combined {
                        Some(new_op) if !is_zero_rotation(&new_op) => {
                            ops[i] = new_op;
                        }
                        _ => {
                            ops.remove(i);
                        }
                    }
                    changed = true;
                } else {
                    i += 1;
                }
            }

            if !changed {
                break;
            }
        }

        Self {
            num_qubits: self.num_qubits,
            ops,
        }
    }

    /// Executes the circuit IR on a real `Statevector` starting from `|0...0>`.
    #[cfg(feature = "quantum")]
    pub fn simulate(&self) -> Result<Statevector, PhysicsError> {
        let mut sv = Statevector::zero(self.num_qubits)?;
        for op in &self.ops {
            match *op {
                Op::H(q) => {
                    sv.h(q)?;
                }
                Op::X(q) => {
                    sv.x(q)?;
                }
                Op::Y(q) => {
                    sv.y(q)?;
                }
                Op::Z(q) => {
                    sv.z(q)?;
                }
                Op::Rx(q, t) => {
                    sv.rx(q, t)?;
                }
                Op::Ry(q, t) => {
                    sv.ry(q, t)?;
                }
                Op::Rz(q, t) => {
                    sv.rz(q, t)?;
                }
                Op::Cnot(a, b) => {
                    sv.cnot(a, b)?;
                }
                Op::Cz(a, b) => {
                    sv.cz(a, b)?;
                }
                Op::Rzz(a, b, t) => {
                    sv.cnot(a, b)?;
                    sv.rz(b, t)?;
                    sv.cnot(a, b)?;
                }
                Op::Swap(a, b) => {
                    sv.swap(a, b)?;
                }
            }
        }
        Ok(sv)
    }

    /// Emits industry-standard **OpenQASM 3.0** source code runnable on external hardware/simulators.
    pub fn to_openqasm3(&self) -> String {
        let mut s = format!("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[{}] q;\n", self.num_qubits);
        for op in &self.ops {
            match *op {
                Op::H(q) => s.push_str(&format!("h q[{q}];\n")),
                Op::X(q) => s.push_str(&format!("x q[{q}];\n")),
                Op::Y(q) => s.push_str(&format!("y q[{q}];\n")),
                Op::Z(q) => s.push_str(&format!("z q[{q}];\n")),
                Op::Rx(q, t) => s.push_str(&format!("rx({t:.8}) q[{q}];\n")),
                Op::Ry(q, t) => s.push_str(&format!("ry({t:.8}) q[{q}];\n")),
                Op::Rz(q, t) => s.push_str(&format!("rz({t:.8}) q[{q}];\n")),
                Op::Cnot(a, b) => s.push_str(&format!("cx q[{a}], q[{b}];\n")),
                Op::Cz(a, b) => s.push_str(&format!("cz q[{a}], q[{b}];\n")),
                Op::Rzz(a, b, t) => s.push_str(&format!("rzz({t:.8}) q[{a}], q[{b}];\n")),
                Op::Swap(a, b) => s.push_str(&format!("swap q[{a}], q[{b}];\n")),
            }
        }
        s
    }

    /// Emits **QIR (Quantum Intermediate Representation / LLVM IR Base Profile)**.
    ///
    /// Compatible with the QIR Alliance / LLVM quantum toolchain specification using opaque
    /// `%Qubit*` pointers (`inttoptr (i64 k to %Qubit*)`) and standard `__quantum__qis__*` intrinsics.
    pub fn to_qir(&self, entry_name: &str) -> String {
        let mut out = String::new();
        out.push_str("; ModuleID = 'qtherm_circuit'\n");
        out.push_str("%Qubit = type opaque\n");
        out.push_str("%Result = type opaque\n\n");

        // Collect needed QIS intrinsic declarations
        let mut body = String::new();
        let qptr = |q: usize| format!("%Qubit* inttoptr (i64 {q} to %Qubit*)");

        for op in &self.ops {
            match *op {
                Op::H(q) => body.push_str(&format!("  call void @__quantum__qis__h__body({})\n", qptr(q))),
                Op::X(q) => body.push_str(&format!("  call void @__quantum__qis__x__body({})\n", qptr(q))),
                Op::Y(q) => body.push_str(&format!("  call void @__quantum__qis__y__body({})\n", qptr(q))),
                Op::Z(q) => body.push_str(&format!("  call void @__quantum__qis__z__body({})\n", qptr(q))),
                Op::Rx(q, t) => body.push_str(&format!("  call void @__quantum__qis__rx__body(double {t:.12e}, {})\n", qptr(q))),
                Op::Ry(q, t) => body.push_str(&format!("  call void @__quantum__qis__ry__body(double {t:.12e}, {})\n", qptr(q))),
                Op::Rz(q, t) => body.push_str(&format!("  call void @__quantum__qis__rz__body(double {t:.12e}, {})\n", qptr(q))),
                Op::Cnot(a, b) => body.push_str(&format!("  call void @__quantum__qis__cnot__body({}, {})\n", qptr(a), qptr(b))),
                Op::Cz(a, b) => body.push_str(&format!("  call void @__quantum__qis__cz__body({}, {})\n", qptr(a), qptr(b))),
                Op::Rzz(a, b, t) => {
                    body.push_str(&format!("  call void @__quantum__qis__cnot__body({}, {})\n", qptr(a), qptr(b)));
                    body.push_str(&format!("  call void @__quantum__qis__rz__body(double {t:.12e}, {})\n", qptr(b)));
                    body.push_str(&format!("  call void @__quantum__qis__cnot__body({}, {})\n", qptr(a), qptr(b)));
                }
                Op::Swap(a, b) => {
                    body.push_str(&format!("  call void @__quantum__qis__cnot__body({}, {})\n", qptr(a), qptr(b)));
                    body.push_str(&format!("  call void @__quantum__qis__cnot__body({}, {})\n", qptr(b), qptr(a)));
                    body.push_str(&format!("  call void @__quantum__qis__cnot__body({}, {})\n", qptr(a), qptr(b)));
                }
            }
        }

        for q in 0..self.num_qubits {
            body.push_str(&format!(
                "  call void @__quantum__qis__mz__body({}, %Result* inttoptr (i64 {q} to %Result*))\n",
                qptr(q)
            ));
        }

        out.push_str(&format!("define void @{entry_name}() #0 {{\nentry:\n"));
        out.push_str(&body);
        out.push_str("  ret void\n}\n\n");

        out.push_str("declare void @__quantum__qis__h__body(%Qubit*)\n");
        out.push_str("declare void @__quantum__qis__x__body(%Qubit*)\n");
        out.push_str("declare void @__quantum__qis__y__body(%Qubit*)\n");
        out.push_str("declare void @__quantum__qis__z__body(%Qubit*)\n");
        out.push_str("declare void @__quantum__qis__rx__body(double, %Qubit*)\n");
        out.push_str("declare void @__quantum__qis__ry__body(double, %Qubit*)\n");
        out.push_str("declare void @__quantum__qis__rz__body(double, %Qubit*)\n");
        out.push_str("declare void @__quantum__qis__cnot__body(%Qubit*, %Qubit*)\n");
        out.push_str("declare void @__quantum__qis__cz__body(%Qubit*, %Qubit*)\n");
        out.push_str("declare void @__quantum__qis__mz__body(%Qubit*, %Result*) #1\n\n");
        out.push_str(&format!(
            "attributes #0 = {{ \"entry_point\" \"qir_profiles\"=\"base_profile\" \"output_labeling_schema\"=\"schema_id\" \"required_num_qubits\"=\"{}\" \"required_num_results\"=\"{}\" }}\n",
            self.num_qubits, self.num_qubits
        ));
        out.push_str("attributes #1 = { \"irreversible\" }\n");
        out
    }
}

fn is_z_diagonal(op: &Op) -> bool {
    matches!(op, Op::Z(_) | Op::Rz(_, _) | Op::Cz(_, _) | Op::Rzz(_, _, _))
}

fn is_x_axis(op: &Op) -> bool {
    matches!(op, Op::X(_) | Op::Rx(_, _))
}

/// Exact algebraic commutation check `[A, B] = 0` for compiler reordering passes.
pub fn ops_commute(a: &Op, b: &Op) -> bool {
    let qa = a.qubits();
    let qb = b.qubits();
    // 1. Disjoint qubit support always commutes
    if !qa.iter().any(|q| qb.contains(q)) {
        return true;
    }
    // 2. Any two Z-diagonal operators commute
    if is_z_diagonal(a) && is_z_diagonal(b) {
        return true;
    }
    // 3. Any two X-axis single-qubit operators commute
    if is_x_axis(a) && is_x_axis(b) {
        return true;
    }
    // 4. Clifford CNOT commutation rules:
    //    - Z/RZ on control commutes with CNOT(c, t)
    //    - X/RX on target commutes with CNOT(c, t)
    //    - CNOT(c, t1) commutes with CNOT(c, t2) (shared control)
    //    - CNOT(c1, t) commutes with CNOT(c2, t) (shared target)
    match (a, b) {
        (Op::Z(q) | Op::Rz(q, _), Op::Cnot(c, _)) | (Op::Cnot(c, _), Op::Z(q) | Op::Rz(q, _))
            if q == c =>
        {
            true
        }
        (Op::X(q) | Op::Rx(q, _), Op::Cnot(_, t)) | (Op::Cnot(_, t), Op::X(q) | Op::Rx(q, _))
            if q == t =>
        {
            true
        }
        (Op::Cnot(c1, t1), Op::Cnot(c2, t2)) if c1 == c2 && t1 != t2 => true,
        (Op::Cnot(c1, t1), Op::Cnot(c2, t2)) if t1 == t2 && c1 != c2 => true,
        _ => false,
    }
}

fn normalize_angle(theta: f64) -> f64 {
    let r = theta.rem_euclid(TAU);
    if (r - TAU).abs() < 1e-12 { 0.0 } else { r }
}

fn is_zero_rotation(op: &Op) -> bool {
    match *op {
        Op::Rx(_, t) | Op::Ry(_, t) | Op::Rz(_, t) | Op::Rzz(_, _, t) => {
            normalize_angle(t).abs() < 1e-12
        }
        _ => false,
    }
}

/// Returns `Some(None)` if two ops cancel to identity, `Some(Some(op))` if they merge, `None` otherwise.
fn try_combine(a: &Op, b: &Op) -> Option<Option<Op>> {
    match (a, b) {
        (Op::H(q1), Op::H(q2))
        | (Op::X(q1), Op::X(q2))
        | (Op::Y(q1), Op::Y(q2))
        | (Op::Z(q1), Op::Z(q2))
            if q1 == q2 =>
        {
            Some(None)
        }
        (Op::Cnot(c1, t1), Op::Cnot(c2, t2)) if c1 == c2 && t1 == t2 => Some(None),
        (Op::Cz(a1, b1), Op::Cz(a2, b2))
            if (a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2) =>
        {
            Some(None)
        }
        (Op::Swap(a1, b1), Op::Swap(a2, b2))
            if (a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2) =>
        {
            Some(None)
        }
        (Op::Rx(q1, t1), Op::Rx(q2, t2)) if q1 == q2 => {
            Some(Some(Op::Rx(*q1, normalize_angle(t1 + t2))))
        }
        (Op::Ry(q1, t1), Op::Ry(q2, t2)) if q1 == q2 => {
            Some(Some(Op::Ry(*q1, normalize_angle(t1 + t2))))
        }
        (Op::Rz(q1, t1), Op::Rz(q2, t2)) if q1 == q2 => {
            Some(Some(Op::Rz(*q1, normalize_angle(t1 + t2))))
        }
        (Op::Rzz(a1, b1, t1), Op::Rzz(a2, b2, t2))
            if (a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2) =>
        {
            Some(Some(Op::Rzz(*a1, *b1, normalize_angle(t1 + t2))))
        }
        _ => None,
    }
}

/// Hardware qubit coupling graph (e.g., linear chain or Willow/Nighthawk 2D grid).
#[derive(Debug, Clone)]
pub struct HardwareTopology {
    pub name: String,
    pub num_qubits: usize,
    pub adj: Vec<Vec<usize>>,
}

impl HardwareTopology {
    pub fn linear(n: usize) -> Self {
        let mut adj = vec![Vec::new(); n];
        for i in 0..n.saturating_sub(1) {
            adj[i].push(i + 1);
            adj[i + 1].push(i);
        }
        Self {
            name: format!("linear-{n}"),
            num_qubits: n,
            adj,
        }
    }

    /// 2D nearest-neighbor planar grid (superconducting architecture like Google Willow / IBM Nighthawk).
    pub fn grid_2d(rows: usize, cols: usize) -> Self {
        let n = rows * cols;
        let mut adj = vec![Vec::new(); n];
        for r in 0..rows {
            for c in 0..cols {
                let u = r * cols + c;
                if c + 1 < cols {
                    let v = u + 1;
                    adj[u].push(v);
                    adj[v].push(u);
                }
                if r + 1 < rows {
                    let v = u + cols;
                    adj[u].push(v);
                    adj[v].push(u);
                }
            }
        }
        Self {
            name: format!("grid-{rows}x{cols}"),
            num_qubits: n,
            adj,
        }
    }

    pub fn is_adjacent(&self, u: usize, v: usize) -> bool {
        u < self.num_qubits && self.adj[u].contains(&v)
    }

    /// Shortest physical path between `src` and `dst` via BFS.
    pub fn shortest_path(&self, src: usize, dst: usize) -> Option<Vec<usize>> {
        if src >= self.num_qubits || dst >= self.num_qubits {
            return None;
        }
        let mut prev = vec![None; self.num_qubits];
        let mut visited = vec![false; self.num_qubits];
        let mut q = VecDeque::new();
        visited[src] = true;
        q.push_back(src);

        while let Some(u) = q.pop_front() {
            if u == dst {
                let mut path = vec![dst];
                let mut cur = dst;
                while let Some(p) = prev[cur] {
                    path.push(p);
                    cur = p;
                }
                path.reverse();
                return Some(path);
            }
            for &v in &self.adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    prev[v] = Some(u);
                    q.push_back(v);
                }
            }
        }
        None
    }
}

/// Output of routing a logical quantum circuit onto a physical chip topology.
#[derive(Debug, Clone)]
pub struct RoutedCircuit {
    pub circuit: Circuit,
    pub inserted_swaps: usize,
    /// `final_layout[logical_qubit] = physical_qubit` after routing.
    pub final_layout: Vec<usize>,
}

/// Routes a circuit onto a physical `HardwareTopology` by inserting shortest-path SWAP chains
/// whenever a two-qubit gate touches non-adjacent physical qubits.
///
/// If `unroute_at_end == true`, restores the identity logical-to-physical permutation at the end
/// so the compiled statevector can be compared directly against the logical circuit.
pub fn route_circuit(
    circuit: &Circuit,
    topology: &HardwareTopology,
    unroute_at_end: bool,
) -> Result<RoutedCircuit, PhysicsError> {
    if circuit.num_qubits > topology.num_qubits {
        return Err(PhysicsError::InvalidInput(format!(
            "Circuit requires {} qubits, but topology '{}' only has {}",
            circuit.num_qubits, topology.name, topology.num_qubits
        )));
    }

    let n = topology.num_qubits;
    let mut logical_to_phys: Vec<usize> = (0..n).collect();
    let mut phys_to_logical: Vec<usize> = (0..n).collect();
    let mut out = Circuit::new(n)?;
    let mut swaps = 0usize;

    let apply_phys_swap = |p1: usize,
                               p2: usize,
                               out: &mut Circuit,
                               l2p: &mut [usize],
                               p2l: &mut [usize],
                               swaps: &mut usize|
     -> Result<(), PhysicsError> {
        out.push(Op::Swap(p1, p2))?;
        let l1 = p2l[p1];
        let l2 = p2l[p2];
        p2l.swap(p1, p2);
        l2p[l1] = p2;
        l2p[l2] = p1;
        *swaps += 1;
        Ok(())
    };

    for op in &circuit.ops {
        let qs = op.qubits();
        if qs.len() == 2 {
            let (la, lb) = (qs[0], qs[1]);
            let pa = logical_to_phys[la];
            let pb = logical_to_phys[lb];
            if !topology.is_adjacent(pa, pb) {
                let path = topology.shortest_path(pa, pb).ok_or_else(|| {
                    PhysicsError::InvalidInput(format!(
                        "Physical qubits {pa} and {pb} are disconnected in topology '{}'",
                        topology.name
                    ))
                })?;
                // Move qubit at `pa` along path until adjacent to `pb`
                for w in path[..path.len() - 1].windows(2) {
                    apply_phys_swap(
                        w[0],
                        w[1],
                        &mut out,
                        &mut logical_to_phys,
                        &mut phys_to_logical,
                        &mut swaps,
                    )?;
                }
            }
        }
        out.push(op.remap(&logical_to_phys))?;
    }

    // Optionally restore logical qubit i -> physical qubit i using adjacent swaps
    if unroute_at_end {
        for target_logical in 0..circuit.num_qubits {
            let cur_phys = logical_to_phys[target_logical];
            if cur_phys != target_logical {
                let path = topology.shortest_path(cur_phys, target_logical).ok_or_else(|| {
                    PhysicsError::InvalidInput("Disconnected topology during unrouting".into())
                })?;
                for w in path.windows(2) {
                    apply_phys_swap(
                        w[0],
                        w[1],
                        &mut out,
                        &mut logical_to_phys,
                        &mut phys_to_logical,
                        &mut swaps,
                    )?;
                }
            }
        }
    }

    // Verify every two-qubit gate in the routed circuit respects hardware adjacency
    for op in &out.ops {
        let qs = op.qubits();
        if qs.len() == 2 && !topology.is_adjacent(qs[0], qs[1]) {
            return Err(PhysicsError::InvalidInput(format!(
                "Routing bug: non-adjacent 2-qubit gate {:?} on topology '{}'",
                op, topology.name
            )));
        }
    }

    Ok(RoutedCircuit {
        circuit: out,
        inserted_swaps: swaps,
        final_layout: logical_to_phys,
    })
}

/// Compiled hardware schedule for a Thermodynamic Sampling Unit (Extropic TSU / Block-Gibbs).
#[derive(Debug, Clone)]
pub struct ThermalHardwareSchedule {
    pub num_pbits: usize,
    pub num_couplings: usize,
    pub chromatic_blocks: Vec<Vec<usize>>,
    pub max_block_size: usize,
    pub cycles_per_sweep: usize,
}

/// Compiles an Ising / Energy-Based Model into conditionally independent parallel p-bit blocks
/// (analogous to Extropic's THRML / Thermalizer block-Gibbs hardware compiler).
pub fn compile_thermal_schedule(h: &IsingHamiltonian) -> ThermalHardwareSchedule {
    let blocks = h.greedy_coloring();
    let max_block_size = blocks.iter().map(|b| b.len()).max().unwrap_or(0);
    let cycles_per_sweep = blocks.len();
    ThermalHardwareSchedule {
        num_pbits: h.num_spins(),
        num_couplings: h.couplings().len(),
        chromatic_blocks: blocks,
        max_block_size,
        cycles_per_sweep,
    }
}

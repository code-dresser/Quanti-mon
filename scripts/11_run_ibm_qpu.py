import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2


def build_base_circuit(
    weights: np.ndarray, n_qubits: int, n_layers: int, reupload_layer: int
) -> tuple[QuantumCircuit, ParameterVector]:
    """Build the parameterized 8-qubit Z+ZZ+X hardware-efficient ansatz (no measurements)."""
    u = ParameterVector("u", n_qubits)
    qc = QuantumCircuit(n_qubits)

    for q in range(n_qubits):
        qc.ry(u[q], q)

    for layer in range(n_layers):
        if layer == reupload_layer:
            for q in range(n_qubits):
                qc.ry(u[q], q)

        for q in range(n_qubits):
            qc.ry(float(weights[layer, q, 0]), q)
            qc.rz(float(weights[layer, q, 1]), q)

        # Alternating nearest-neighbor CZ brickwall (native on IBM Heron, zero SWAPs)
        start = layer % 2
        for q in range(start, n_qubits - 1, 2):
            qc.cz(q, q + 1)

    for q in range(n_qubits):
        qc.ry(float(weights[n_layers, q, 0]), q)
        qc.rz(float(weights[n_layers, q, 1]), q)

    return qc, u


def build_basis_circuits(
    weights: np.ndarray, n_qubits: int, n_layers: int, reupload_layer: int
) -> tuple[QuantumCircuit, QuantumCircuit, QuantumCircuit, ParameterVector]:
    """Return (base_no_meas, z_meas_circuit, x_meas_circuit, u_param_vector)."""
    base, u = build_base_circuit(weights, n_qubits, n_layers, reupload_layer)

    qc_z = base.copy(name="quantimon_z")
    qc_z.measure_all()

    qc_x = base.copy(name="quantimon_x")
    for q in range(n_qubits):
        qc_x.h(q)
    qc_x.measure_all()

    return base, qc_z, qc_x, u


def bind_seed(qc: QuantumCircuit, u_vec: ParameterVector, seed_u: np.ndarray) -> QuantumCircuit:
    """Bind an 8D input angle vector onto any logical or ISA-transpiled circuit."""
    active_params = set(qc.parameters)
    bind_map = {u_vec[q]: float(seed_u[q]) for q in range(len(u_vec)) if u_vec[q] in active_params}
    return qc.assign_parameters(bind_map, inplace=False)


def exact_statevector_expvals(
    base_qc: QuantumCircuit, u_vec: ParameterVector, seeds_u: np.ndarray, n_qubits: int
) -> np.ndarray:
    """Exact analytical <Z_q>, <Z_q Z_{q+1}>, <X_q> expectations for parity verification."""
    ops: list[SparsePauliOp] = []
    # Qiskit Pauli strings are little-endian: rightmost char = qubit 0
    for q in range(n_qubits):
        chars = ["I"] * n_qubits
        chars[n_qubits - 1 - q] = "Z"
        ops.append(SparsePauliOp("".join(chars)))
    for q in range(n_qubits):
        chars = ["I"] * n_qubits
        chars[n_qubits - 1 - q] = "Z"
        chars[n_qubits - 1 - ((q + 1) % n_qubits)] = "Z"
        ops.append(SparsePauliOp("".join(chars)))
    for q in range(n_qubits):
        chars = ["I"] * n_qubits
        chars[n_qubits - 1 - q] = "X"
        ops.append(SparsePauliOp("".join(chars)))

    out = np.zeros((len(seeds_u), 3 * n_qubits), dtype=np.float64)
    for i, seed in enumerate(seeds_u):
        sv = Statevector.from_instruction(bind_seed(base_qc, u_vec, seed))
        out[i] = [float(np.real(sv.expectation_value(op))) for op in ops]
    return out


def expvals_from_counts(z_counts: dict[str, int], x_counts: dict[str, int], n_qubits: int) -> np.ndarray:
    """Compute [<Z_0..7>, <Z_0 Z_1..Z_7 Z_0>, <X_0..7>] from little-endian Qiskit bitstrings."""
    z_exp = np.zeros(n_qubits, dtype=np.float64)
    zz_exp = np.zeros(n_qubits, dtype=np.float64)
    z_total = sum(z_counts.values())
    for bitstr, count in z_counts.items():
        prob = count / z_total
        bits = [1.0 if ch == "0" else -1.0 for ch in bitstr[::-1]]
        for q in range(n_qubits):
            z_exp[q] += prob * bits[q]
            zz_exp[q] += prob * bits[q] * bits[(q + 1) % n_qubits]

    x_exp = np.zeros(n_qubits, dtype=np.float64)
    x_total = sum(x_counts.values())
    for bitstr, count in x_counts.items():
        prob = count / x_total
        bits = [1.0 if ch == "0" else -1.0 for ch in bitstr[::-1]]
        for q in range(n_qubits):
            x_exp[q] += prob * bits[q]

    return np.concatenate([z_exp, zz_exp, x_exp])


def parse_sampler_result(
    result, n_seeds: int, n_qubits: int
) -> tuple[np.ndarray, list[dict[str, int]], list[dict[str, int]]]:
    """Extract 24D raw expectations and raw bitstring counts from 2*n_seeds SamplerV2 PUBs."""
    expvals = np.zeros((n_seeds, 3 * n_qubits), dtype=np.float64)
    raw_z_counts: list[dict[str, int]] = []
    raw_x_counts: list[dict[str, int]] = []

    for i in range(n_seeds):
        z_c = result[i].data.meas.get_counts()
        x_c = result[n_seeds + i].data.meas.get_counts()
        raw_z_counts.append(z_c)
        raw_x_counts.append(x_c)
        expvals[i] = expvals_from_counts(z_c, x_c, n_qubits)

    return expvals, raw_z_counts, raw_x_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen 8-qubit Quanti-mons on a real IBM QPU.")
    parser.add_argument("--weights", default="assets/trained_weights/latent_qgan_8q_qpu_ready.json")
    parser.add_argument("--out", default="assets/qpu_results/ibm_qpu_top25.json")
    parser.add_argument("--backend", default=None, help="Explicit IBM backend name (default: least_busy >= 127q)")
    parser.add_argument("--shots", type=int, default=4096, help="Shots per basis circuit (4096 ~45s QPU, 2048 ~22s)")
    parser.add_argument("--live", action="store_true", help="Submit live job to real IBM QPU (default: dry-run only)")
    parser.add_argument("--fetch-job", default=None, help="Download results of an existing IBM Job ID without re-running")
    args = parser.parse_args()

    payload = json.loads(Path(args.weights).read_text(encoding="utf-8"))
    n_qubits = int(payload["n_qubits"])
    n_layers = int(payload["n_layers"])
    reupload_layer = int(payload["reupload_layer"])
    weights = np.array(payload["weights"], dtype=np.float64)
    scale = np.array(payload["scale"], dtype=np.float64)
    bias = np.array(payload["bias"], dtype=np.float64)
    seeds_u = np.array(payload["eval_seeds_u"], dtype=np.float64)
    n_seeds = len(seeds_u)

    print(f"Loaded {n_seeds} curated seeds + {n_qubits}q/{n_layers}L weights from {args.weights}")

    # 1. Exact statevector baseline + local shot-sampler endianness check
    base_qc, qc_z, qc_x, u_vec = build_basis_circuits(weights, n_qubits, n_layers, reupload_layer)
    ideal_exp = exact_statevector_expvals(base_qc, u_vec, seeds_u, n_qubits)
    ideal_z_std = ideal_exp * scale + bias

    local_bound = [bind_seed(qc_z, u_vec, s) for s in seeds_u] + [bind_seed(qc_x, u_vec, s) for s in seeds_u]
    local_res = StatevectorSampler(seed=42).run(local_bound, shots=args.shots).result()
    local_exp, _, _ = parse_sampler_result(local_res, n_seeds, n_qubits)
    local_mae = float(np.abs(local_exp - ideal_exp).mean())
    local_max = float(np.abs(local_exp - ideal_exp).max())
    print(f"[Parity Check] Exact Statevector vs. Local Sampler ({args.shots} shots) -> MAE: {local_mae:.4f}, Max: {local_max:.4f}")
    if local_mae > 0.03:
        raise RuntimeError("Local shot-sampler diverged from exact statevector — check bitstring endianness!")

    # 2. Connect to IBM Quantum Compute Service
    service = QiskitRuntimeService()

    # Optional: retrieve an already-submitted job by ID
    if args.fetch_job:
        print(f"Fetching existing IBM Quantum job: {args.fetch_job} ...")
        job = service.job(args.fetch_job)
        print(f"Job status: {job.status()}")
        result = job.result()
        backend_obj = job.backend()
        backend_name = backend_obj.name if hasattr(backend_obj, "name") else str(backend_obj)
        isa_meta = {"note": "Fetched via --fetch-job"}
    else:
        if args.backend:
            backend = service.backend(args.backend)
        else:
            backend = service.least_busy(operational=True, simulator=False, min_num_qubits=127)

        status = backend.status()
        print(f"\nTarget IBM QPU : {backend.name} ({backend.num_qubits} qubits | pending jobs: {status.pending_jobs})")

        # Transpile the two parameterized templates ONCE so all 25 seeds share identical physical qubits
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
        isa_z = pm.run(qc_z)
        isa_x = pm.run(qc_x)

        ops_z = dict(isa_z.count_ops())
        ops_x = dict(isa_x.count_ops())
        two_q_z = isa_z.depth(lambda instr: instr.operation.num_qubits == 2)
        two_q_x = isa_x.depth(lambda instr: instr.operation.num_qubits == 2)
        phys_qubits = list(isa_z.layout.final_index_layout()) if isa_z.layout is not None else []

        print(f"ISA Z-basis    : depth={isa_z.depth()}, 2q_depth={two_q_z}, ops={ops_z}")
        print(f"ISA X-basis    : depth={isa_x.depth()}, 2q_depth={two_q_x}, ops={ops_x}")
        print(f"Physical layout: {phys_qubits[:n_qubits]}")

        isa_meta = {
            "z_depth": int(isa_z.depth()),
            "x_depth": int(isa_x.depth()),
            "z_2q_depth": int(two_q_z),
            "x_2q_depth": int(two_q_x),
            "z_ops": {str(k): int(v) for k, v in ops_z.items()},
            "x_ops": {str(k): int(v) for k, v in ops_x.items()},
            "physical_qubits": [int(q) for q in phys_qubits[:n_qubits]],
        }

        if not args.live:
            print(
                f"\n[DRY-RUN COMPLETE] Zero QPU time used. "
                f"To submit all {2 * n_seeds} ISA circuits ({args.shots} shots each) to {backend.name}, run:\n"
                f"  python scripts\\11_run_ibm_qpu.py --live --backend {backend.name} --shots {args.shots}"
            )
            return

        # Bind all 25 seeds into 50 concrete ISA circuits (25 Z + 25 X)
        pubs = [bind_seed(isa_z, u_vec, s) for s in seeds_u] + [bind_seed(isa_x, u_vec, s) for s in seeds_u]

        print(f"\nSubmitting {len(pubs)} ISA circuits x {args.shots} shots to {backend.name} ...")
        sampler = SamplerV2(mode=backend)
        job = sampler.run(pubs, shots=args.shots)
        job_id = job.job_id()
        backend_name = backend.name
        print(f">>> Submitted! Job ID: {job_id}")

        # Save pending job receipt immediately so it's recoverable if interrupted
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        (out_path.parent / "last_job.json").write_text(
            json.dumps(
                {
                    "job_id": job_id,
                    "backend": backend_name,
                    "shots": args.shots,
                    "submitted_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print("Waiting for IBM Quantum execution (Ctrl+C is safe — use --fetch-job later if needed)...")
        result = job.result()

    # 3. Extract expectations, compute hardware drift, and save offline cache
    qpu_exp, raw_z_counts, raw_x_counts = parse_sampler_result(result, n_seeds, n_qubits)
    qpu_z_std = qpu_exp * scale + bias

    z_mae = float(np.abs(qpu_exp[:, :n_qubits] - ideal_exp[:, :n_qubits]).mean())
    zz_mae = float(np.abs(qpu_exp[:, n_qubits : 2 * n_qubits] - ideal_exp[:, n_qubits : 2 * n_qubits]).mean())
    x_mae = float(np.abs(qpu_exp[:, 2 * n_qubits :] - ideal_exp[:, 2 * n_qubits :]).mean())
    latent_l2 = np.linalg.norm(qpu_z_std - ideal_z_std, axis=1)

    usage_sec = None
    try:
        usage_sec = job.usage()
    except Exception:
        pass

    print(f"\n=== Real IBM QPU Results ({backend_name}) ===")
    print(f"  Job ID             : {job.job_id()}")
    if usage_sec is not None:
        print(f"  QPU usage (sec)    : {usage_sec}")
    print(f"  <Z>  MAE vs. Ideal : {z_mae:.4f}")
    print(f"  <ZZ> MAE vs. Ideal : {zz_mae:.4f}")
    print(f"  <X>  MAE vs. Ideal : {x_mae:.4f}")
    print(f"  24D Latent L2 drift: mean={latent_l2.mean():.3f}, min={latent_l2.min():.3f}, max={latent_l2.max():.3f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "job_id": job.job_id(),
        "backend": backend_name,
        "shots": args.shots,
        "qpu_usage_seconds": usage_sec,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "weights_source": args.weights,
        "isa_transpilation": isa_meta,
        "metrics": {
            "local_sampler_mae": local_mae,
            "qpu_z_mae": z_mae,
            "qpu_zz_mae": zz_mae,
            "qpu_x_mae": x_mae,
            "latent_l2_mean": float(latent_l2.mean()),
            "latent_l2_per_seed": latent_l2.tolist(),
        },
        "eval_seeds_u": seeds_u.tolist(),
        "ideal_expvals": ideal_exp.tolist(),
        "qpu_expvals": qpu_exp.tolist(),
        "ideal_z_std": ideal_z_std.tolist(),
        "qpu_z_std": qpu_z_std.tolist(),
        "raw_z_counts": raw_z_counts,
        "raw_x_counts": raw_x_counts,
    }
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nSaved complete offline QPU cache -> {out_path}")


if __name__ == "__main__":
    main()



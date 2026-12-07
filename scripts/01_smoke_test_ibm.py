from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService

try:
    from qiskit_ibm_runtime.executor_sampler import Sampler
except ImportError:
    from qiskit_ibm_runtime import SamplerV2 as Sampler
    

def main() -> None:
    '''Smoke test for IBM Quantum Runtime service.'''
    service = QiskitRuntimeService()
    backend = service.least_busy(operational=True, simulator=False)
    print(f"Using backend: {backend.name}, {backend.num_qubits} qubits, {backend.status().pending_jobs} pending jobs")
    
    
    #1 Build a 2-qubit entangled Bell state 
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    
    #2 Transpile to the QPU's native Instructions Set Architecture (ISA)
    pm = generate_preset_pass_manager( backend=backend, optimization_level=1)
    isa_circuit = pm.run(qc)
    
    
    #3 Execute on real hardware in Job mode (required for Open Plan)
    sampler = Sampler(mode=backend)
    sampler.options.default_shots = 1024
    job = sampler.run([isa_circuit])
    print(f"Submitted job {job.job_id()} to backend {backend.name}")
    print(f"Waiting for execution to complete...")
    results = job.result()
    counts = results[0].data.meas.get_counts()
    
    print(f'Measurement counts (1024 shots):')
    for bitstring in sorted(counts):
        pct =  100* counts[bitstring]/1024
        print(f"  |{bitstring}> : {counts[bitstring]:4d} ({pct:5.1f}%)")
        
if __name__ == "__main__":
    main()


'''
Example output:
Using backend: ibm_marrakesh, 156 qubits, 0 pending jobs
Submitted job dcba2g4aia7s73eskqi0 to backend ibm_marrakesh
Waiting for execution to complete...
Measurement counts (1024 shots):
  |00> :  491 ( 47.9%)
  |01> :   12 (  1.2%)
  |10> :   15 (  1.5%)
  |11> :  506 ( 49.4%)
'''

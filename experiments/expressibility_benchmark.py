import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pennylane.numpy as np
from src.problems.maxcut import generate_erdos_renyi_graph, get_maxcut_hamiltonian
from src.models.vqa.qaoa import get_qaoa_state_circuit
from src.analysis.expressibility import compute_fidelities, kl_divergence_haar

def run_expressibility_benchmark():
    """
    Benchmarks the expressibility of the QAOA circuit as the depth (p) increases.
    A lower KL divergence indicates higher expressibility.
    """
    n_qubits = 4
    p_edge = 0.5
    depths = [1, 2, 3, 4]
    num_samples = 1000
    
    print(f"Running Expressibility Benchmark (qubits={n_qubits}, samples={num_samples})")
    print("-" * 60)
    
    # Generate a fixed graph for the circuit structure
    graph = generate_erdos_renyi_graph(n_qubits, p_edge, seed=42)
    cost_h = get_maxcut_hamiltonian(graph)
    
    for p in depths:
        state_circuit = get_qaoa_state_circuit(n_qubits, p, cost_h)
        
        # Compute fidelities across random parameter pairs
        fidelities = compute_fidelities(state_circuit, p, num_samples=num_samples, seed=42+p)
        
        # Calculate KL divergence against Haar
        kl_div = kl_divergence_haar(fidelities, n_qubits)
        
        print(f"Depth (p): {p} | KL Divergence to Haar: {kl_div:.4f}")
        
    print("-" * 60)
    print("Experiment complete. (Lower KL Divergence = Higher Expressibility)")

if __name__ == "__main__":
    run_expressibility_benchmark()

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pennylane.numpy as np
from src.problems.maxcut import generate_erdos_renyi_graph, get_maxcut_hamiltonian
from src.models.vqa.qaoa import get_qaoa_circuit
from src.analysis.barren_plateaus import sample_gradients, calculate_gradient_variance

def run_scaling_experiment():
    """
    Runs an experiment to check how gradient variance scales with system size
    (number of qubits) for a fixed depth, which characterizes the barren plateau phenomenon.
    """
    p_layers = 2
    num_samples = 50
    p_edge = 0.5
    
    qubit_counts = [4, 6, 8, 10]
    variances = []
    
    print(f"Running Barren Plateau Scaling Experiment (p={p_layers}, samples={num_samples})")
    print("-" * 50)
    
    for n_qubits in qubit_counts:
        # Generate random Max-Cut instance
        graph = generate_erdos_renyi_graph(n_qubits, p_edge, seed=42)
        cost_h = get_maxcut_hamiltonian(graph)
        
        # Build circuit
        circuit = get_qaoa_circuit(n_qubits, p_layers, cost_h)
        
        # Sample gradients
        grads = sample_gradients(circuit, p_layers, num_samples, seed=42)
        
        # Calculate variance of the very first parameter (gamma_0)
        # This is a common choice to show barren plateaus
        var = calculate_gradient_variance(grads, param_index=(0, 0))
        variances.append(var)
        
        print(f"Qubits: {n_qubits:2d} | Gradient Variance: {var:.6f}")
        
    print("-" * 50)
    print("Experiment complete.")
    
if __name__ == "__main__":
    run_scaling_experiment()

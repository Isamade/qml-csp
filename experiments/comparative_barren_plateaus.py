import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pennylane.numpy as np
from src.problems.maxcut import generate_erdos_renyi_graph, get_maxcut_hamiltonian
from src.models.vqa.qaoa import get_qaoa_circuit
from src.analysis.barren_plateaus import sample_gradients, calculate_gradient_variance
from src.analysis.comparative_grads import calculate_qnn_gradient_variance

def run_comparative_barren_plateau_experiment():
    """
    Runs a comparative experiment examining how gradient variance decays with system size
    for QAOA (VQA) versus Data-Driven QNN.
    """
    qubit_counts = [4, 6, 8, 10]
    p_layers = 2
    num_samples = 40
    p_edge = 0.5
    
    print("=" * 75)
    print("COMPARATIVE BARREN PLATEAU BENCHMARK (QAOA vs QNN)")
    print(f"Layers (p): {p_layers} | Samples per qubit count: {num_samples}")
    print("=" * 75)
    print(f"{'Qubits (N)':<12} | {'QAOA Grad Var':<18} | {'QNN (HE) Var':<18} | {'QNN (Dense) Var':<18}")
    print("-" * 75)
    
    for n in qubit_counts:
        # 1. QAOA Gradient Variance
        graph = generate_erdos_renyi_graph(n, p_edge, seed=42)
        cost_h = get_maxcut_hamiltonian(graph)
        qaoa_circuit = get_qaoa_circuit(n, p_layers, cost_h)
        qaoa_grads = sample_gradients(qaoa_circuit, p_layers, num_samples=num_samples, seed=42)
        qaoa_var = calculate_gradient_variance(qaoa_grads, param_index=(0, 0))
        
        # 2. QNN (Hardware Efficient) Gradient Variance
        qnn_he_var = calculate_qnn_gradient_variance(n_qubits=n, n_layers=p_layers, num_samples=num_samples, seed=42, ansatz_type="hardware_efficient")
        
        # 3. QNN (Dense Problem-Inspired) Gradient Variance
        qnn_dense_var = calculate_qnn_gradient_variance(n_qubits=n, n_layers=p_layers, num_samples=num_samples, seed=42, ansatz_type="dense_problem_inspired")
        
        print(f"{n:<12d} | {qaoa_var:<18.6f} | {qnn_he_var:<18.6f} | {qnn_dense_var:<18.6f}")
        
    print("=" * 75)
    print("Experiment complete.")

if __name__ == "__main__":
    run_comparative_barren_plateau_experiment()

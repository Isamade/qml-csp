import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.problems.maxcut import generate_erdos_renyi_graph, get_maxcut_hamiltonian
from src.models.vqa.qaoa import get_qaoa_circuit
from src.analysis.barren_plateaus import sample_gradients, calculate_gradient_variance
from src.analysis.comparative_grads import calculate_qnn_gradient_variance
from src.models.qnn.pce_encoding import num_qubits_for_variables
from src.analysis.pce_grads import calculate_pce_gradient_variance


def run_pce_barren_plateau_scaling_experiment():
    """
    Sweeps the number of classical variables (graph nodes) m and compares gradient
    variance decay between Pauli Correlation Encoding (n = O(sqrt(m)) qubits) and
    the one-qubit-per-variable QAOA/QNN paradigms (n = m qubits).

    QAOA/QNN are only run for m within direct_comparison_limit, since their qubit
    count equals m and classical statevector simulation becomes infeasible beyond
    a few dozen qubits.
    """
    p_layers = 2
    num_samples = 40
    p_edge = 0.5
    variable_counts = [4, 8, 12, 16, 32, 64, 128]
    direct_comparison_limit = 12

    print("=" * 97)
    print("PCE BARREN PLATEAU SCALING: GRADIENT VARIANCE vs PROBLEM SIZE")
    print(f"PCE Layers: {p_layers} | Samples: {num_samples} | Edge Prob: {p_edge}")
    print("=" * 97)
    print(f"{'Vars(m)':<8} | {'PCE Qubits':<10} | {'QAOA/QNN Qubits':<16} | {'PCE Var':<12} | {'QAOA Var':<12} | {'QNN Var':<12}")
    print("-" * 97)

    for m in variable_counts:
        n_qubits_pce = num_qubits_for_variables(m, k=2)
        graph = generate_erdos_renyi_graph(m, p_edge, seed=42)

        pce_var = calculate_pce_gradient_variance(
            n_qubits_pce, p_layers, graph, num_variables=m,
            num_samples=num_samples, seed=42
        )

        if m <= direct_comparison_limit:
            cost_h = get_maxcut_hamiltonian(graph)
            qaoa_circuit = get_qaoa_circuit(m, p_layers, cost_h)
            qaoa_grads = sample_gradients(qaoa_circuit, p_layers, num_samples=num_samples, seed=42)
            qaoa_var = calculate_gradient_variance(qaoa_grads, param_index=(0, 0))
            qnn_var = calculate_qnn_gradient_variance(m, n_layers=p_layers, num_samples=num_samples, seed=42)
            qaoa_var_str = f"{qaoa_var:.6f}"
            qnn_var_str = f"{qnn_var:.6f}"
        else:
            qaoa_var_str = "N/A"
            qnn_var_str = "N/A"

        print(f"{m:<8d} | {n_qubits_pce:<10d} | {m:<16d} | {pce_var:<12.6f} | {qaoa_var_str:<12} | {qnn_var_str:<12}")

    print("=" * 97)
    print("PCE qubit count grows as O(sqrt(m)); QAOA/QNN qubit count grows as O(m).")


if __name__ == "__main__":
    run_pce_barren_plateau_scaling_experiment()

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.qnn.pce_ansatz import build_pce_state_qnode
from src.analysis.pce_expressibility import compute_pce_fidelities, kl_divergence_haar


def run_pce_expressibility_experiment():
    n_qubits = 4
    depths = [1, 2, 3, 4]
    num_samples = 1000

    print("-" * 60)
    print(f"PCE EXPRESSIBILITY BENCHMARK (Qubits: {n_qubits})")
    print("-" * 60)

    for n_layers in depths:
        state_circuit = build_pce_state_qnode(n_qubits, n_layers)
        fidelities = compute_pce_fidelities(
            state_circuit, n_qubits, n_layers, num_samples=num_samples, seed=42 + n_layers
        )
        kl_div = kl_divergence_haar(fidelities, n_qubits)
        print(f"Depth (n_layers): {n_layers} | KL Divergence to Haar: {kl_div:.4f}")

    print("-" * 60)
    print("(Lower KL Divergence = Higher Expressibility)")


if __name__ == "__main__":
    run_pce_expressibility_experiment()

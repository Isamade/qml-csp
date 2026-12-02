from typing import Callable

import pennylane.numpy as np

from src.analysis.expressibility import kl_divergence_haar

__all__ = ["compute_pce_fidelities", "kl_divergence_haar"]


def compute_pce_fidelities(state_circuit: Callable, n_qubits: int, n_layers: int,
                            num_samples: int = 500, seed: int = None):
    """
    Computes state fidelities between pairs of random parameters for a PCE ansatz.

    Args:
        state_circuit: A PennyLane QNode returning qml.state(), built via
            src.models.qnn.pce_ansatz.build_pce_state_qnode.
        n_qubits: Number of qubits in the ansatz.
        n_layers: Number of ansatz entangling repetitions.
        num_samples: Number of parameter pairs to sample (fidelities calculated).
        seed: Random seed for reproducibility.

    Returns:
        List of fidelity values (floats between 0 and 1).
    """
    if seed is not None:
        np.random.seed(seed)

    weight_shape = (n_layers + 1, n_qubits, 2)
    fidelities = []

    for _ in range(num_samples):
        params1 = np.random.uniform(0, 2 * np.pi, size=weight_shape)
        params2 = np.random.uniform(0, 2 * np.pi, size=weight_shape)

        state1 = state_circuit(params1)
        state2 = state_circuit(params2)

        overlap = np.vdot(state1, state2)
        fidelity = np.abs(overlap) ** 2
        fidelities.append(float(fidelity))

    return fidelities

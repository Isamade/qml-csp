import networkx as nx
import pennylane as qml
import pennylane.numpy as np

from src.models.qnn.pce_encoding import generate_pauli_groups, build_pauli_observables
from src.models.qnn.pce_ansatz import build_pce_qnode
from src.training.optimization.pce_optimizer import pce_surrogate_loss


def sample_pce_gradients(n_qubits: int, n_layers: int, graph: nx.Graph, num_variables: int,
                          k: int = 2, num_samples: int = 50, seed: int = None):
    """
    Samples gradients of the PCE surrogate loss with respect to ansatz weights across
    random parameter initializations.

    Args:
        n_qubits: Number of qubits in the PCE ansatz.
        n_layers: Number of ansatz entangling repetitions.
        graph: The Max-Cut graph being encoded.
        num_variables: Number of classical variables (graph nodes) being encoded.
        k: Locality of the Pauli correlators.
        num_samples: Number of random initializations to sample.
        seed: Random seed.

    Returns:
        List of gradient arrays, one per sample.
    """
    if seed is not None:
        np.random.seed(seed)

    groups = generate_pauli_groups(n_qubits, num_variables, k)
    observables = build_pauli_observables(groups)
    qnode = build_pce_qnode(n_qubits, n_layers, observables)

    def cost_fn(params):
        expvals = qnode(params)
        return pce_surrogate_loss(expvals, graph)

    grad_fn = qml.grad(cost_fn)
    weight_shape = (n_layers + 1, n_qubits, 2)

    gradients = []
    for _ in range(num_samples):
        params = np.random.uniform(0, 2 * np.pi, size=weight_shape, requires_grad=True)
        gradients.append(grad_fn(params))

    return gradients


def calculate_pce_gradient_variance(n_qubits: int, n_layers: int, graph: nx.Graph, num_variables: int,
                                     k: int = 2, num_samples: int = 50, seed: int = 42,
                                     param_index=(0, 0, 0)) -> float:
    """
    Calculates the gradient variance for a PCE ansatz at random initialization.
    """
    gradients = sample_pce_gradients(n_qubits, n_layers, graph, num_variables, k, num_samples, seed)
    component_grads = [g[param_index] for g in gradients]
    return float(np.var(component_grads))

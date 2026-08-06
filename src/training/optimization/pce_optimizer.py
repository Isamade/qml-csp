import networkx as nx
import numpy as np
import pennylane as qml
import pennylane.numpy as pnp


def pce_surrogate_loss(expvals, graph: nx.Graph, alpha: float = 2.0, beta: float = 0.5):
    """
    Relaxed Max-Cut surrogate objective for Pauli Correlation Encoding:
    L = sum_(i,j in E) w_ij * tanh(alpha * <Pi>) * tanh(alpha * <Pj>) + L_reg
    L_reg = beta * nu * [mean(tanh(alpha * <P>)^2)]^2, nu = |E|/2 + (m-1)/4

    Args:
        expvals: Sequence of m Pauli-string expectation values, one per graph node.
        graph: The Max-Cut graph (node i's variable is encoded by expvals[i]).
        alpha: Sharpness of the tanh relaxation.
        beta: Regularization weight.

    Returns:
        Scalar loss (lower is better; minimizing favors more cut edges).
    """
    m = len(expvals)
    tanh_vals = [pnp.tanh(alpha * e) for e in expvals]

    cost = 0.0
    for u, v in graph.edges:
        w = graph[u][v].get('weight', 1.0)
        cost = cost + w * tanh_vals[u] * tanh_vals[v]

    num_edges = graph.number_of_edges()
    nu = num_edges / 2 + (m - 1) / 4
    mean_sq = sum(t ** 2 for t in tanh_vals) / m
    reg = beta * nu * (mean_sq ** 2)

    return cost + reg


def train_pce(qnode, graph: nx.Graph, n_qubits: int, n_layers: int,
              steps: int = 100, stepsize: float = 0.05,
              alpha: float = 2.0, beta: float = 0.5, seed: int = None):
    """
    Optimizes a PCE ansatz to minimize the relaxed Max-Cut surrogate loss.

    Args:
        qnode: QNode built via build_pce_qnode, returning Pauli expectation values.
        graph: The Max-Cut graph being solved.
        n_qubits: Number of qubits in the ansatz.
        n_layers: Number of ansatz entangling repetitions.
        steps: Number of optimization steps.
        stepsize: Learning rate for the optimizer.
        alpha: Sharpness of the tanh relaxation in the surrogate loss.
        beta: Regularization weight in the surrogate loss.
        seed: Random seed for parameter initialization.

    Returns:
        optimized_params: The best parameters found.
        cost_history: List of cost values at each step.
    """
    if seed is not None:
        pnp.random.seed(seed)

    weight_shape = (n_layers + 1, n_qubits, 2)
    params = pnp.random.uniform(0, 2 * np.pi, size=weight_shape, requires_grad=True)

    def cost_fn(p):
        expvals = qnode(p)
        return pce_surrogate_loss(expvals, graph, alpha=alpha, beta=beta)

    opt = qml.AdamOptimizer(stepsize=stepsize)
    cost_history = []

    for i in range(steps):
        params, cost = opt.step_and_cost(cost_fn, params)
        cost_history.append(cost)

        if (i + 1) % 20 == 0:
            print(f"Step {i+1:3d} | Cost: {cost:.4f}")

    return params, cost_history


def decode_pce_solution(expvals) -> np.ndarray:
    """
    Decodes Pauli expectation values into a binary partition: x_i = 0 if <Pi> >= 0 else 1.

    Args:
        expvals: Sequence of m Pauli-string expectation values.

    Returns:
        NumPy array of 0/1 assignments, suitable for evaluate_maxcut_cut_size.
    """
    return np.array([0 if float(e) >= 0 else 1 for e in expvals])

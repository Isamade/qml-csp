import pennylane as qml


def pce_ansatz(params, n_qubits: int, n_layers: int):
    """
    PennyLane equivalent of Qiskit's efficient_su2 ansatz used in the PCE tutorial:
    n_layers + 1 rotation blocks (RY then RZ per qubit) separated by n_layers
    linear-entanglement CNOT blocks.

    Args:
        params: Array of shape (n_layers + 1, n_qubits, 2).
        n_qubits: Number of qubits.
        n_layers: Number of entangling repetitions.
    """
    for layer in range(n_layers):
        for q in range(n_qubits):
            qml.RY(params[layer, q, 0], wires=q)
            qml.RZ(params[layer, q, 1], wires=q)
        for q in range(n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

    for q in range(n_qubits):
        qml.RY(params[n_layers, q, 0], wires=q)
        qml.RZ(params[n_layers, q, 1], wires=q)


def build_pce_qnode(n_qubits: int, n_layers: int, observables):
    """
    Builds a PennyLane QNode that runs the PCE ansatz and measures the given
    Pauli correlation observables.

    Args:
        n_qubits: Number of qubits.
        n_layers: Number of ansatz entangling repetitions.
        observables: List of PennyLane observables (see pce_encoding.build_pauli_observables).

    Returns:
        A QNode mapping params -> list of expectation values.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="backprop")
    def circuit(params):
        pce_ansatz(params, n_qubits, n_layers)
        return [qml.expval(o) for o in observables]

    return circuit


def build_pce_state_qnode(n_qubits: int, n_layers: int):
    """
    Builds a PennyLane QNode that runs the PCE ansatz and returns the statevector,
    for use in expressibility analysis.

    Args:
        n_qubits: Number of qubits.
        n_layers: Number of ansatz entangling repetitions.

    Returns:
        A QNode mapping params -> statevector.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="autograd")
    def circuit(params):
        pce_ansatz(params, n_qubits, n_layers)
        return qml.state()

    return circuit

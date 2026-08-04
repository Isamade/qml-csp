import pennylane as qml

def qaoa_layer(gamma, beta, cost_h, mixer_h):
    """
    Applies a single layer of QAOA (Cost + Mixer).
    """
    qml.ApproxTimeEvolution(cost_h, gamma, 1)
    qml.ApproxTimeEvolution(mixer_h, beta, 1)

def get_qaoa_circuit(n_qubits: int, p: int, cost_h: qml.Hamiltonian):
    """
    Creates a PennyLane QNode for the QAOA circuit.
    
    Args:
        n_qubits: Number of qubits in the circuit.
        p: Number of QAOA layers (depth).
        cost_h: The cost Hamiltonian to optimize.
        
    Returns:
        A function representing the parameterized quantum circuit.
    """
    # Create the mixer Hamiltonian: \sum_i X_i
    mixer_coeffs = [1.0] * n_qubits
    mixer_obs = [qml.PauliX(i) for i in range(n_qubits)]
    mixer_h = qml.Hamiltonian(mixer_coeffs, mixer_obs)
    
    # We use default.qubit for simulation
    dev = qml.device('default.qubit', wires=n_qubits)
    
    @qml.qnode(dev, diff_method="backprop")
    def circuit(params):
        """
        params: Array of shape (2, p), where params[0] are gammas and params[1] are betas.
        """
        # Initial state: uniform superposition
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
            
        gammas = params[0]
        betas = params[1]
        
        # Apply p layers
        for layer in range(p):
            qaoa_layer(gammas[layer], betas[layer], cost_h, mixer_h)
            
        # We want to minimize the expectation value of the cost Hamiltonian
        return qml.expval(cost_h)
        
    return circuit

def get_qaoa_probs_circuit(n_qubits: int, p: int, cost_h: qml.Hamiltonian):
    """
    Creates a PennyLane QNode that returns the probability distribution
    over computational basis states, useful for sampling the final solution.
    """
    mixer_coeffs = [1.0] * n_qubits
    mixer_obs = [qml.PauliX(i) for i in range(n_qubits)]
    mixer_h = qml.Hamiltonian(mixer_coeffs, mixer_obs)
    
    dev = qml.device('default.qubit', wires=n_qubits)
    
    @qml.qnode(dev)
    def circuit(params):
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
            
        gammas = params[0]
        betas = params[1]
        
        for layer in range(p):
            qaoa_layer(gammas[layer], betas[layer], cost_h, mixer_h)
            
        return qml.probs(wires=range(n_qubits))
        
    return circuit

def get_qaoa_state_circuit(n_qubits: int, p: int, cost_h: qml.Hamiltonian):
    """
    Creates a PennyLane QNode that returns the statevector of the QAOA circuit.
    This is useful for computing fidelities and expressibility metrics.
    """
    mixer_coeffs = [1.0] * n_qubits
    mixer_obs = [qml.PauliX(i) for i in range(n_qubits)]
    mixer_h = qml.Hamiltonian(mixer_coeffs, mixer_obs)
    
    dev = qml.device('default.qubit', wires=n_qubits)
    
    @qml.qnode(dev, interface="autograd")
    def circuit(params):
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
            
        gammas = params[0]
        betas = params[1]
        
        for layer in range(p):
            qaoa_layer(gammas[layer], betas[layer], cost_h, mixer_h)
            
        return qml.state()
        
    return circuit

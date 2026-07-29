import pennylane as qml
import pennylane.numpy as np
from typing import Callable
import scipy.stats

def compute_fidelities(state_circuit: Callable, p_layers: int, num_samples: int = 500, seed: int = None):
    """
    Computes state fidelities between pairs of random parameters for a parameterized quantum circuit.
    
    Args:
        state_circuit: A PennyLane QNode returning qml.state().
        p_layers: The depth parameter (p).
        num_samples: Number of parameter pairs to sample (fidelities calculated).
        seed: Random seed for reproducibility.
        
    Returns:
        List of fidelity values (floats between 0 and 1).
    """
    if seed is not None:
        np.random.seed(seed)
        
    fidelities = []
    
    for _ in range(num_samples):
        # Sample two independent sets of random parameters
        params1 = np.random.uniform(0, 2*np.pi, size=(2, p_layers))
        params2 = np.random.uniform(0, 2*np.pi, size=(2, p_layers))
        
        # Get statevectors
        state1 = state_circuit(params1)
        state2 = state_circuit(params2)
        
        # Calculate Fidelity F = |<state1|state2>|^2
        overlap = np.vdot(state1, state2)
        fidelity = np.abs(overlap)**2
        fidelities.append(float(fidelity))
        
    return fidelities

def kl_divergence_haar(fidelities: list, n_qubits: int, num_bins: int = 75):
    """
    Computes the KL divergence between the empirical fidelity distribution
    and the theoretical Haar distribution. A lower value indicates a more expressive circuit.
    
    Reference: Sim et al., "Expressibility and entangling capability of parameterized quantum circuits" (2019).
    
    Args:
        fidelities: List of sampled fidelities.
        n_qubits: Number of qubits in the system.
        num_bins: Number of bins for the probability histogram.
        
    Returns:
        KL divergence (float).
    """
    N = 2**n_qubits
    
    # Create empirical distribution histogram
    counts, bin_edges = np.histogram(fidelities, bins=num_bins, range=(0, 1), density=False)
    
    # Calculate analytical Haar distribution for the bin centers
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    haar_dist = (N - 1) * (1 - bin_centers)**(N - 2)
    
    # Normalize to probability mass functions
    P_empirical = counts / np.sum(counts)
    P_haar = haar_dist / np.sum(haar_dist)
    
    # Add small epsilon to avoid division by zero or log(0)
    epsilon = 1e-12
    P_empirical = np.where(P_empirical == 0, epsilon, P_empirical)
    P_haar = np.where(P_haar == 0, epsilon, P_haar)
    
    # Normalize again after adding epsilon
    P_empirical /= np.sum(P_empirical)
    P_haar /= np.sum(P_haar)
    
    # Compute Kullback-Leibler Divergence D(P_empirical || P_haar)
    kl_div = scipy.stats.entropy(P_empirical, P_haar)
    
    return float(kl_div)

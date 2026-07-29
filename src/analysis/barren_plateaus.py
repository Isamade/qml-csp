import pennylane as qml
import pennylane.numpy as np
from typing import Callable

def sample_gradients(circuit: Callable, p_layers: int, num_samples: int = 100, seed: int = None):
    """
    Samples gradients of a QAOA circuit over randomly initialized parameters.
    
    Args:
        circuit: A PennyLane QNode that returns an expectation value.
        p_layers: The number of QAOA layers (p).
        num_samples: Number of random parameter initializations to sample.
        seed: Random seed for reproducibility.
        
    Returns:
        A list of gradient arrays, one for each sample.
    """
    if seed is not None:
        np.random.seed(seed)
        
    grad_fn = qml.grad(circuit)
    gradients = []
    
    for _ in range(num_samples):
        # QAOA parameters are typically in [0, 2pi] or [0, pi]
        # Shape: (2, p) for gammas and betas
        params = np.random.uniform(0, 2 * np.pi, size=(2, p_layers), requires_grad=True)
        
        # Calculate the gradient evaluated at these random parameters
        grad = grad_fn(params)
        gradients.append(grad)
        
    return gradients

def calculate_gradient_variance(gradients: list, param_index: tuple = (0, 0)):
    """
    Calculates the variance of a specific parameter's gradient across samples.
    
    Args:
        gradients: List of gradient arrays (output of sample_gradients).
        param_index: Tuple (row, col) specifying which parameter's gradient variance to compute.
                     e.g., (0, 0) is the gamma for the first layer.
                     
    Returns:
        The variance of the specified gradient component.
    """
    # Extract the specific gradient component across all samples
    component_grads = [g[param_index[0], param_index[1]] for g in gradients]
    return np.var(component_grads)

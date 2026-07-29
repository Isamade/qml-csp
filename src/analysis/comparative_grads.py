import torch
import numpy as np
from src.models.qnn.ansatz import DataDrivenCSPQNN

def sample_qnn_gradients(n_qubits: int, n_layers: int = 2, num_samples: int = 50, seed: int = None):
    """
    Samples gradients of the QNN loss with respect to circuit weights across random graph inputs.
    
    Args:
        n_qubits: Number of qubits / nodes
        n_layers: Number of QNN layers
        num_samples: Number of random inputs to sample
        seed: Random seed
        
    Returns:
        List of gradient arrays for a selected weight parameter
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        
    model = DataDrivenCSPQNN(n_qubits=n_qubits, n_layers=n_layers)
    criterion = torch.nn.BCELoss()
    
    gradients = []
    
    for _ in range(num_samples):
        model.zero_grad()
        # Random input features in [0, pi]
        random_features = torch.tensor(np.random.uniform(0, np.pi, size=(1, n_qubits)), dtype=torch.float32)
        random_target = torch.tensor(np.random.choice([0.0, 1.0], size=(1, n_qubits)), dtype=torch.float32)
        
        preds = model(random_features)
        loss = criterion(preds, random_target)
        loss.backward()
        
        # Collect gradient of the first weight parameter
        grad_val = model.q_layer.weights.grad[0, 0, 0].item()
        gradients.append(grad_val)
        
    return gradients

def calculate_qnn_gradient_variance(n_qubits: int, n_layers: int = 2, num_samples: int = 50, seed: int = 42):
    """
    Calculates the gradient variance for a QNN at random initialization.
    """
    grads = sample_qnn_gradients(n_qubits, n_layers, num_samples, seed)
    return float(np.var(grads))

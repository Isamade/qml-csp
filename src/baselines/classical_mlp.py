import torch
import torch.nn as nn

class ClassicalCSPMLP(nn.Module):
    """
    Classical Feedforward Multi-Layer Perceptron (MLP) baseline model.
    Maps input graph feature vectors -> partition probabilities for each node.
    Parametrized to have a similar parameter scale to the QNN model.
    """
    def __init__(self, n_inputs: int, hidden_dim: int = 8):
        super().__init__()
        self.n_inputs = n_inputs
        
        self.net = nn.Sequential(
            nn.Linear(n_inputs, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_inputs),
            nn.Sigmoid()  # Output probabilities in [0, 1]
        )

    def forward(self, x):
        """
        Forward pass.
        x: Tensor of shape (batch_size, n_inputs)
        Returns: Probabilities of shape (batch_size, n_inputs)
        """
        return self.net(x)

import pennylane as qml
import torch
import torch.nn as nn
from src.models.qnn.encoders import angle_feature_encoder

def build_qnn_qnode(n_qubits: int, n_layers: int = 2):
    """
    Creates a PennyLane QNode for a data-driven QNN.
    Takes input features (rotation angles) and trainable weights.
    Returns expectation values <Z_i> for each qubit.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        # 1. Feature Encoding Layer
        angle_feature_encoder(inputs, wires=range(n_qubits))
        
        # 2. Strongly Entangling Parameterized Layers
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        
        # 3. Output Measurement: Expectation of PauliZ per qubit
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit

class DataDrivenCSPQNN(nn.Module):
    """
    PyTorch Module wrapping the PennyLane QNN QNode via TorchLayer.
    Maps input graph feature vectors -> partition probabilities for each node.
    """
    def __init__(self, n_qubits: int, n_layers: int = 2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        qnode = build_qnn_qnode(n_qubits, n_layers)
        
        # Shape for StronglyEntanglingLayers: (n_layers, n_qubits, 3)
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        
        self.q_layer = qml.qnn.TorchLayer(qnode, weight_shapes)

    def forward(self, x):
        """
        Forward pass.
        x: Tensor of shape (batch_size, n_qubits)
        Returns: Partition probabilities of shape (batch_size, n_qubits) in range [0, 1]
        """
        # q_layer returns expectation values in [-1, 1]
        expvals = self.q_layer(x)
        # Convert <Z> in [-1, 1] to probability p = (1 - <Z>) / 2 in [0, 1]
        probs = (1.0 - expvals) / 2.0
        return probs

import pennylane as qml
import torch
import torch.nn as nn
from src.models.qnn.encoders import angle_feature_encoder

def build_he_qnode(n_qubits: int, n_layers: int = 2):
    """
    Creates a PennyLane QNode for a Hardware-Efficient data-driven QNN.
    Takes input features (node degrees) and trainable weights.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        node_inputs = inputs[..., :n_qubits]
        # 1. Feature Encoding Layer
        angle_feature_encoder(node_inputs, wires=range(n_qubits))
        
        # 2. Strongly Entangling Parameterized Layers
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        
        # 3. Output Measurement
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit

def build_dense_qaoa_qnode(n_qubits: int, n_layers: int = 2):
    """
    Creates a PennyLane QNode for a Dense Problem-Inspired QNN (QAOA-like).
    Takes input features (node degrees + flattened adj) and trainable weights.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        node_inputs = inputs[..., :n_qubits]
        edge_inputs = inputs[..., n_qubits:]
        
        # 1. Feature Encoding Layer (Node Degrees)
        angle_feature_encoder(node_inputs, wires=range(n_qubits))
        
        # 2. Alternating QAOA-like Layers
        for layer in range(n_layers):
            gamma = weights[layer, 0]
            beta = weights[layer, 1]
            
            # Entangling Cost Layer (Dense ZZ, masked by edge existence)
            edge_idx = 0
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    weight = gamma * edge_inputs[..., edge_idx]
                    qml.IsingZZ(weight, wires=[i, j])
                    edge_idx += 1
                    
            # Mixer Layer (RX)
            for i in range(n_qubits):
                qml.RX(beta, wires=i)
                
        # 3. Output Measurement
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit

class DataDrivenCSPQNN(nn.Module):
    """
    PyTorch Module wrapping the PennyLane QNN QNode via TorchLayer.
    Maps input graph feature vectors -> partition probabilities for each node.
    """
    def __init__(self, n_qubits: int, n_layers: int = 2, ansatz_type: str = "hardware_efficient"):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.ansatz_type = ansatz_type
        
        if ansatz_type == "hardware_efficient":
            qnode = build_he_qnode(n_qubits, n_layers)
            weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        elif ansatz_type == "dense_problem_inspired":
            qnode = build_dense_qaoa_qnode(n_qubits, n_layers)
            weight_shapes = {"weights": (n_layers, 2)}
        else:
            raise ValueError(f"Unknown ansatz_type: {ansatz_type}")
            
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

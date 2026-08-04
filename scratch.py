import torch
import pennylane as qml
from torch import nn

n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def circuit(inputs, weights):
    node_inputs = inputs[..., :n_qubits]
    qml.AngleEmbedding(node_inputs, wires=range(n_qubits), rotation='X')
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

weight_shapes = {"weights": (2, n_qubits, 3)}
q_layer = qml.qnn.TorchLayer(circuit, weight_shapes)

x = torch.rand(16, 10)
print(q_layer(x).shape)

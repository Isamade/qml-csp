import pennylane as qml

def angle_feature_encoder(features, wires):
    """
    Encodes feature values into qubit rotation angles using RX rotations.
    
    Args:
        features: Tensor/array of shape (n_qubits,) containing angles.
        wires: Qubit wire labels.
    """
    qml.AngleEmbedding(features, wires=wires, rotation='X')

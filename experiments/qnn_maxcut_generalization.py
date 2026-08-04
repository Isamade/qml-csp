import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from torch.utils.data import DataLoader
from src.training.learning.dataset import CSPMaxCutDataset
from src.models.qnn.ansatz import DataDrivenCSPQNN
from src.training.learning.qnn_trainer import train_qnn_model

def run_qnn_generalization_experiment(ansatz_type: str = "dense_problem_inspired"):
    """
    Runs an end-to-end experiment evaluating how well a data-driven QNN 
    generalizes to unseen Max-Cut problem instances.
    """
    n_nodes = 4
    n_layers = 2
    train_size = 80
    test_size = 20
    batch_size = 16
    epochs = 15
    lr = 0.03
    
    print("=" * 65)
    print(f"Data-Driven QNN Max-Cut Generalization Benchmark")
    print(f"Ansatz: {ansatz_type} | Nodes: {n_nodes} | QNN Layers: {n_layers} | Train: {train_size} | Test: {test_size}")
    print("=" * 65)
    
    # 1. Generate Datasets
    print("\nGenerating graph datasets and exact classical target solutions...")
    include_adj = (ansatz_type == "dense_problem_inspired")
    train_dataset = CSPMaxCutDataset(num_instances=train_size, n_nodes=n_nodes, p_edge=0.5, seed=42, include_adj=include_adj)
    test_dataset = CSPMaxCutDataset(num_instances=test_size, n_nodes=n_nodes, p_edge=0.5, seed=100, include_adj=include_adj)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 2. Build QNN Model
    print("\nInitializing PyTorch PennyLane QNN model...")
    model = DataDrivenCSPQNN(n_qubits=n_nodes, n_layers=n_layers, ansatz_type=ansatz_type)
    
    # 3. Train Model & Benchmark Generalization
    history = train_qnn_model(model, train_loader, test_loader, epochs=epochs, lr=lr)
    
    print("\n" + "=" * 65)
    print(f"Final Generalization Test Accuracy (Bit Match): {history['test_acc'][-1]*100:.2f}%")
    print(f"Final Test Loss: {history['test_loss'][-1]:.4f}")
    print("=" * 65)

if __name__ == "__main__":
    run_qnn_generalization_experiment()

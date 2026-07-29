import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import pennylane.numpy as pnp
from torch.utils.data import DataLoader

from src.problems.maxcut import generate_erdos_renyi_graph, get_maxcut_hamiltonian, evaluate_maxcut_cut_size
from src.models.vqa.qaoa import get_qaoa_probs_circuit, get_qaoa_circuit
from src.training.optimization.vqa_optimizer import train_vqa
from src.training.learning.dataset import CSPMaxCutDataset, solve_maxcut_brute_force
from src.models.qnn.ansatz import DataDrivenCSPQNN
from src.training.learning.qnn_trainer import train_qnn_model
from src.baselines.simulated_annealing import solve_maxcut_simulated_annealing
from src.baselines.classical_mlp import ClassicalCSPMLP

def run_full_paradigm_benchmark():
    """
    Runs a comprehensive benchmark comparing 4 paradigms on Max-Cut CSP instances:
    1. QAOA (Variational Quantum Algorithm)
    2. Data-Driven QNN (Quantum Neural Network)
    3. Simulated Annealing (Quantum-Inspired / Classical Heuristic)
    4. Classical MLP (Feedforward Neural Network)
    """
    n_nodes = 4
    num_train_instances = 60
    num_test_instances = 15
    p_layers = 2
    
    print("=" * 75)
    print("UNIFIED BENCHMARK: QAOA vs QNN vs SIMULATED ANNEALING vs CLASSICAL MLP")
    print(f"Nodes: {n_nodes} | Train Instances: {num_train_instances} | Test Instances: {num_test_instances}")
    print("=" * 75)
    
    # 1. Prepare Datasets for Learning Approaches (QNN & Classical MLP)
    print("\n[1/4] Preparing Datasets & Training Learning-Based Models...")
    train_dataset = CSPMaxCutDataset(num_instances=num_train_instances, n_nodes=n_nodes, p_edge=0.5, seed=42)
    test_dataset = CSPMaxCutDataset(num_instances=num_test_instances, n_nodes=n_nodes, p_edge=0.5, seed=200)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Train QNN Model
    print(" -> Training Data-Driven QNN...")
    qnn_model = DataDrivenCSPQNN(n_qubits=n_nodes, n_layers=p_layers)
    train_qnn_model(qnn_model, train_loader, test_loader, epochs=10, lr=0.03)
    
    # Train Classical MLP Model
    print("\n -> Training Classical MLP Baseline...")
    mlp_model = ClassicalCSPMLP(n_inputs=n_nodes, hidden_dim=8)
    mlp_opt = torch.optim.Adam(mlp_model.parameters(), lr=0.03)
    mlp_criterion = torch.nn.BCELoss()
    
    for epoch in range(10):
        mlp_model.train()
        for feats, targets in train_loader:
            mlp_opt.zero_grad()
            preds = mlp_model(feats)
            loss = mlp_criterion(preds, targets)
            loss.backward()
            mlp_opt.step()
            
    # 2. Evaluate all 4 Paradigms on the Test Set
    print("\n[2/4] Benchmarking Paradigms on Test Graph Instances...")
    
    results = {
        "QAOA": {"cut_ratios": [], "time": 0.0},
        "QNN": {"cut_ratios": [], "time": 0.0},
        "Simulated Annealing": {"cut_ratios": [], "time": 0.0},
        "Classical MLP": {"cut_ratios": [], "time": 0.0}
    }
    
    for idx in range(num_test_instances):
        graph = test_dataset.graphs[idx]
        opt_bitstring, max_cut = solve_maxcut_brute_force(graph)
        feat = test_dataset.features[idx].unsqueeze(0)
        
        if max_cut == 0:
            continue
            
        # A. QAOA Optimization
        t0 = time.time()
        cost_h = get_maxcut_hamiltonian(graph)
        qaoa_circuit = get_qaoa_circuit(n_nodes, p_layers, cost_h)
        pnp.random.seed(42 + idx)
        init_params = pnp.random.uniform(0, np.pi, size=(2, p_layers), requires_grad=True)
        opt_params, _ = train_vqa(qaoa_circuit, init_params, steps=30, stepsize=0.1)
        probs_circuit = get_qaoa_probs_circuit(n_nodes, p_layers, cost_h)
        probs = probs_circuit(opt_params)
        best_qaoa_state_idx = int(np.argmax(probs))
        # Convert index to bitstring
        qaoa_bitstring = [int(x) for x in format(best_qaoa_state_idx, f'0{n_nodes}b')]
        qaoa_cut = evaluate_maxcut_cut_size(graph, qaoa_bitstring)
        results["QAOA"]["time"] += (time.time() - t0)
        results["QAOA"]["cut_ratios"].append(qaoa_cut / max_cut)
        
        # B. QNN Inference
        t0 = time.time()
        qnn_model.eval()
        with torch.no_grad():
            qnn_probs = qnn_model(feat)[0]
            qnn_bitstring = (qnn_probs >= 0.5).int().tolist()
            qnn_cut = evaluate_maxcut_cut_size(graph, qnn_bitstring)
        results["QNN"]["time"] += (time.time() - t0)
        results["QNN"]["cut_ratios"].append(qnn_cut / max_cut)
        
        # C. Simulated Annealing
        t0 = time.time()
        sa_bitstring, sa_cut = solve_maxcut_simulated_annealing(graph, seed=42+idx)
        results["Simulated Annealing"]["time"] += (time.time() - t0)
        results["Simulated Annealing"]["cut_ratios"].append(sa_cut / max_cut)
        
        # D. Classical MLP Inference
        t0 = time.time()
        mlp_model.eval()
        with torch.no_grad():
            mlp_probs = mlp_model(feat)[0]
            mlp_bitstring = (mlp_probs >= 0.5).int().tolist()
            mlp_cut = evaluate_maxcut_cut_size(graph, mlp_bitstring)
        results["Classical MLP"]["time"] += (time.time() - t0)
        results["Classical MLP"]["cut_ratios"].append(mlp_cut / max_cut)
        
    # 3. Print Final Benchmark Summary Table
    print("\n" + "=" * 75)
    print("BENCHMARK RESULTS SUMMARY (Mean Cut Ratio = Found Cut / Optimal Cut)")
    print("=" * 75)
    print(f"{'Paradigm':<24} | {'Mean Cut Ratio':<18} | {'Total Test Time (s)':<20}")
    print("-" * 75)
    
    for paradigm, data in results.items():
        mean_ratio = np.mean(data["cut_ratios"]) * 100
        total_time = data["time"]
        print(f"{paradigm:<24} | {mean_ratio:<17.2f}% | {total_time:<20.4f}")
        
    print("=" * 75)
    print("Unified Benchmark Complete.")

if __name__ == "__main__":
    run_full_paradigm_benchmark()

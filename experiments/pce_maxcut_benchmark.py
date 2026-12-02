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

from src.models.qnn.pce_encoding import num_qubits_for_variables, generate_pauli_groups, build_pauli_observables
from src.models.qnn.pce_ansatz import build_pce_qnode
from src.training.optimization.pce_optimizer import train_pce, decode_pce_solution


def run_pce_maxcut_benchmark():
    """
    Sweeps graph size (number of nodes) and compares Max-Cut solution quality,
    qubit usage, and wall-clock time across paradigms.

    For small graphs (nodes <= small_size_limit), runs a full apples-to-apples
    comparison against brute-force optimal: PCE, QAOA, QNN, Simulated Annealing,
    Classical MLP. Beyond that, brute force and one-qubit-per-node QAOA/QNN
    simulation become infeasible, so only PCE and Simulated Annealing are run,
    with Simulated Annealing's result used as the quality reference.
    """
    p_layers = 2
    p_edge = 0.5
    small_size_limit = 12
    num_small_test_instances = 5
    node_counts = [8, 12, 16, 32, 64]

    print("=" * 90)
    print("PCE MAX-CUT SOLVE BENCHMARK: SOLUTION QUALITY / QUBITS / TIME vs GRAPH SIZE")
    print(f"(Full paradigm comparison for nodes <= {small_size_limit}; PCE vs Simulated Annealing beyond that)")
    print("=" * 90)

    for n_nodes in node_counts:
        print(f"\n--- Graph Size: {n_nodes} nodes ---")
        n_qubits_pce = num_qubits_for_variables(n_nodes, k=2)
        groups = generate_pauli_groups(n_qubits_pce, n_nodes, k=2)
        observables = build_pauli_observables(groups)
        pce_qnode = build_pce_qnode(n_qubits_pce, p_layers, observables)

        if n_nodes <= small_size_limit:
            train_dataset = CSPMaxCutDataset(num_instances=30, n_nodes=n_nodes, p_edge=p_edge, seed=42)
            test_dataset = CSPMaxCutDataset(num_instances=num_small_test_instances, n_nodes=n_nodes, p_edge=p_edge, seed=200)
            train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

            qnn_model = DataDrivenCSPQNN(n_qubits=n_nodes, n_layers=p_layers)
            train_qnn_model(qnn_model, train_loader, test_loader, epochs=8, lr=0.03)

            mlp_model = ClassicalCSPMLP(n_inputs=n_nodes, hidden_dim=8)
            mlp_opt = torch.optim.Adam(mlp_model.parameters(), lr=0.03)
            mlp_criterion = torch.nn.BCELoss()
            for _ in range(8):
                mlp_model.train()
                for feats, targets in train_loader:
                    mlp_opt.zero_grad()
                    preds = mlp_model(feats)
                    loss = mlp_criterion(preds, targets)
                    loss.backward()
                    mlp_opt.step()

            results = {
                "PCE": {"cut_ratios": [], "time": 0.0, "qubits": n_qubits_pce},
                "QAOA": {"cut_ratios": [], "time": 0.0, "qubits": n_nodes},
                "QNN": {"cut_ratios": [], "time": 0.0, "qubits": n_nodes},
                "Simulated Annealing": {"cut_ratios": [], "time": 0.0, "qubits": 0},
                "Classical MLP": {"cut_ratios": [], "time": 0.0, "qubits": 0},
            }

            for idx in range(num_small_test_instances):
                graph = test_dataset.graphs[idx]
                opt_bitstring, max_cut = solve_maxcut_brute_force(graph)
                feat = test_dataset.features[idx].unsqueeze(0)

                if max_cut == 0:
                    continue

                t0 = time.time()
                pce_params, _ = train_pce(pce_qnode, graph, n_qubits_pce, p_layers, steps=100, stepsize=0.05, seed=42 + idx)
                pce_expvals = pce_qnode(pce_params)
                pce_bitstring = decode_pce_solution(pce_expvals)
                pce_cut = evaluate_maxcut_cut_size(graph, pce_bitstring)
                results["PCE"]["time"] += (time.time() - t0)
                results["PCE"]["cut_ratios"].append(pce_cut / max_cut)

                t0 = time.time()
                cost_h = get_maxcut_hamiltonian(graph)
                qaoa_circuit = get_qaoa_circuit(n_nodes, p_layers, cost_h)
                pnp.random.seed(42 + idx)
                init_params = pnp.random.uniform(0, np.pi, size=(2, p_layers), requires_grad=True)
                qaoa_params, _ = train_vqa(qaoa_circuit, init_params, steps=30, stepsize=0.1)
                probs_circuit = get_qaoa_probs_circuit(n_nodes, p_layers, cost_h)
                probs = probs_circuit(qaoa_params)
                best_state_idx = int(np.argmax(probs))
                qaoa_bitstring = [int(x) for x in format(best_state_idx, f'0{n_nodes}b')]
                qaoa_cut = evaluate_maxcut_cut_size(graph, qaoa_bitstring)
                results["QAOA"]["time"] += (time.time() - t0)
                results["QAOA"]["cut_ratios"].append(qaoa_cut / max_cut)

                t0 = time.time()
                qnn_model.eval()
                with torch.no_grad():
                    qnn_probs = qnn_model(feat)[0]
                    qnn_bitstring = (qnn_probs >= 0.5).int().tolist()
                    qnn_cut = evaluate_maxcut_cut_size(graph, qnn_bitstring)
                results["QNN"]["time"] += (time.time() - t0)
                results["QNN"]["cut_ratios"].append(qnn_cut / max_cut)

                t0 = time.time()
                sa_bitstring, sa_cut = solve_maxcut_simulated_annealing(graph, seed=42 + idx)
                results["Simulated Annealing"]["time"] += (time.time() - t0)
                results["Simulated Annealing"]["cut_ratios"].append(sa_cut / max_cut)

                t0 = time.time()
                mlp_model.eval()
                with torch.no_grad():
                    mlp_probs = mlp_model(feat)[0]
                    mlp_bitstring = (mlp_probs >= 0.5).int().tolist()
                    mlp_cut = evaluate_maxcut_cut_size(graph, mlp_bitstring)
                results["Classical MLP"]["time"] += (time.time() - t0)
                results["Classical MLP"]["cut_ratios"].append(mlp_cut / max_cut)

            print(f"{'Paradigm':<22} | {'Qubits':<8} | {'Mean Cut Ratio':<16} | {'Total Time (s)':<15}")
            print("-" * 70)
            for paradigm, data in results.items():
                if not data["cut_ratios"]:
                    continue
                mean_ratio = np.mean(data["cut_ratios"]) * 100
                print(f"{paradigm:<22} | {data['qubits']:<8d} | {mean_ratio:<15.2f}% | {data['time']:<15.4f}")

        else:
            graph = generate_erdos_renyi_graph(n_nodes, p_edge, seed=42)

            t0 = time.time()
            sa_bitstring, sa_cut = solve_maxcut_simulated_annealing(graph, seed=42)
            sa_time = time.time() - t0

            t0 = time.time()
            pce_params, _ = train_pce(pce_qnode, graph, n_qubits_pce, p_layers, steps=150, stepsize=0.05, seed=42)
            pce_expvals = pce_qnode(pce_params)
            pce_bitstring = decode_pce_solution(pce_expvals)
            pce_cut = evaluate_maxcut_cut_size(graph, pce_bitstring)
            pce_time = time.time() - t0

            reference_cut = max(sa_cut, 1)
            print(f"{'Paradigm':<22} | {'Qubits':<8} | {'Cut / SA-Reference':<18} | {'Time (s)':<10}")
            print("-" * 70)
            print(f"{'PCE':<22} | {n_qubits_pce:<8d} | {pce_cut / reference_cut * 100:<17.2f}% | {pce_time:<10.4f}")
            print(f"{'Simulated Annealing':<22} | {'-':<8} | {'100.00%':<18} | {sa_time:<10.4f}")

    print("\n" + "=" * 90)
    print("PCE Max-Cut Benchmark Complete.")


if __name__ == "__main__":
    run_pce_maxcut_benchmark()

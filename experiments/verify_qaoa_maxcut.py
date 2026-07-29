import os
import sys

# Add the project root to the path so we can import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pennylane.numpy as np
from src.problems.maxcut import generate_erdos_renyi_graph, get_maxcut_hamiltonian
from src.models.vqa.qaoa import get_qaoa_circuit
from src.training.optimization.vqa_optimizer import train_vqa

def main():
    # 1. Generate a small 4-node graph
    n_nodes = 4
    p_edge = 0.5
    graph = generate_erdos_renyi_graph(n_nodes, p_edge, seed=42)
    print(f"Generated graph with {len(graph.nodes)} nodes and {len(graph.edges)} edges.")
    print("Edges:", list(graph.edges))
    
    # 2. Get the cost Hamiltonian
    cost_h = get_maxcut_hamiltonian(graph)
    
    # 3. Build QAOA circuit
    p_layers = 2
    circuit = get_qaoa_circuit(n_nodes, p_layers, cost_h)
    
    # 4. Initialize parameters
    # shape: (2, p_layers) - row 0 for gammas, row 1 for betas
    np.random.seed(42)
    init_params = np.random.uniform(0, np.pi, size=(2, p_layers), requires_grad=True)
    
    # 5. Train
    print("\nStarting QAOA optimization...")
    opt_params, cost_history = train_vqa(circuit, init_params, steps=100, stepsize=0.1)
    
    print("\nOptimization complete!")
    print(f"Final Cost (Energy): {cost_history[-1]:.4f}")
    print(f"Optimized Parameters:\n{opt_params}")
    
if __name__ == "__main__":
    main()

import os
import sys

# Add the project root to the path so we can import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pennylane.numpy as np
from src.problems.maxcut import generate_erdos_renyi_graph, get_maxcut_hamiltonian, evaluate_maxcut_cut_size
from src.models.vqa.qaoa import get_qaoa_circuit, get_qaoa_probs_circuit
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
    
    # 6. Extract the actual node split (bitstring)
    print("\nExtracting the final node partition...")
    # Get a circuit that returns the probability of each state instead of energy
    probs_circuit = get_qaoa_probs_circuit(n_nodes, p_layers, cost_h)
    
    # Plug in our optimized parameters
    probs = probs_circuit(opt_params)
    
    # Find the state with the highest probability
    best_state_index = int(np.argmax(probs))
    
    # Convert that index to a binary string (e.g., 5 -> '0101' for 4 nodes)
    best_bitstring = [int(x) for x in format(best_state_index, f'0{n_nodes}b')]
    
    # Evaluate how many edges this split actually cuts
    actual_cut_size = evaluate_maxcut_cut_size(graph, best_bitstring)
    
    print(f"Most probable bitstring: {best_bitstring}")
    print(f"Number of edges cut:     {actual_cut_size} out of {len(graph.edges)}")
    
if __name__ == "__main__":
    main()

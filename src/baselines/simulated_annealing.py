import numpy as np
import networkx as nx
from src.problems.maxcut import evaluate_maxcut_cut_size

def solve_maxcut_simulated_annealing(graph: nx.Graph, initial_temp: float = 10.0, 
                                      cooling_rate: float = 0.95, max_steps: int = 500, 
                                      seed: int = None):
    """
    Solves Max-Cut on a graph using Simulated Annealing.
    
    Args:
        graph: networkx Graph
        initial_temp: Starting temperature
        cooling_rate: Temperature decay factor per step
        max_steps: Maximum annealing iterations
        seed: Random seed
        
    Returns:
        best_bitstring: np.ndarray of shape (N,)
        best_cut: int (maximum cut size found)
    """
    if seed is not None:
        np.random.seed(seed)
        
    n_nodes = len(graph.nodes)
    if n_nodes == 0:
        return np.array([]), 0
        
    # Random initial state s in {0, 1}^N
    current_state = np.random.choice([0, 1], size=n_nodes).astype(int)
    current_cut = evaluate_maxcut_cut_size(graph, current_state)
    
    best_state = current_state.copy()
    best_cut = current_cut
    
    temp = initial_temp
    
    for _ in range(max_steps):
        if temp <= 1e-4:
            break
            
        # Flip a random node
        flip_node = np.random.randint(0, n_nodes)
        candidate_state = current_state.copy()
        candidate_state[flip_node] = 1 - candidate_state[flip_node]
        
        candidate_cut = evaluate_maxcut_cut_size(graph, candidate_state)
        
        # Energy change: we want to maximize cut size, so delta_energy = current_cut - candidate_cut
        delta_cost = current_cut - candidate_cut
        
        if delta_cost < 0:
            # Better cut found
            current_state = candidate_state
            current_cut = candidate_cut
            if current_cut > best_cut:
                best_state = current_state.copy()
                best_cut = current_cut
        else:
            # Worse cut: accept with Metropolis probability
            prob = np.exp(-delta_cost / temp)
            if np.random.rand() < prob:
                current_state = candidate_state
                current_cut = candidate_cut
                
        temp *= cooling_rate
        
    return best_state, best_cut

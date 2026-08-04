import networkx as nx
import pennylane as qml
import numpy as np

def generate_erdos_renyi_graph(n_nodes: int, p: float, seed: int = None) -> nx.Graph:
    """
    Generates a random Erdős-Rényi graph.
    
    Args:
        n_nodes: Number of nodes.
        p: Probability for edge creation.
        seed: Random seed for reproducibility.
        
    Returns:
        A networkx Graph object.
    """
    return nx.erdos_renyi_graph(n_nodes, p, seed=seed)

def get_maxcut_hamiltonian(graph: nx.Graph) -> qml.Hamiltonian:
    """
    Generates the Max-Cut Cost Hamiltonian for a given graph.
    
    The Max-Cut objective is to maximize C = 1/2 \sum_{(i,j) \in E} (1 - Z_i Z_j).
    For minimization in QAOA, we drop the constants and minimize H_C = \sum_{(i,j) \in E} Z_i Z_j.
    
    Args:
        graph: The input networkx graph.
        
    Returns:
        A PennyLane Hamiltonian representing the Max-Cut cost.
    """
    coeffs = []
    observables = []
    num_edges = len(graph.edges)
    
    if num_edges == 0:
        # Edge case: empty graph
        return qml.Hamiltonian([0.0], [qml.Identity(0)])
        
    weight = 1.0 / num_edges
    
    for u, v in graph.edges:
        coeffs.append(weight)
        observables.append(qml.PauliZ(u) @ qml.PauliZ(v))
        
    return qml.Hamiltonian(coeffs, observables)

def evaluate_maxcut_cut_size(graph: nx.Graph, bitstring: list) -> int:
    """
    Evaluates the actual cut size of a given bitstring for a graph.
    
    Args:
        graph: The input networkx graph.
        bitstring: A list of 0s and 1s representing the node partition.
        
    Returns:
        The number of edges cut.
    """
    cut_size = 0
    for u, v in graph.edges:
        if bitstring[u] != bitstring[v]:
            cut_size += 1
    return cut_size

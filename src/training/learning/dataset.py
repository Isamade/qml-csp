import itertools
import networkx as nx
import numpy as np
import torch
from torch.utils.data import Dataset
from src.problems.maxcut import generate_erdos_renyi_graph, evaluate_maxcut_cut_size

def solve_maxcut_brute_force(graph: nx.Graph):
    """
    Finds the exact optimal Max-Cut partition bitstring for small graphs.
    
    Args:
        graph: networkx Graph
        
    Returns:
        best_bitstring: np.ndarray of shape (N,) containing 0s and 1s
        max_cut: int representing maximum cut size
    """
    n_nodes = len(graph.nodes)
    best_cut = -1
    best_bitstrings = []
    
    # Iterate over all 2^N bitstrings
    for p in itertools.product([0, 1], repeat=n_nodes):
        cut_size = evaluate_maxcut_cut_size(graph, p)
        if cut_size > best_cut:
            best_cut = cut_size
            best_bitstrings = [np.array(p, dtype=np.float32)]
        elif cut_size == best_cut:
            best_bitstrings.append(np.array(p, dtype=np.float32))
            
    # Select first optimal partition (note: bitwise complement is also optimal)
    return best_bitstrings[0], best_cut

def extract_graph_features(graph: nx.Graph, include_adj: bool = False) -> np.ndarray:
    """
    Extracts a feature vector for a graph instance to feed into the QNN encoder.
    Uses normalized node degrees as primary node features.
    If include_adj is True, appends the flattened upper triangle of the adjacency matrix.
    
    Args:
        graph: networkx Graph
        include_adj: whether to include the flattened adjacency matrix
        
    Returns:
        Feature array.
    """
    n_nodes = len(graph.nodes)
    degrees = np.array([deg for _, deg in graph.degree()], dtype=np.float32)
    max_possible_deg = max(1, n_nodes - 1)
    
    # Scale to [0, pi] for angle encoding
    features = (degrees / max_possible_deg) * np.pi
    
    if include_adj:
        adj = nx.to_numpy_array(graph).astype(np.float32)
        adj_flat = adj[np.triu_indices(n_nodes, k=1)]
        features = np.concatenate([features, adj_flat])
        
    return features

class CSPMaxCutDataset(Dataset):
    """
    PyTorch Dataset containing Max-Cut graph instances, feature encodings, and optimal partitions.
    """
    def __init__(self, num_instances: int = 100, n_nodes: int = 4, p_edge: float = 0.5, seed: int = 42, include_adj: bool = False):
        super().__init__()
        self.num_instances = num_instances
        self.n_nodes = n_nodes
        self.p_edge = p_edge
        self.include_adj = include_adj
        
        self.features = []
        self.targets = []
        self.graphs = []
        
        np.random.seed(seed)
        seeds = np.random.randint(0, 100000, size=num_instances)
        
        for idx in range(num_instances):
            g = generate_erdos_renyi_graph(n_nodes, p_edge, seed=int(seeds[idx]))
            opt_bitstring, _ = solve_maxcut_brute_force(g)
            feat = extract_graph_features(g, include_adj=self.include_adj)
            
            self.graphs.append(g)
            self.features.append(feat)
            self.targets.append(opt_bitstring)
            
        self.features = torch.tensor(np.array(self.features), dtype=torch.float32)
        self.targets = torch.tensor(np.array(self.targets), dtype=torch.float32)

    def __len__(self):
        return self.num_instances

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

import pennylane as qml
import numpy as np

def train_vqa(circuit, init_params, steps: int = 100, stepsize: float = 0.05):
    """
    Optimizes a parameterized VQA circuit using gradient descent.
    
    Args:
        circuit: The PennyLane QNode to minimize.
        init_params: Initial parameters (numpy array).
        steps: Number of optimization steps.
        stepsize: Learning rate for the optimizer.
        
    Returns:
        optimized_params: The best parameters found.
        cost_history: List of cost values at each step.
    """
    opt = qml.AdamOptimizer(stepsize=stepsize)
    params = init_params
    
    cost_history = []
    
    for i in range(steps):
        params, cost = opt.step_and_cost(circuit, params)
        cost_history.append(cost)
        
        if (i + 1) % 20 == 0:
            print(f"Step {i+1:3d} | Cost: {cost:.4f}")
            
    return params, cost_history

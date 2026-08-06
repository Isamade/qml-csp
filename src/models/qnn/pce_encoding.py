import itertools
import math

import pennylane as qml

_PAULI_MAP = {'X': qml.PauliX, 'Y': qml.PauliY, 'Z': qml.PauliZ}


def num_qubits_for_variables(num_variables: int, k: int = 2) -> int:
    """
    Smallest number of qubits n such that 3 * C(n, k) >= num_variables, i.e. enough
    k-body Pauli strings (across the X, Y, Z bases) exist to encode num_variables
    classical variables.

    Args:
        num_variables: Number of classical variables to encode (e.g. graph nodes).
        k: Locality of the Pauli correlators (number of qubits per Pauli string).

    Returns:
        Minimum qubit count n.
    """
    n = k
    while 3 * math.comb(n, k) < num_variables:
        n += 1
    return n


def generate_pauli_groups(n_qubits: int, num_variables: int, k: int = 2):
    """
    Assigns each of num_variables classical variables a distinct k-qubit Pauli string,
    cycling through the X, Y, Z bases and combinations of qubit indices.

    Args:
        n_qubits: Number of available qubits.
        num_variables: Number of classical variables needing an encoding.
        k: Locality of each Pauli string.

    Returns:
        List of (basis, qubit_indices) tuples, one per variable.
    """
    bases = ['X', 'Y', 'Z']
    combos = list(itertools.combinations(range(n_qubits), k))

    groups = []
    for basis in bases:
        for combo in combos:
            groups.append((basis, combo))
            if len(groups) == num_variables:
                return groups

    raise ValueError(
        f"n_qubits={n_qubits} only supports {len(groups)} k={k}-body Pauli strings, "
        f"but num_variables={num_variables} were requested."
    )


def build_pauli_observables(groups):
    """
    Converts (basis, qubit_indices) groups into PennyLane tensor-product observables.

    Args:
        groups: List of (basis, qubit_indices) tuples, as returned by generate_pauli_groups.

    Returns:
        List of PennyLane observables, one per group.
    """
    observables = []
    for basis, qubit_indices in groups:
        pauli_cls = _PAULI_MAP[basis]
        ops = [pauli_cls(w) for w in qubit_indices]
        obs = ops[0]
        for op in ops[1:]:
            obs = obs @ op
        observables.append(obs)
    return observables

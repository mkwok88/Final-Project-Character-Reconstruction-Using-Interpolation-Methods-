"""
Lagrange polynomial interpolation.

Given n+1 nodes t_0, ..., t_n with values f(t_0), ..., f(t_n), the unique
polynomial of degree <= n passing through all of them is

    P(t) = sum_{k=0}^{n} L_{n,k}(t) f(t_k),
    L_{n,k}(t) = prod_{i=0, i != k}^{n} (t - t_i) / (t_k - t_i).

A single high-degree polynomial through equally spaced nodes oscillates
badly near the ends of the interval (Runge's phenomenon), so keeping MORE
points can make the reconstruction WORSE.
"""

import numpy as np


def _to_unit_interval(t, a, b):
    """Map [a, b] -> [-1, 1]. Keeps the products in L_{n,k}(t) well scaled."""
    return 2.0 * (np.asarray(t, dtype=np.longdouble) - a) / (b - a) - 1.0


def lagrange_interpolate(t_nodes, f_nodes, t_eval):
    """
    Evaluate the Lagrange interpolating polynomial through (t_nodes, f_nodes).

    Parameters
    ----------
    t_nodes : 1-D array of distinct parameter values
    f_nodes : 1-D array of values at t_nodes
    t_eval  : 1-D array of parameter values to evaluate at

    Returns
    -------
    1-D array of P(t_eval)
    """
    t_nodes = np.asarray(t_nodes, dtype=np.longdouble)
    f_nodes = np.asarray(f_nodes, dtype=np.longdouble)
    t_eval = np.asarray(t_eval, dtype=np.longdouble)
    if t_nodes.ndim != 1 or f_nodes.shape != t_nodes.shape or len(t_nodes) < 2:
        raise ValueError("Lagrange interpolation needs at least two nodes and matching values")
    if not np.all(np.isfinite(t_nodes)) or not np.all(np.isfinite(f_nodes)):
        raise ValueError("Lagrange nodes and values must be finite")
    if len(np.unique(t_nodes)) != len(t_nodes):
        raise ValueError("Lagrange nodes must be distinct")
    a, b = t_nodes.min(), t_nodes.max()
    s_nodes = _to_unit_interval(t_nodes, a, b)
    s_eval = _to_unit_interval(t_eval.reshape(-1), a, b)

    # Evaluate all basis functions L_{n,k}(t), k = 0, ..., n, together.
    # Factoring their shared product gives the first barycentric form:
    # P(t) = product_i(t-t_i) * sum_k(f(t_k) / ((t-t_k)*product_{i!=k}(t_k-t_i))).
    # This is the same degree-n polynomial as the direct basis formula above,
    # with O(n**2 + n*len(t_eval)) operations rather than O(n**2*len(t_eval)).
    n = len(s_nodes) - 1                     # polynomial degree
    differences = s_nodes.reshape(n + 1, 1) - s_nodes.reshape(1, n + 1)
    np.fill_diagonal(differences, 1)
    weights = 1 / np.prod(differences, axis=1)
    offsets = s_eval[:, None] - s_nodes[None, :]
    at_node = offsets == 0
    exact_rows = np.any(at_node, axis=1)
    result = np.empty(len(s_eval), dtype=np.longdouble)
    result[exact_rows] = f_nodes[np.argmax(at_node[exact_rows], axis=1)]
    off_node = offsets[~exact_rows]
    # Use NumPy's widest float (extended precision where the platform supports
    # it). High-degree interpolation can still amplify noise substantially.
    L_nk = np.prod(off_node, axis=1)[:, None] * weights / off_node
    result[~exact_rows] = np.sum(L_nk * f_nodes, axis=1)
    return np.asarray(result.reshape(t_eval.shape), dtype=float)


def reconstruct_lagrange(t_nodes, x_nodes, y_nodes, t_eval):
    """Reconstruct a 2-D stroke by interpolating x(t) and y(t) separately."""
    return (lagrange_interpolate(t_nodes, x_nodes, t_eval),
            lagrange_interpolate(t_nodes, y_nodes, t_eval))

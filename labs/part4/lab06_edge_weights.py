"""Part IV, Lab 6: the edge weights (Chapter 6).

Computes the weight of the 21,014 edges, then searches: the weights by kind of edge, the heaviest and the
lightest edges with the density at their ends, and the edges that carry entropy.
Run with the virtual environment; the mesh is built by the system Python (pydec):

    /opt/venv/bin/python lab06_edge_weights.py
"""
import numpy as np

import rnf  # noqa: F401  (adds the implementation scripts to the path)
from density_gradient import n_at
from edge_weights import edge_weights

V, E, dx, dh, drho, w = edge_weights()
V = V.astype(int)
space = np.rint((dx ** 2).sum(axis=1)).astype(int)        # 1, 2 or 3 cells squared

print(f"{len(w)} edges")
print("  kind of edge      edges   weight in bits: min   mean    max")
for length, kind in [(1, "along an axis"), (2, "square diagonal"), (3, "cube diagonal")]:
    k = space == length
    print(f"  {kind:15s} {k.sum():7d} {w[k].min():21.2f} {w[k].mean():6.2f} {w[k].max():6.2f}")


def show(title, e):
    i, j = E[e]
    a, b = tuple(int(c) for c in V[i]), tuple(int(c) for c in V[j])
    print(f"{title}: {a} -> {b}, {w[e]:.2f} bits")
    print(f"  entropy part {dh[e]:.2f}, density part {drho[e]:.2f}, space part {space[e]}")
    print(f"  neurons per cell: {n_at(3, a):.0f} at one end, {n_at(3, b):.0f} at the other")


show("the heaviest edge", int(np.argmax(w)))
show("the lightest edge", int(np.argmin(w)))

seed = np.flatnonzero(dh != 0)
print(f"edges with an entropy part: {len(seed)}, weights from {w[seed].min():.2f} to {w[seed].max():.2f} bits")

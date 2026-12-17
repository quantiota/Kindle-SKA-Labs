"""Part IV, Lab 7: the shortest path (Chapter 7).

Changes the end node of the path: the density maximum, the density minimum, two corners of the cube and
the node above the seed; `bits` is the length of the path, `cells` the straight line
from the seed to the end node. First run, once: /opt/venv/bin/python edge_weights.py   (in scripts/metric/)
Run with the virtual environment (SciPy):

    /opt/venv/bin/python lab07_shortest_path.py
"""
import itertools

import numpy as np

import rnf  # noqa: F401  (adds the implementation scripts to the path)
from density_gradient import N, n_at
from shortest_path import SEED, coords, node, shortest_path, weighted_mesh

V, E, w, G = weighted_mesh()
seed = node(V, SEED)

nodes = list(itertools.product(range(N), repeat=3))
density = np.array([n_at(3, p) for p in nodes])
ends = [(nodes[int(np.argmax(density))], "density maximum"), (nodes[int(np.argmin(density))], "density minimum"),
        ((0, 0, 0), "corner"), ((14, 14, 14), "corner"), ((7, 7, 8), "above the seed")]

print(f"from the seed {SEED}, {n_at(3, SEED):.0f} neurons per cell")
print("  end node       what             neurons  nodes   bits  cells  bits per cell")
for end, what in ends:
    dist, pred, path = shortest_path(G, seed, node(V, end))
    straight = float(np.linalg.norm(np.array(end) - np.array(SEED)))
    print(f"  {str(end):14s} {what:16s} {n_at(3, end):7.0f} {len(path):6d} {dist[node(V, end)]:6.1f} {straight:6.1f}"
          f" {dist[node(V, end)] / straight:14.1f}")

end = (14, 14, 14)
dist, pred, path = shortest_path(G, seed, node(V, end))
print(f"the path to the corner {end}: {len(path)} nodes, {dist[node(V, end)]:.1f} bits")
steps = [str(coords(V, k)) for k in path]
for k in range(0, len(steps), 5):
    print("  " + " -> ".join(steps[k:k + 5]) + (" ->" if k + 5 < len(steps) else ""))
# the chain with the fewest edges: the 7 cube diagonals from the seed to the corner
chain = [node(V, (c, c, c)) for c in range(7, 15)]
print(f"the 7 cube diagonals from the seed to the corner: {sum(G[a, b] for a, b in zip(chain, chain[1:])):.1f} bits")

"""Part IV, Lab 4: the density gradient (Chapter 4).

Part A changes the octaves of the Simplex noise, from 1 to 4, and compares the gradient taken with a step of
one cell (the neighbouring nodes) with the derivative (a step of 1/64 of a cell), at the 2,197 interior nodes.
Part B gives the range of the density at the nodes in three, four and five dimensions.
Run with the virtual environment (noise):

    /opt/venv/bin/python lab04_density_gradient.py
"""
import itertools

import numpy as np

import rnf  # noqa: F401  (adds the implementation scripts to the path)
from density_gradient import CONTINUOUS, DX, N, n_at


def gradient(node, delta, octaves):
    """The centred difference of the 3D density at `node`, with the step `delta` (in cells)."""
    r = np.array(node, float)
    grad = np.zeros(3)
    for i in range(3):
        e = np.zeros(3); e[i] = delta
        plus = CONTINUOUS[3](*((r + e) * DX), octaves=octaves)
        minus = CONTINUOUS[3](*((r - e) * DX), octaves=octaves)
        grad[i] = (plus - minus) / (2 * delta)
    return grad


print("Part A: the step of one cell against the derivative, 3D, interior nodes")
print("  octaves  angle between the two (degrees): median   90 % below      max")
interior = list(itertools.product(range(1, N - 1), repeat=3))
for octaves in (1, 2, 3, 4):
    angles = []
    for node in interior:
        a, b = gradient(node, 1, octaves), gradient(node, 1 / 64, octaves)
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    print(f"  {octaves:7d} {np.median(angles):41.1f} {np.percentile(angles, 90):12.1f} {np.max(angles):8.1f}")

print("Part B: the density at the nodes, one octave")
print("  D    nodes   neurons per cell: min   mean    max")
for D in (3, 4, 5):
    n = np.array([n_at(D, node) for node in itertools.product(range(N), repeat=D)])
    print(f"  {D} {len(n):8d} {n.min():23.0f} {n.mean():6.0f} {n.max():6.0f}")

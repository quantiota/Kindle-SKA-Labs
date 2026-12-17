"""Part IV, Lab 5: the metric (Chapter 5).

Reads the metric at three nodes: its 3 x 3 matrix, its eigenvalues, and the length in bits of a step of
one cell along x. First run, once: /opt/venv/bin/python density_gradient.py 3   (in scripts/simplex_noise/)
Run with the virtual environment (PyTorch); the entropy gradient is computed by the system Python:

    /opt/venv/bin/python lab05_metric.py
"""
import numpy as np
import torch

import rnf  # noqa: F401  (adds the implementation scripts to the path)
from metric import DENSITY, entropy_gradient, metric

grad_h = entropy_gradient()                      # H = 1 at (7, 7, 7), 0 elsewhere
grad_rho = np.load(DENSITY)["grad"]              # the density gradient of Chapter 4
g = metric(grad_h, grad_rho)                     # alpha = beta = gamma = 1

np.set_printoptions(precision=2, suppress=True)


def r(a):
    return np.round(np.asarray(a), 2) + 0.0      # two decimals, and no "-0."


step = torch.tensor([1.0, 0.0, 0.0], dtype=g.dtype)
for node, where in [((7, 7, 7), "the activated node"), ((6, 7, 7), "its neighbour"), ((3, 5, 5), "far from it")]:
    gn = g[node]
    print(f"node {node}, {where}")
    print(f"  grad h      = {r(grad_h[node])}")
    print(f"  grad rho    = {r(grad_rho[node])}")
    for k, row in enumerate(gn.numpy()):
        print(f"  {'g           =' if k == 0 else '             '} {r(row)}")
    print(f"  eigenvalues = {r(torch.linalg.eigvalsh(gn).numpy())}")
    print(f"  one cell along x: ds = {torch.sqrt(step @ gn @ step).item():.2f} bits")

"""Part IV, Lab 3: the entropy gradient (Chapter 3).

Two activated nodes instead of one: where do the nodal gradients add, and where do they cancel?
Run with the system Python (FEniCS):

    /usr/bin/python3 lab03_entropy_gradient.py
"""
import numpy as np

import rnf  # noqa: F401  (adds the implementation scripts to the path)
from entropy_gradient import element_gradients, nodal_gradients
from scalar_field import field_from_values, make_field

_, mesh, V, S, _ = make_field((7, 7, 7), 1.0)          # the mesh of Chapter 2
cells = mesh.cells().astype(np.int64)


def index(node):
    return int(np.where(np.all(V == np.array(node, float), axis=1))[0][0])


def gradients(nodes):
    """The nodal gradients g_n with H = 1 at each of `nodes` and 0 elsewhere."""
    H = np.zeros(len(V))
    for node in nodes:
        H[index(node)] = 1.0
    grad_K, vol_K = element_gradients(field_from_values(mesh, H), mesh)
    return nodal_gradients(grad_K, vol_K, cells, len(V))


def show(title, nodes, watch):
    g = gradients(nodes)
    nonzero = int(np.sum(np.linalg.norm(g, axis=1) > 1e-12))
    print(f"{title}: H = 1 at {', '.join(map(str, nodes))}")
    print(f"  nodes with a nonzero gradient: {nonzero}")
    for node in watch:
        print(f"  g at {node}: {np.round(g[index(node)], 4) + 0.0}")


show("One node", [(7, 7, 7)], [(7, 7, 7), (6, 7, 7), (8, 7, 7)])
show("Two nodes, two cells apart", [(7, 7, 7), (9, 7, 7)], [(7, 7, 7), (8, 7, 7), (9, 7, 7)])
show("Two nodes, neighbours", [(7, 7, 7), (8, 7, 7)], [(7, 7, 7), (8, 7, 7), (6, 7, 7), (9, 7, 7)])

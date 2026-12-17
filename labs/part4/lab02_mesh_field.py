"""Part IV, Lab 2: the mesh and the scalar field (Chapter 2).

Part A moves the activated node: inside the cube, on a face, on an edge, at a corner.
Part B builds the mesh in three, four and five dimensions, on a small grid.
Run with the system Python (pydec and FEniCS):

    /usr/bin/python3 lab02_mesh_field.py
"""
from math import factorial

import dolfin
import numpy as np

import rnf  # noqa: F401  (adds the implementation scripts to the path)
from build_mesh import build_mesh
from scalar_field import make_field

# ---- Part A: the activated node
print("Part A: one activated node, H = 1, on the 15 x 15 x 15 mesh")
print("  node          where      tetrahedra  edges  integral of h_h")
for node, where in [((7, 7, 7), "inside"), ((7, 7, 0), "face"), ((7, 0, 0), "edge"), ((0, 0, 0), "corner"),
                    ((14, 14, 14), "corner")]:
    h, mesh, V, S, n0 = make_field(node, 1.0)
    tetrahedra = int(np.sum(np.any(S == n0, axis=1)))                 # the tetrahedra that contain the node
    neighbours = len(set(S[np.any(S == n0, axis=1)].ravel()) - {n0})  # its edges: one per neighbour
    integral = dolfin.assemble(h * dolfin.dx)
    print(f"  {str(node):13s} {where:10s} {tetrahedra:10d} {neighbours:6d} {integral:16.4f}")

# ---- Part B: the dimension
print("Part B: the mesh in D dimensions, 5 nodes per side")
print("  D   nodes  simplices  4^D D!  edges of an interior node  2(2^D - 1)")
for D in (3, 4, 5):
    sc, V, S = build_mesh((5,) * D)
    mid = int(np.where(np.all(V == 2.0, axis=1))[0][0])
    edges = np.asarray(sc[1].simplices)
    degree = int(np.sum(np.any(edges == mid, axis=1)))
    print(f"  {D} {len(V):7d} {len(S):10d} {4 ** D * factorial(D):7d} {degree:26d} {2 * (2 ** D - 1):11d}")

"""Part IV, Lab 1: the environment.

Checks that the two Pythons of the AI Agent Lab answer, each with its libraries
(Part IV, Chapter 1). Run with the virtual environment:

    /opt/venv/bin/python lab01_environment.py
"""
import subprocess
import sys

# the virtual environment (/opt/venv): noise, NumPy, SciPy, PyTorch
import noise
import numpy
import scipy
import torch

print("the virtual environment:", sys.executable)
print("  noise  ", noise.__version__, "  snoise5 (5D):", hasattr(noise, "snoise5"))
print("  NumPy  ", numpy.__version__)
print("  SciPy  ", scipy.__version__)
print("  PyTorch", torch.__version__)

# the system Python (/usr/bin/python3): FEniCS (dolfin) and pydec
SYSTEM = "/usr/bin/python3"
code = ("import dolfin, pydec; from importlib.metadata import version; "
        "print('  dolfin ', dolfin.__version__); print('  pydec  ', version('pydec'))")
print("the system Python:", SYSTEM)
out = subprocess.run([SYSTEM, "-c", code], capture_output=True, text=True)
print(out.stdout.rstrip() if out.returncode == 0 else "  FAILED:\n" + out.stderr)

ok = out.returncode == 0 and hasattr(noise, "snoise5")
print("the environment is ready" if ok else "the environment is NOT ready")

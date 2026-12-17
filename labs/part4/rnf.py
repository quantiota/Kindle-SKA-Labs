"""Part IV labs: where the implementation scripts are.

The labs import the functions of the public repository
https://github.com/quantiota/Riemannian-Neural-Fields (folder scripts/) and do not change them.
Clone it next to Kindle-SKA-Labs, or set the environment variable RNF_SCRIPTS to its scripts/ folder.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.environ.get("RNF_SCRIPTS", os.path.join(HERE, "..", "..", "..", "Riemannian-Neural-Fields", "scripts"))
if not os.path.isdir(SCRIPTS):
    sys.exit(f"scripts folder not found: {SCRIPTS}\nclone Riemannian-Neural-Fields next to Kindle-SKA-Labs, or set RNF_SCRIPTS")
for folder in ("mesh", "simplex_noise", "metric", "path"):
    sys.path.insert(0, os.path.join(SCRIPTS, folder))

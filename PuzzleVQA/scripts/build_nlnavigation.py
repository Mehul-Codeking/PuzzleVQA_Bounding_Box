"""Thin wrapper: same flags as scripts/build.py, with --task fixed to nlnavigation."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build import main

if __name__ == "__main__":
    main(task="nlnavigation")

"""Ensure the repository root precedes bin/ on sys.path."""
import os
import sys

_REPO_ROOT = os.path.realpath(os.path.join(__file__, "../../"))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

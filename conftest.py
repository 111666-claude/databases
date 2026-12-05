"""
Pytest bootstrap for the databases checkout.

The evaluation environment may have a shared editable ``databases`` install
pointing at another feedback workspace.  Ensure the package imported by the
test run is always this checkout, regardless of whether pytest is launched as
``python -m pytest`` (cwd on ``sys.path``) or the console script (which is not).

This file intentionally only adjusts import resolution; it does not configure
test options or environment variables.
"""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

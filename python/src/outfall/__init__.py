"""outfall — the owned-model control plane for companies.

A company-owned worker runs on hardware the company controls and answers first.
The worker is the author and handler of everything that leaves: a deterministic
privacy gate and a prepared crossing ledger bound every frontier call, and the
frontier is a borrowed specialist, not the home of the company's intelligence.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

try:
    __version__ = _pkg_version("outfall")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0.3.2"

__all__ = ["__version__"]

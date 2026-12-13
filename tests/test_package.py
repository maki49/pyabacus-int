"""Check the public API of the installed integral wheel."""
from importlib.util import find_spec

import pyabacus


def test_integral_package_exports():
    # Every advertised name must work even in a build without the RI extension.
    for name in pyabacus.__all__:
        assert getattr(pyabacus, name) is not None
    assert callable(pyabacus.Cell.from_file)
    assert callable(pyabacus.io.read_stru)
    for name in ("driver", "esolver", "hsolver"):
        assert find_spec(f"pyabacus.{name}") is None

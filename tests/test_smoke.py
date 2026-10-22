import importlib

import pytest


@pytest.mark.parametrize("module", ["autodrive", "autodrive.frames", "autodrive.sync",
                                    "formats", "bench", "mining"])
def test_packages_import(module):
    importlib.import_module(module)

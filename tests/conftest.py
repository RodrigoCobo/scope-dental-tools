import pytest

from scope.synthetic import make_arches


@pytest.fixture(scope="session")
def arches():
    """Par de arcadas sintéticas em oclusão (superior, inferior)."""
    return make_arches(resolution=0.5)

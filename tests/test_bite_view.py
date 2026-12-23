"""Tela do ajuste oclusal: cada arquivo no lugar certo, encaixe ao abrir e exportação."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from scope.gui.bite_view import JAWS, _assign  # noqa: E402

EMPTY = dict.fromkeys(JAWS, "")


@pytest.mark.parametrize("files, want, guess", [
    (["a_lower.ply", "a_upper.ply"], {"upper": "a_upper.ply", "lower": "a_lower.ply"}, False),
    (["a_upper_scanbody.ply", "a_upper.ply", "a_lower.ply"],
     {"upper": "a_upper.ply", "lower": "a_lower.ply"}, False),
    (["a_upper_scanbody.ply", "a_lower.ply"], {"upper": "a_upper_scanbody.ply", "lower": "a_lower.ply"}, False),
    (["x.stl", "a-maxillary.stl"], {"upper": "a-maxillary.stl", "lower": "x.stl"}, False),
    (["x.stl", "y.stl"], {"upper": "x.stl", "lower": "y.stl"}, True),
])
def test_files_go_to_their_place(files, want, guess):
    paths, guessed, extra = _assign(files, EMPTY)
    assert {k: v for k, v in paths.items() if v} == want and guessed == guess
    assert set(extra) == set(files) - set(want.values())


def test_one_new_file_replaces_its_arch():
    paths, _, extra = _assign(["b_upper.ply"], dict(EMPTY, upper="a_upper.ply", lower="a_lower.ply"))
    assert paths == {"upper": "b_upper.ply", "lower": "a_lower.ply"} and not extra

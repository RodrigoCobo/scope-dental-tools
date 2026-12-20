import numpy as np
import pytest

from scope.analysis import analyze
from scope.occlusion import AlignmentSettings, close_bite, suggest_mode
from scope.synthetic import displaced


def _pose_error(a, b):
    return np.linalg.norm(np.asarray(a.vertices) - np.asarray(b.vertices), axis=1)


@pytest.mark.parametrize("mode, translation, rotvec", [
    ("local", (0.0, 0.0, -0.8), (0.01, 0.0, 0.0)),
    ("global", (3.0, 2.0, -6.0), (0.03, -0.02, 0.05)),
])
def test_close_bite_recovers_pose(arches, mode, translation, rotvec):
    upper, lower = arches
    moved = displaced(lower, translation, rotvec)
    res = close_bite(upper, moved, AlignmentSettings(mode=mode, sample_size=1500))
    fixed = moved.copy()
    fixed.apply_transform(res.matrix)
    err = _pose_error(fixed, lower)
    assert err.mean() < 0.35, err.mean()
    r, _ = analyze(upper, fixed)
    assert r.contact_count >= 2
    assert r.max_penetration < 0.2


def test_local_mode_respects_limit(arches):
    upper, lower = arches
    moved = displaced(lower, (0, 0, -5.0))
    res = close_bite(upper, moved, AlignmentSettings(mode="local", max_move=1.0, sample_size=1000))
    assert res.translation_mm < 1.5


def test_suggest_mode(arches):
    upper, lower = arches
    assert suggest_mode(upper, displaced(lower, (0, 0, -0.5))) == "local"
    assert suggest_mode(upper, displaced(lower, (0, 0, -8.0))) == "global"


def test_invalid_mode(arches):
    with pytest.raises(ValueError):
        close_bite(*arches, AlignmentSettings(mode="magic"))

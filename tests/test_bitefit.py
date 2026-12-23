"""Encaixe automático da mordida: poses ao acaso, hemiarcada e scanbodies."""

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from scope import bitefit
from scope.analysis import analyze, lateral_axis


def _pose(seed):
    rng = np.random.default_rng(seed)
    T = np.eye(4)
    T[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    T[:3, 3] = rng.uniform(-60, 60, 3)
    return T


def _moved(mesh, T):
    m = mesh.copy()
    m.apply_transform(T)
    return m


def _error(lower, M):
    v = np.asarray(lower.vertices)
    return np.linalg.norm(trimesh.transform_points(v, M) - v, axis=1).mean()


def _half(mesh, center, axis):
    v = np.asarray(mesh.vertices)
    keep = (v - center) @ axis > -3.0
    m = trimesh.Trimesh(v, mesh.faces[keep[mesh.faces].all(1)], process=False)
    m.remove_unreferenced_vertices()
    return m


@pytest.mark.parametrize("seed", [1, 2])
def test_whole_arch_from_any_pose(arches, seed):
    upper, lower = arches
    T = _pose(seed)
    fit = bitefit.fit_bite(upper, _moved(lower, T))
    M = fit.matrix @ T
    assert np.allclose(M[:3, :3] @ M[:3, :3].T, np.eye(3), atol=1e-6) and np.linalg.det(M[:3, :3]) > 0
    assert _error(lower, M) < 0.35 and fit.sure == "yes"


def test_same_answer_whatever_the_start(arches):
    upper, lower = arches
    A, B = _pose(3), _pose(4)
    a = bitefit.fit_bite(upper, _moved(lower, A)).matrix @ A
    b = bitefit.fit_bite(upper, _moved(lower, B)).matrix @ B
    v = np.asarray(lower.vertices)
    d = np.linalg.norm(trimesh.transform_points(v, a) - trimesh.transform_points(v, b), axis=1)
    assert d.mean() < 0.3


def test_hemi_arch(arches):
    upper, lower = arches
    c, axis = lateral_axis(upper, lower)
    up, lo = _half(upper, c, axis), _half(lower, c, axis)
    T = _pose(5)
    fit = bitefit.fit_bite(up, _moved(lo, T))
    assert _error(lo, fit.matrix @ T) < 0.5 and fit.sure == "yes"


def test_contacts_after_fit(arches):
    upper, lower = arches
    T = _pose(6)
    low = _moved(lower, T)
    fit = bitefit.fit_bite(upper, low)
    contacts = bitefit.Contacts(upper, low, fit)
    rep, _ = analyze(upper, _moved(low, fit.matrix), fields=contacts.fields(fit.matrix), frame=contacts.frame(fit.matrix))
    assert rep.contact_count >= 2 and rep.max_penetration < 0.25


def _posts(mesh, up, length):
    """Três cilindros em pé na arcada, com a ponta `length` mm acima dela."""
    v = np.asarray(mesh.vertices)
    order = np.argsort(v[:, 0])
    parts = [mesh]
    for q in (0.1, 0.5, 0.9):
        p = v[order[int(q * len(v))]]
        post = trimesh.creation.cylinder(2.2, length + 2, sections=48).subdivide_to_size(0.5)
        post.apply_translation(p + np.array([0, 0, up * (length / 2 - 1)]))
        parts.append(post)
    return trimesh.util.concatenate(parts)


def test_arch_without_teeth_is_never_sure(arches):
    upper, lower = arches
    flat = lower.copy()
    v = np.asarray(flat.vertices).copy()
    v[:, 2] = v[:, 2].mean() + 0.1 * (v[:, 2] - v[:, 2].mean())  # rebordo liso
    flat.vertices = v
    arch = bitefit.Arch(_posts(flat, 1, 11.0))
    assert arch.scanbodies and arch.toothless
    assert not bitefit.Arch(lower).toothless
    fit = bitefit.fit_bite(upper, _moved(_posts(flat, 1, 11.0), _pose(9)))
    assert fit.sure == "check"

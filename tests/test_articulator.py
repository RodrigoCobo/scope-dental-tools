import numpy as np
import pytest

from scope.articulator import RETRUSION
from scope.articulator import (
    LATERAL_NEG, LATERAL_POS, OPENING, PROTRUSION, Articulator, ArticulatorSettings, compute_all,
)
from scope.meshes import apply_transform
from scope.synthetic import displaced


@pytest.fixture(scope="module")
def art(arches):
    upper, lower = arches
    # leve penetração inicial: as arcadas sintéticas saem exatamente encostadas
    return Articulator(upper, displaced(lower, (0, 0, 0.02)), ArticulatorSettings(steps=8, samples=3000))


def test_condyles_behind_and_above_incisors(art):
    for c in art.condyles.values():
        rel = c - art.incisal
        assert rel @ art.front < -60  # bem atrás dos incisivos
        assert rel @ art.up > 10  # acima do plano oclusal (Balkwill)
    assert np.linalg.norm(art.condyles[1] - art.condyles[-1]) == pytest.approx(100.0, abs=1e-6)


def test_protrusion_is_guided_without_penetration(art):
    m = art.compute(PROTRUSION)
    tol = art.s.tolerance
    assert all(art.tightness(f.matrix) <= tol + 0.02 for f in m.frames)
    go = apply_transform(art.condyle_mid[None], m.frames[-1].matrix)[0] - art.condyle_mid
    assert go @ art.front == pytest.approx(art.s.protrusion * np.cos(np.radians(art.s.condylar_inclination)), abs=1e-6)
    assert (m.incisal_path[-1] - m.incisal_path[0]) @ art.front > 3
    assert m.frames[-1].incisal_drop > 0  # a guia faz a mandíbula descer ao avançar
    assert "guia" in m.summary


def test_lateral_movements_go_to_opposite_sides(art):
    pos, neg = art.compute(LATERAL_POS), art.compute(LATERAL_NEG)
    shift_pos = (pos.incisal_path[-1] - pos.incisal_path[0]) @ art.lat
    shift_neg = (neg.incisal_path[-1] - neg.incisal_path[0]) @ art.lat
    assert shift_pos > 3 and shift_neg < -3
    for m in (pos, neg):
        assert all(art.tightness(f.matrix) <= art.s.tolerance + 0.02 for f in m.frames)


def test_opening_matches_requested_incisal_drop(art):
    m = art.compute(OPENING)
    drops = [f.incisal_drop for f in m.frames]
    np.testing.assert_allclose(drops, np.linspace(0, art.s.max_opening, len(drops)), atol=0.05)
    gaps = [f.min_gap_posterior for f in m.frames[1:]]
    assert all(b >= a - 1e-6 for a, b in zip(gaps, gaps[1:]))  # o espaço posterior só aumenta
    # rotação pura: os côndilos (eixo de dobradiça) ficam parados
    mid = apply_transform(art.condyle_mid[None], m.frames[-1].matrix)[0]
    assert np.linalg.norm(mid - art.condyle_mid) < 1e-6


def test_compute_all_with_dynamic_map(arches):
    upper, lower = arches
    out = compute_all(upper, displaced(lower, (0, 0, 0.02)), ArticulatorSettings(steps=4, samples=2000))
    assert set(out["motions"]) == {PROTRUSION, LATERAL_POS, LATERAL_NEG, OPENING}
    du, dl = out["dynamic"]
    assert du.shape == (len(upper.vertices),) and dl.shape == (len(lower.vertices),)
    assert np.isfinite(dl).sum() > 0


def test_retrusion_moves_back_without_penetration(art):
    m = art.compute(RETRUSION)
    assert all(art.tightness(f.matrix) <= art.s.tolerance + 0.02 for f in m.frames)
    back = (m.incisal_path[-1] - m.incisal_path[0]) @ art.front
    assert back < -0.5 * art.s.retrusion
    assert "guia" in m.summary


def test_jaw_is_rigid_and_condyles_follow_each_side(arches):
    """A distância entre os côndilos não muda; o de balanceio desce pela inclinação do lado dele e vai para dentro pelo Bennett;
    o de trabalho só é empurrado para fora."""
    upper, lower = arches
    a = Articulator(upper, lower, ArticulatorSettings(condylar_inclination=45, condylar_right=25, bennett=20, bennett_right=10, samples=2000))
    for side, inc, ben in ((1, 25, 10), (-1, 45, 20)):
        m, _ = a.lateral_pose(side, 5.0)
        go = {sd: m[:3, :3] @ a.condyles[sd] + m[:3, 3] - a.condyles[sd] for sd in (1, -1)}
        bal, work = go[-side], go[side]
        assert np.degrees(np.arctan2(-bal @ a.up, bal @ a.front)) == pytest.approx(inc, abs=0.1)
        assert np.degrees(np.arctan2(bal @ a.lat * side, bal @ a.front)) == pytest.approx(ben, abs=0.1)
        assert work @ a.lat * side > 0.3 and abs(work @ a.front) < 1e-6 and abs(work @ a.up) < 1e-6
        assert np.allclose(m[:3, :3] @ m[:3, :3].T, np.eye(3), atol=1e-9)


def test_natural_opening_slides_the_condyles(arches):
    from scope.articulator import NATURAL
    upper, lower = arches
    a = Articulator(upper, lower, ArticulatorSettings(opening_slide=NATURAL, samples=1500))
    m = a.opening_pose(20.0); p = apply_transform(a.incisal[None], m)[0]; c = apply_transform(a.condyle_mid[None], m)[0]
    assert (a.incisal - p) @ a.up == pytest.approx(20.0, abs=1e-3) and np.linalg.norm(c - a.condyle_mid) == pytest.approx(5.0, abs=1e-6)


def _toothed(widths, z, seed):
    """Arcada com dentes de larguras e relevos próprios: superior e inferior não se confundem, como na boca."""
    import trimesh
    x = np.linspace(-32, 32, 4000); y = 45 - x ** 2 / 19
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]; s -= s[-1] / 2; rng = np.random.default_rng(seed); at, out = 0.0, []
    for w in widths:
        for sg in (1, -1):
            c = np.array([np.interp(sg * (at + w / 2), s, q) for q in (x, y)])
            b = trimesh.creation.icosphere(subdivisions=4, radius=1.0); v = b.vertices
            for _ in range(5):
                k = rng.normal(size=3); v = v * (1 + 0.05 * np.sin(4 * v @ k + rng.uniform(0, 6)))[:, None]
            b.vertices = v; b.apply_scale((w / 2, 3.5 + 0.12 * w, 4.0))
            b.apply_transform(trimesh.transformations.rotation_matrix(np.arctan2(-2 * c[0] / 19, 1.0), [0, 0, 1])); b.apply_translation((*c, z)); out.append(b)
        at += w
    return trimesh.util.concatenate(out)


def test_curved_path_and_light_teeth_open_the_back():
    """Com a trajetória medida em adultos, os de trás se separam na protrusão; os da frente deslizam sem afundar."""
    from types import SimpleNamespace
    from scope.articulator import CURVE, LIGHT, PATH, PLANE
    upper, lower = _toothed((8.5, 6.5, 7.5, 7, 7, 10, 10), 3.9, 1), _toothed((5.5, 6, 7, 7, 7, 11, 10.5), -3.9, 2)
    f = SimpleNamespace(center=np.zeros(3), up=np.array([0, 0, 1.0]), front=np.array([0, 1.0, 0]), lateral=np.array([-1.0, 0, 0]))
    make = lambda **k: Articulator(upper, lower, ArticulatorSettings(samples=2000, tolerance=0.12, plane=PLANE, **k), frame=f)  # noqa: E731
    old, new = make(condylar_inclination=40), make(condylar_inclination=PATH, curve=CURVE, light=LIGHT)
    for t in (1.0, 3.0):
        a, b = old.protrusion_pose(t)[0], new.protrusion_pose(t)[0]
        assert old.tightness(a) == pytest.approx(0.12, abs=0.02) and new.tightness(b) == pytest.approx(LIGHT, abs=0.02)
        back = new.incisal - 38.0 * new.front; drop = lambda m: (back - m[:3, :3] @ back - m[:3, 3])[2]  # noqa: E731
        assert drop(b) > drop(a) + 0.05
    assert new.path(1, 1.0) > new.path(1, 5.0) == pytest.approx(np.radians(PATH))


def test_patient_record_gives_the_condyle_angles():
    """Mandíbula com ângulos conhecidos, escaneada só por vestibular, noutro lugar do espaço e com ruído: os ângulos voltam."""
    from types import SimpleNamespace

    import trimesh
    from scope.jaw_record import RecordError, apply_values, compare, jaw_record, measure
    upper, lower = _toothed((8.5, 6.5, 7.5, 7, 7, 10, 10), 3.9, 1), _toothed((5.5, 6, 7, 7, 7, 11, 10.5), -3.9, 2)
    f = SimpleNamespace(center=np.zeros(3), up=np.array([0, 0, 1.0]), front=np.array([0, 1.0, 0]), lateral=np.array([-1.0, 0, 0]))
    make = lambda **k: Articulator(upper, lower, ArticulatorSettings(samples=2000, **k), frame=f)  # noqa: E731
    true, mean = make(condylar_inclination=42, condylar_right=30, bennett=8, bennett_right=16), make(); rng = np.random.default_rng(0)
    X = trimesh.transformations.rotation_matrix(2.2, [0.3, 0.5, 0.8]); X[:3, 3] = (20, -12, 35)

    def scan(m):
        out = []
        for q, M in ((upper, np.eye(4)), (lower, m)):
            q = q.copy(); c = q.triangles_center; q.update_faces((q.face_normals @ [0, 1, 0] > 0.1) & (c[:, 1] > 15) & (c[:, 0] > -18))
            q.remove_unreferenced_vertices(); q.apply_transform(M)
            q.vertices = q.vertices + rng.normal(0, 0.02, q.vertices.shape); q.apply_transform(X); out.append(q)
        return [trimesh.util.concatenate(out)]
    rec = jaw_record(upper, lower, scan(true.protrusion_pose(4.0)[0])); got = measure(mean, rec)
    assert got["kind"] == PROTRUSION and rec.error < 0.05
    assert got["values"]["condylar_inclination"][0] == pytest.approx(42, abs=2) and got["values"]["condylar_right"][0] == pytest.approx(30, abs=2)
    apply_values(mean.s, got); assert compare(mean, rec) < 0.2
    got = measure(mean, jaw_record(upper, lower, scan(true.lateral_pose(1, 4.0)[0])))
    assert got["kind"] == LATERAL_POS and set(got["values"]) == {"condylar_right", "bennett_right"}
    assert got["values"]["bennett_right"][0] == pytest.approx(16, abs=3)
    bent = dict(plane=10, curve=19.0, light=0.02); true, mean = make(condylar_inclination=50, condylar_right=38, **bent), make(**bent)      # no aparelho novo também
    rec = jaw_record(upper, lower, scan(true.protrusion_pose(3.0)[0])); got = measure(mean, rec)
    assert got["values"]["condylar_inclination"][0] == pytest.approx(50, abs=3) and got["values"]["condylar_right"][0] == pytest.approx(38, abs=3)
    apply_values(mean.s, got); assert compare(mean, rec) < 0.2
    with pytest.raises(RecordError) as e:
        measure(mean, jaw_record(upper, lower, scan(np.eye(4))))                    # em oclusão não há o que medir
    assert e.value.code == "short"
    with pytest.raises(RecordError) as e:                                           # o registro de outra pessoa não passa
        jaw_record(upper, lower, [trimesh.util.concatenate([_toothed((7, 7, 9, 6, 8, 9, 12), 3.9, 8), _toothed((6, 5, 8, 8, 6, 10, 12), -3.9, 9)])])
    assert e.value.code == "fit"

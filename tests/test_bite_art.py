"""Articulador do ajuste oclusal: abre na medida pedida, desliza e exporta a posição que está na tela."""
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
import trimesh  # noqa: E402


def _arches(half=False):
    """Duas ferraduras lisas de "dentes", topo contra topo."""
    out = {}
    for jaw, z in (("upper", 3.0), ("lower", -3.0)):
        parts = []
        for a in np.linspace(-80, 0 if half else 80, 7 if half else 13):
            r = np.radians(a); b = trimesh.creation.icosphere(subdivisions=3, radius=1.0); b.apply_scale((4.2, 4.2, 3.0))
            b.apply_translation((26 * np.sin(r), 32 * np.cos(r), z)); parts.append(b)
        out[jaw] = trimesh.util.concatenate(parts)
    return out


@pytest.fixture()
def view(monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication
    from scope.gui import bite_view as bv
    from scope.gui.widgets import finish_tasks
    app = QApplication.instance() or QApplication([])
    made = []

    def make(half=False):
        m = _arches(half); up, lo = m["upper"], m["lower"]
        out = lambda x: (x.vertices - [0, 0, 0]) * [1, 1, 0] / np.linalg.norm(x.vertices[:, :2], axis=1)[:, None]  # noqa: E731
        arch = lambda x, s: SimpleNamespace(mesh=x, up=np.array([0, 0, s]), out=out(x), mid=x.vertices.mean(0), points=x.vertices[::9], keep=np.arange(len(x.vertices)),  # noqa: E731
                                            mask=np.ones(len(x.vertices), bool))
        field = lambda d: SimpleNamespace(signed=d)  # noqa: E731

        def fields(M, reach=2.0):
            from scipy.spatial import cKDTree
            L = lo.vertices @ M[:3, :3].T + M[:3, 3]
            return {"lower": field(cKDTree(up.vertices).query(L)[0]), "upper": field(cKDTree(L).query(up.vertices)[0])}
        v = bv.BiteView(); made.append(v)
        v.paths = {"upper": "x upper.stl", "lower": "x lower.stl"}; v._loaded = {j: (v.paths[j], m[j]) for j in m}
        fit = SimpleNamespace(arches={"upper": arch(up, -1.0), "lower": arch(lo, 1.0)}, options=[np.eye(4)], axis=np.array([0, 0, 1.0]), sure="yes")
        f0 = fields(np.eye(4))
        v.data = dict(upper=up, lower0=lo, lower=lo.copy(), fit=fit, contacts=SimpleNamespace(fields=fields), before=(None, f0), after=(None, f0),
                      result=SimpleNamespace(matrix=np.eye(4)), option=0, height=0.0, hemi=half, mode="auto")
        v._scene(); v._update(); v.btn_art.setChecked(v.btn_art.isEnabled())
        return v

    def wait(ok, T=60):
        t0 = time.time()
        while not ok() and time.time() - t0 < T:
            app.processEvents(); time.sleep(0.01)
        assert ok()
    yield make, wait
    finish_tasks()


def test_opening_slide_and_export(view, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from scope.articulator import PROTRUSION
    make, wait = view; v = make(); a = v.art
    normal = v.btn_save.text()
    wait(lambda: a.art is not None)
    a.mm.setValue(5.0)
    p = a.art.incisal; M = a.matrix(); q = M[:3, :3] @ p + M[:3, 3]
    assert p[2] - q[2] == pytest.approx(5.0, abs=0.05) and a.open.value() == 500                # 5 mm nos incisivos
    back = np.array([0, -5.0, 0]); assert 0.5 < back[2] - (M[:3, :3] @ back + M[:3, 3])[2] < 5.0  # atrás abre menos: é dobradiça
    assert np.allclose(v._pose, M) and v.btn_save.text() != normal
    wait(lambda: a.space is not None); assert a.space[1] < a.space[0]
    assert not a.mov and a._running is None and not a.slide.isEnabled()                         # nada é calculado antes do clique
    a.kinds[PROTRUSION].click(); wait(lambda: PROTRUSION in a.mov)
    a.slide.setValue(100); S = a.matrix()
    assert a.slid() > 1.0 and (S[:3, 3] - M[:3, 3])[1] > 0.5                                    # aberta e para a frente ao mesmo tempo
    a.slide.setValue(0)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *x, **k: str(tmp_path)))
    v.save(); wait(lambda: not v._busy)
    files = sorted(f.name for f in tmp_path.iterdir()); assert len(files) == 2 and all("bite.art.suffix" in f or "5" in f for f in files)
    got = trimesh.load(tmp_path / next(f for f in files if "lower" in f), process=False)
    want = v.data["lower"].copy(); want.apply_transform(M); assert np.allclose(got.bounds, want.bounds, atol=1e-3)
    a.zero(); assert np.allclose(v._pose, np.eye(4)) and v.btn_save.text() == normal
    v.btn_art.setChecked(False); assert not a.on and a.isHidden()


def test_midline_ignores_the_side_with_more_scan():
    """A linha média vem do espelhamento: um lado com mais dentes e um começo torto não giram o eixo dos côndilos."""
    from scope.articulator import midline
    # arcada em parábola, com a largura de cada dente (bolinhas iguais num arco redondo não têm linha média)
    x = np.linspace(-28, 28, 4000); y = 45 - x ** 2 / 17
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]; s -= s[-1] / 2; at, P = 0.0, []
    for w, d in zip((5.5, 6.0, 7.0, 7.0, 7.0, 11.0, 10.5), (3.0, 3.2, 3.8, 4.0, 4.3, 5.2, 5.2)):
        for sg in (1, -1):
            k = np.interp(sg * (at + w / 2), s, np.arange(len(s))); c = np.array([np.interp(k, np.arange(len(s)), q) for q in (x, y)])
            b = trimesh.creation.icosphere(subdivisions=2, radius=1.0); b.apply_scale((w / 2, d, 3.0))
            b.apply_transform(trimesh.transformations.rotation_matrix(np.arctan2(-2 * c[0] / 17, 1.0), [0, 0, 1])); b.apply_translation((*c, 0)); P.append(b.vertices)
        at += w
    P = np.concatenate(P); P = P[~((P[:, 0] < -15) & (P[:, 1] < 16))]                       # faltam os molares de um lado
    r = np.radians(20); _c, f = midline(P, np.array([0, 0, 1.0]), np.array([np.sin(r), np.cos(r), 0]))
    assert abs(np.degrees(np.arctan2(f[0], f[1]))) < 2.5


def test_half_arch_does_not_go_on_the_articulator(view):
    """Sem os dois lados não há como montar: o botão fica apagado, diz por quê, e nada abre nem desliza."""
    make, _wait = view; v = make(half=True); a = v.art
    assert not v.btn_art.isEnabled() and not v.btn_art.isChecked() and v.btn_art.toolTip()
    whole = make(); assert whole.btn_art.isEnabled() and whole.btn_art.toolTip() != v.btn_art.toolTip()
    a.set_on(True); a.mm.setValue(3.0); a.warm(); assert not a.moved() and np.allclose(a.matrix(), np.eye(4)) and a.art is None and a._making is None and not a._glass


def test_ghost_is_built_on_the_real_condyles(view):
    """O articulador transparente tem os côndilos no lugar, as arcadas no meio da altura, e a base anda com a mandíbula."""
    make, wait = view; v = make(); a = v.art
    wait(lambda: len(a._glass) == 9)
    art = a.art; up, lo, balls = (a._glass[k].mapper.dataset for k in ("up_body", "lo_body", "lo_mark"))
    mid = (np.median(art.upper.vertices, 0) + np.median(art.lower.vertices, 0)) / 2; z = lambda m: (np.asarray(m.points) - mid) @ art.h_up  # noqa: E731
    assert z(up).max() > 20 and z(lo).min() < -20 and abs(z(up).max() + z(lo).min()) < 22          # as arcadas no meio da altura
    for c in art.condyles.values():
        assert np.linalg.norm(np.asarray(balls.points) - c, axis=1).min() == pytest.approx(5.6, abs=0.1)
    a.mm.setValue(6.0)
    assert np.allclose(a._glass["lo_body"].user_matrix, a.matrix()) and np.allclose(a._glass["up_body"].user_matrix, np.eye(4))
    assert not a._glass["up_body"].GetUseBounds() and not a._glass["up_body"].GetPickable()                # não muda o enquadramento nem o clique
    a.btn_ghost.setChecked(False); assert not a._glass and "ax_ghost_up_body" not in v.plotter.renderer.actors


def test_articulator_is_ready_and_only_the_chosen_movement_is_computed(view):
    """Montado antes do clique, o aparelho aparece na hora; cada movimento só é calculado quando escolhido, com a barra à vista."""
    from scope.articulator import LATERAL_LEFT, PROTRUSION
    make, wait = view; v = make(); a = v.art
    v.btn_art.setChecked(False); a._made = None; a.warm()
    wait(lambda: a._made is not None and hasattr(a._made[1], "ghost"))
    v.btn_art.setChecked(True)
    assert a.art is a._made[1] and len(a._glass) == 9 and a.bar.isHidden() and a.kind() is None  # sem esperar nada, e sem conta nenhuma
    a.kinds[LATERAL_LEFT].click(); assert not a.bar.isHidden()
    a.kinds[PROTRUSION].click()                                                                 # mudou de ideia: a primeira para
    seen = set(); wait(lambda: seen.add(a.bar.value()) or PROTRUSION in a.mov)
    assert len(seen) > 5 and a.bar.isHidden() and a.slide.isEnabled() and set(a.mov) == {PROTRUSION}
    v.btn_art.setChecked(False); v.btn_art.setChecked(True)
    assert a.kind() is None and set(a.mov) == {PROTRUSION} and not a.moved()                    # ligar de novo não recalcula


def test_occlusal_plane_rises_backwards_in_the_device(view):
    """Os molares ficam mais altos que os incisivos, no ângulo pedido; a boca e o movimento continuam medidos nos dentes."""
    make, wait = view; v = make(); a = v.art; wait(lambda: a.art is not None); art = a.art
    assert a.val["plane"].value() == 10 and art.s.plane == 10
    ang = np.degrees(np.arcsin(np.clip(-art.front @ art.h_up, -1, 1))); assert ang == pytest.approx(10 - art.spee, abs=1e-6)       # para trás, sobe
    assert abs(art.h_up @ art.h_front) < 1e-9 and abs(np.linalg.norm(art.h_up) - 1) < 1e-9 and np.allclose(art.up, [0, 0, 1])
    for go, deg in ((5.0, 47.0), (3.0, 50.0), (1.0, 53.0)):                                       # o caminho é curvo: mais íngreme no começo
        d = art.condyles_at(go, go)[1] - art.condyles[1]
        assert np.linalg.norm(d) == pytest.approx(go) and np.degrees(np.arctan2(-d @ art.h_up, d @ art.h_front)) == pytest.approx(deg, abs=0.05)
    c = art.condyle_mid - art.incisal                                                             # o aparelho é fixo: o eixo fica sempre no mesmo lugar dele
    assert np.degrees(np.arctan2(c @ art.h_up, -c @ art.h_front)) == pytest.approx(35, abs=1e-6)


def test_measured_line_corrects_the_curve_of_spee():
    """Quem manda é a reta do incisivo ao primeiro molar: com os molares descidos, o aparelho inclina mais."""
    from types import SimpleNamespace
    from scope.articulator import Articulator
    m = _arches()["upper"]; V = m.vertices.copy(); flat = V.copy(); V[:, 2] -= np.maximum(32 - V[:, 1], 0) * np.tan(np.radians(3)); m.vertices = V
    f = SimpleNamespace(upper=m, incisal=np.array([0, 34.0, 0]), front=np.array([0, 1.0, 0]), up=np.array([0, 0, 1.0]), lat=np.array([-1.0, 0, 0])); got = Articulator.molar_line(f); f.upper = SimpleNamespace(vertices=flat); assert got - Articulator.molar_line(f) == pytest.approx(-3, abs=0.5)
    f.upper = SimpleNamespace(vertices=V[V[:, 0] > -5]); assert Articulator.molar_line(f) == 0.0      # falta um lado: não inventa


def test_pin_touches_the_table_and_can_be_hidden(view):
    from scope.gui import art_ghost
    make, wait = view; v = make(); a = v.art; wait(lambda: len(a._glass) == 9); art = a.art
    loc = lambda P: (np.asarray(P) - art.condyle_mid) @ np.array([art.lat, art.h_front, art.h_up]).T  # noqa: E731

    def gap():                                             # da ponta do pino ao alto da mesa, embaixo dela
        M = a.matrix(); tip = loc(a._glass["up_pin"].mapper.dataset.points); tip = tip[tip[:, 2].argmin()]
        T = loc(np.asarray(a._glass["lo_table"].mapper.dataset.points) @ M[:3, :3].T + M[:3, 3]); near = np.linalg.norm(T[:, :2] - tip[:2], axis=1) < 1.6; return tip[2] - T[near, 2].max()
    assert abs(gap()) < 0.15 and a._glass["up_spot"].GetVisibility()
    top = loc(a._glass["up_pin"].mapper.dataset.points)[:, 2].max()
    a.mm.setValue(4.0); assert abs(gap()) < 0.4 and a._glass["up_spot"].GetVisibility()             # aberta para placa: o pino alonga e continua encostado
    assert loc(a._glass["up_pin"].mapper.dataset.points)[:, 2].max() == pytest.approx(top, abs=1e-3)
    a.mm.setValue(25.0); assert not a._glass["up_spot"].GetVisibility()                             # boca bem aberta: solta da mesa, sem fingir contato
    a.zero(); assert abs(gap()) < 0.15
    a.btn_pin.setChecked(False); assert not any(a._glass[k].GetVisibility() for k in art_ghost.PIN) and a._glass["up_body"].GetVisibility()
    a.mm.setValue(2.0); assert not a._glass["up_pin"].GetVisibility()
    a.btn_pin.setChecked(True); assert a._glass["up_pin"].GetVisibility() and a._glass["lo_table"].GetVisibility()


def test_patient_name_comes_from_the_files_and_a_correction_stays(view):
    make, _wait = view; v = make()
    v.new(); assert v.patient.text() == ""
    v.paths = {"upper": "c/Joana Prado UpperJawScan.stl", "lower": ""}; v._update(); assert v.patient.text() == "Joana Prado"
    v.patient.setText("Joana Prado Lima"); v.paths["lower"] = "c/Joana Prado LowerJawScan.stl"; v._update(); assert v.patient.text() == "Joana Prado Lima"
    v.paths = {"upper": v.paths["lower"], "lower": v.paths["upper"]}; v._update(); assert v.patient.text() == "Joana Prado Lima"           # trocar as arcadas não desfaz
    v.paths = {"upper": "d/Rui Costa upper.stl", "lower": "d/Rui Costa lower.stl"}; v._update(); assert v.patient.text() == "Rui Costa"      # outro paciente
    v.patient.setText("Outro Nome"); v.paths = {"upper": "e/scan1.stl", "lower": "e/scan2.stl"}; v._update(); assert v.patient.text() == ""      # não sobra o nome do anterior


def test_only_what_touches_is_marked_while_sliding():
    from scope.gui.art_dock import MARK, TOUCH, touch_marks
    x, y = np.meshgrid(np.arange(0, 10, 0.1), np.arange(0, 10, 0.1)); P = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]; base = (200, 190, 170)
    near = np.full(len(P), 0.2); assert (touch_marks(P, near, base) == base).all() and (touch_marks(P, np.full(len(P), np.inf), base) == base).all()     # perto não é contato
    k = np.linalg.norm(P - [5, 5, 0], axis=1).argmin(); near[k] = TOUCH / 2; got = (touch_marks(P, near, base) != base).any(1)
    assert 40 < got.sum() < 80 and np.linalg.norm(P[got] - P[k], axis=1).max() <= MARK + 1e-9


def test_midline_turns_the_scan_in_the_articulator(view):
    """O controle gira o scan dentro do aparelho; o que se vê ao arrastar é onde o aparelho novo fica."""
    from scope.articulator import PROTRUSION
    make, wait = view; v = make(); a = v.art; wait(lambda: len(a._glass) == 9); old = a.art
    a.mm.setValue(3.0); a.btn_mid.setChecked(True)
    assert not a.moved() and v._only == "upper" and a.mid.isVisibleTo(a) and not a.open.isVisibleTo(a) and "ax_turn" in v.plotter.renderer.actors
    assert not a._glass["lo_body"].GetVisibility() and a._glass["up_body"].GetVisibility()
    cam = v.plotter.camera; assert np.allclose(np.asarray(cam.up) / np.linalg.norm(cam.up), old.front, atol=1e-6)
    a.turn.setValue(60); assert a.val["turn"].value() == 6.0 and "6" in a.btn_mid.text()
    T = np.array(a._glass["up_body"].user_matrix); want = {s: T[:3, :3] @ c + T[:3, 3] for s, c in old.condyles.items()}; up = np.array(cam.up)
    wait(lambda: a.art is not None and a.art is not old and a._glass_of is a.art); new = a.art
    turned = np.degrees(np.arccos(np.clip(new.front @ old.front, -1, 1))); assert turned == pytest.approx(6.0, abs=1e-6)
    assert np.cross(old.front, new.front) @ old.up < 0                                             # o aparelho vai para um lado, o scan para o outro
    assert all(abs((new.condyles[s] - want[s]) @ new.lat) < 0.01 and np.linalg.norm(new.condyles[s] - want[s]) < 3.0 for s in want)     # a prévia era o resultado; só a altura é medida de novo
    assert np.allclose(np.array(cam.up), up, atol=1e-6) and np.allclose(a._glass["up_body"].user_matrix, np.eye(4), atol=1e-6)
    a.btn_auto.click(); assert a.val["turn"].value() == 0.0 and a.turn.value() == 0
    a.val["turn"].setValue(2.0); a.btn_mid.setChecked(False)                                        # sai sem esperar: vale o último ângulo
    wait(lambda: a.art is not None and a.art.turned == -2.0); assert v._only == "bite" and a.open.isVisibleTo(a) and "ax_turn" not in v.plotter.renderer.actors
    wait(lambda: a._glass_of is a.art); assert a._glass["lo_body"].GetVisibility()
    a.kinds[PROTRUSION].click(); wait(lambda: PROTRUSION in a.mov)


def test_midline_is_of_each_patient(view):
    make, wait = view; v = make(); a = v.art; wait(lambda: a.art is not None)
    a.val["turn"].setValue(4.0); a.val["condylar_inclination"].setValue(35.0); a.sync(); assert a.val["turn"].value() == 4.0
    v.paths = {"upper": "outro upper.stl", "lower": "outro lower.stl"}; a.sync()
    assert a.val["turn"].value() == 0.0 and a.val["condylar_inclination"].value() == 35.0                # o ângulo escolhido por quem usa fica
    a.val["turn"].setValue(3.0); a.found = "do registro"; v.paths = {"upper": "mais um.stl", "lower": "b.stl"}; a.sync()
    assert a.found is None and a.val["condylar_inclination"].value() == 47.0 and a.val["turn"].value() == 0.0      # o que veio do registro do outro, não

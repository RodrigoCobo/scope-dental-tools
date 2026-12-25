"""Painel do articulador, o mesmo em todos os módulos: abrir a mordida em milímetros, deslizar a mandíbula com os dentes
encostados, ver o eixo e ler do registro do paciente os ângulos de cada côndilo.

Cada módulo faz uma classe em cima de `ArtDock` e diz de onde vêm as arcadas, os textos e o que se move na tela."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QLocale, Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMenu, QProgressBar, QPushButton, QSlider,
    QVBoxLayout, QWidget, QWidgetAction,
)

from ..articulator import CURVE, LATERAL_LEFT, LIGHT, LATERAL_RIGHT, PATH, PLANE, PROTRUSION, RETRUSION, ArticulatorSettings, motions, pose_at
from ..i18n import num
from ..meshes import SUPPORTED_MESH_EXTENSIONS, load_mesh
from . import art_ghost, theme, widgets
from .icons import icon
from .widgets import start_task

TOUCH = 0.05                # mm: com a mandíbula andando, só o que encosta conta e ganha cor (a espessura de um papel articular fino)
MARK = 0.45                 # mm: raio da marca de cada ponto que encosta
SLIDES = {PROTRUSION: "pro", LATERAL_RIGHT: "right", LATERAL_LEFT: "left", RETRUSION: "back"}
TURN = 20.0                 # graus que a linha média pode girar para cada lado
VALUES = (("condylar_right", 0, 75, PATH, "°"), ("condylar_inclination", 0, 75, PATH, "°"), ("bennett_right", 0, 45, 15.0, "°"),
          ("bennett", 0, 45, 15.0, "°"), ("side_shift", 0, 3, 0.0, " mm"),
          ("intercondylar", 80, 130, 100.0, " mm"), ("bonwill", 85, 125, 100.0, " mm"), ("balkwill", 5, 40, 25.0, "°"), ("plane", 0, 25, PLANE, "°"),
          ("turn", -TURN, TURN, 0.0, "°"), ("opening_slide", 0, 0.5, 0.0, " mm/mm"), ("protrusion", 1, 12, 6.0, " mm"),
          ("laterotrusion", 1, 12, 6.0, " mm"))
FINE = 100             # passos do controle por milímetro, na abertura


def _calm(widgets) -> None:
    """Num Scope que ainda não tem `_defer_vtk`, põe a mesma proteção: com cálculo em segundo plano o VTK só anota os objetos
    soltos, senão a tela e a tarefa que monta o aparelho podem esperar uma pela outra para sempre."""
    if hasattr(widgets, "_defer_vtk") or not isinstance(getattr(widgets, "_ALIVE", None), set):
        return
    from vtkmodules.vtkCommonCore import vtkGarbageCollector as collector

    class Alive(set):                                      # as tarefas em andamento: quem entra e quem sai passa por aqui, na thread da tela
        held = False

        def _sync(self):
            if bool(self) != self.held:
                self.held = bool(self)
                (collector.DeferredCollectionPush if self.held else collector.DeferredCollectionPop)()

        def add(self, x):
            super().add(x); self._sync()

        def discard(self, x):
            super().discard(x); self._sync()
    alive = Alive(widgets._ALIVE); alive._sync(); widgets._ALIVE = alive


_calm(widgets)


def _slide(art, kind, wanted, progress=None):
    """Um movimento. `wanted()` diz se ele ainda interessa: escolhido outro, a conta para no próximo passo."""
    def step(msg):
        if not wanted():
            raise InterruptedError
        if progress is not None:
            progress(msg)
    return motions(art, (kind,), step)


def _locale() -> QLocale:
    """Vírgula ou ponto nos campos conforme o idioma escolhido no Scope, não o do Windows."""
    return QLocale(QLocale.Portuguese if num(0.5, 1) == "0,5" else QLocale.C)


def _space(art, matrix, reach, progress=None):
    return None, art.space(matrix, reach)


def _record(art, arches, files, progress=None):
    """(o que o registro diz, a distância entre ele e o articulador já com esses valores)."""
    from ..jaw_record import apply_values, compare, jaw_record, measure
    rec = jaw_record(*arches(), [load_mesh(f) for f in files], progress or (lambda _m: None))
    found = measure(art, rec)
    a = copy.copy(art); a.s = replace(art.s); apply_values(a.s, found)
    return found, compare(a, rec)


def _about(art, deg: float) -> np.ndarray:
    """Giro de `deg` graus em volta do eixo que sobe do meio da arcada (`art.pivot`)."""
    from scipy.spatial.transform import Rotation
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec(np.radians(deg) * np.asarray(art.up)).as_matrix(); T[:3, 3] = art.pivot - T[:3, :3] @ art.pivot
    return T


def touch_marks(points, signed, base) -> np.ndarray:
    """Cores com a mandíbula andando: uma marca pequena em volta de cada ponto que encosta, como a do papel articular. O que só
    está perto fica na cor do dente, para dente separado não parecer contato."""
    from scipy.spatial import cKDTree

    from ..colors import proximity_colors
    base = np.asarray(base, np.uint8); rgb = np.tile(base, (len(points), 1)); d = np.asarray(signed, float)
    on = np.flatnonzero(d <= TOUCH)
    if len(on):
        P = np.asarray(points, float); box = np.flatnonzero(((P > P[on].min(0) - MARK) & (P < P[on].max(0) + MARK)).all(1))
        far, k = cKDTree(P[on]).query(P[box], distance_upper_bound=MARK); near = np.isfinite(far)
        rgb[box[near]] = proximity_colors(np.minimum(d[on[k[near]]], 0.0) - 0.03, base=base)
    return rgb


class ArtDock(QFrame):
    """A faixa embaixo da vista. `view` é a tela do módulo; `matrix()` é o que a mandíbula andou a partir da oclusão."""

    MAX_OPEN = 25.0            # mm nos incisivos

    # ---------- o que cada módulo responde ----------
    def tx(self, key: str, **kw) -> str:
        raise NotImplementedError

    def ready(self) -> bool:
        """As duas arcadas já podem se mover?"""
        raise NotImplementedError

    def job(self, settings, turn: float):
        """(função, argumentos) que monta o `Articulator` fora da tela."""
        raise NotImplementedError

    def arches(self):
        """Função sem argumentos que devolve (superior, inferior) em oclusão, como foram escaneadas: para ler o registro."""
        raise NotImplementedError

    def space_job(self, matrix, reach: float):
        """(função, argumentos) → (campos do mapa ou None, (espaço na frente, atrás))."""
        return _space, (self.art, matrix, reach)

    def front(self):
        """Volta a vista para a frente."""

    def show_pose(self):
        """A mandíbula mudou de lugar: move o que está na tela."""
        raise NotImplementedError

    def solo(self, on: bool):
        """Só a arcada superior à vista, enquanto a linha média é acertada; `False` devolve as duas."""

    def case_key(self):
        """Muda quando o paciente é outro: a linha média e os ângulos lidos do registro são de cada um."""
        return self.view_key()

    def more(self) -> str:
        """Texto do módulo no fim da linha."""
        return ""

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.setObjectName("panel"); self.hide()
        self.on, self.art, self.mov, self.space, self.fields = False, None, {}, None, None
        self._token, self._dir, self._playing = 0, 1, None
        self._made, self._making, self._running = None, None, None       # (o que foi pedido, articulador); o que está sendo montado; [movimento, %]
        self._show_all = False                             # ao ligar, a vista enquadra o aparelho inteiro uma vez
        self._rod = None                                   # (malha do pino, pontos de partida, quais descem)
        self._mid_art = None; self._glass, self._glass_of, self._depth = {}, None, None        # as duas partes do articulador fantasma na tela
        self.found = None                                  # frase com os ângulos lidos do registro do paciente
        self._case = None; self._mid_at = 0.0              # o paciente destes valores; quanto a câmera já girou com a linha média
        v = QVBoxLayout(self); v.setContentsMargins(14, 10, 14, 10); v.setSpacing(8)
        g = QGridLayout(); g.setHorizontalSpacing(10); g.setVerticalSpacing(8); v.addLayout(g)
        a = self.lb_open = QLabel(self.tx("open")); a.setStyleSheet("font-weight: 600;"); g.addWidget(a, 0, 0)
        self.open = QSlider(Qt.Horizontal); self.open.setRange(0, int(self.MAX_OPEN * FINE)); self.open.setToolTip(self.tx("open.tip"))
        self.open.setAccessibleName(self.tx("open")); g.addWidget(self.open, 0, 1)
        self.mm = QDoubleSpinBox(); self.mm.setRange(0, self.MAX_OPEN); self.mm.setDecimals(1); self.mm.setSingleStep(0.5); self.mm.setSuffix(" mm")
        self.mm.setLocale(_locale()); self.mm.setMinimumWidth(max(92, self.mm.minimumSizeHint().width())); g.addWidget(self.mm, 0, 2)
        self.play_open = self._play("open"); g.addWidget(self.play_open, 0, 3)
        row = QHBoxLayout(); row.setSpacing(6); self.kinds, grp = {}, QButtonGroup(self)
        self.slides = QWidget(); sl = QHBoxLayout(self.slides); sl.setContentsMargins(0, 0, 0, 0); sl.setSpacing(6)
        for k, name in SLIDES.items():
            b = self.kinds[k] = QPushButton(self.tx(f"{name}")); b.setCheckable(True); b.setCursor(Qt.PointingHandCursor); b.setMinimumHeight(32)
            grp.addButton(b); sl.addWidget(b); b.clicked.connect(self._picked)
        self._group = grp
        row.addWidget(self.slides); row.addStretch(1)
        self.lb_busy = QLabel(""); self.lb_busy.setStyleSheet(f"color: {theme.ACCENT}; font-weight: 600;"); row.addWidget(self.lb_busy)
        self.bar = QProgressBar(); self.bar.setTextVisible(False); self.bar.setFixedSize(190, 8); row.addWidget(self.bar)
        self.bar.setStyleSheet(f"QProgressBar {{ background: rgba(255,255,255,28); border: none; border-radius: 4px; }}"
                               f"QProgressBar::chunk {{ background: {theme.ACCENT}; border-radius: 4px; }}")
        self.lb_busy.hide(); self.bar.hide()
        self.btn_zero = QPushButton(self.tx("zero")); self.btn_zero.setIcon(icon("undo", theme.TEXT)); self.btn_zero.clicked.connect(self.zero)
        self.btn_values = QPushButton(self.tx("values")); self.btn_values.setIcon(icon("sliders", theme.TEXT))
        self.btn_rec = QPushButton(self.tx("record")); self.btn_rec.setIcon(icon("open", theme.TEXT)); self.btn_rec.setToolTip(self.tx("record.tip"))
        self.btn_rec.clicked.connect(self.read_record)
        self.btn_axis = QPushButton(self.tx("axis")); self.btn_axis.setIcon(icon("eye", theme.TEXT)); self.btn_axis.setCheckable(True)
        self.btn_axis.setToolTip(self.tx("axis.tip")); self.btn_axis.toggled.connect(lambda on: self._draw_axis(on))
        self.btn_ghost = QPushButton(self.tx("ghost")); self.btn_ghost.setIcon(icon("articulator", theme.TEXT)); self.btn_ghost.setCheckable(True)
        self.btn_ghost.setChecked(True); self.btn_ghost.setToolTip(self.tx("ghost.tip")); self.btn_ghost.toggled.connect(lambda _on: self._draw_ghost())
        self.btn_pin = QPushButton(self.tx("pin")); self.btn_pin.setIcon(icon("pin", theme.TEXT)); self.btn_pin.setCheckable(True); self.btn_pin.setChecked(True)
        self.btn_pin.setToolTip(self.tx("pin.tip")); self.btn_pin.toggled.connect(lambda _on: (self._pose_ghost(), self.view.plotter.render()))
        self.btn_ghost.toggled.connect(self.btn_pin.setEnabled)
        self.btn_mid = QPushButton(self.tx("mid")); self.btn_mid.setIcon(icon("compare", theme.TEXT)); self.btn_mid.setCheckable(True)
        self.btn_mid.setToolTip(self.tx("mid.tip")); self.btn_mid.toggled.connect(self._mid_toggled)
        for b in (self.btn_zero, self.btn_ghost, self.btn_pin, self.btn_axis, self.btn_mid, self.btn_rec, self.btn_values):
            b.setMinimumHeight(32); b.setCursor(Qt.PointingHandCursor)
        self.slide = QSlider(Qt.Horizontal); self.slide.setRange(0, 200); self.slide.setAccessibleName(self.tx("slide"))
        self.lb_slide = QLabel(self.tx("slide")); self.lb_slide.setStyleSheet("font-weight: 600;")
        self.lb_mm = QLabel(""); self.lb_mm.setObjectName("muted"); self.play_slide = self._play("slide")
        g.addWidget(self.lb_slide, 1, 0); g.addWidget(self.slide, 1, 1); g.addWidget(self.lb_mm, 1, 2); g.addWidget(self.play_slide, 1, 3)
        g.setColumnStretch(1, 1)
        self._row = row; v.addLayout(row)
        self.text = QLabel(""); self.text.setObjectName("muted"); self.text.setWordWrap(True); v.addWidget(self.text)
        foot = self.foot = QHBoxLayout(); foot.setSpacing(6); v.addLayout(foot); foot.addStretch(1)
        for b in (self.btn_zero, self.btn_ghost, self.btn_pin, self.btn_axis, self.btn_mid, self.btn_rec, self.btn_values):
            foot.addWidget(b)
        self._values_menu(); self._mid_row(g)
        self.open.valueChanged.connect(self._open_slid); self.mm.valueChanged.connect(self._open_typed)
        self.slide.valueChanged.connect(self._moved)
        self._early = QTimer(self); self._early.setSingleShot(True); self._early.timeout.connect(self.warm)
        self._tick = QTimer(self); self._tick.setInterval(30); self._tick.timeout.connect(self._step)
        self._wait = QTimer(self); self._wait.setSingleShot(True); self._wait.setInterval(160); self._wait.timeout.connect(self._measure)
        self._again = QTimer(self); self._again.setSingleShot(True); self._again.setInterval(500); self._again.timeout.connect(self.sync)

    def _play(self, what):
        b = QPushButton(); b.setIcon(icon("play", theme.TEXT)); b.setFixedSize(34, 32); b.setStyleSheet("padding: 0;"); b.setCheckable(True)
        b.setToolTip(self.tx("play")); b.clicked.connect(lambda on: self._start_play(what if on else None))
        return b

    def _values_menu(self):
        m = QMenu(self.btn_values); self.btn_values.setMenu(m)
        box = QWidget(); g = QGridLayout(box); g.setContentsMargins(14, 12, 14, 12); g.setVerticalSpacing(6)
        self.val = {}
        for i, (k, lo, hi, x, suf) in enumerate(VALUES):
            w = self.val[k] = QDoubleSpinBox(); w.setRange(lo, hi); w.setDecimals(2 if hi < 1 else 1); w.setValue(x); w.setSuffix(suf); w.setLocale(_locale()); w.setFixedWidth(112)
            if hi < 1:
                w.setSingleStep(0.05)
            w.valueChanged.connect(lambda _v: self._again.start())
            if k != "turn":                                # este tem a faixa dele, com a arcada à vista
                g.addWidget(QLabel(self.tx(f"v.{k}")), i, 0); g.addWidget(w, i, 1)
        n = QLabel(self.tx("values.note")); n.setObjectName("muted"); n.setWordWrap(True); g.addWidget(n, len(VALUES), 0, 1, 2)
        b = QPushButton(self.tx("values.reset")); b.clicked.connect(self._mean_values)
        g.addWidget(b, len(VALUES) + 1, 0, 1, 2)
        act = QWidgetAction(m); act.setDefaultWidget(box); m.addAction(act)

    def _mean_values(self):
        self.found = None
        for k, _l, _h, x, _s in VALUES:
            if k != "turn":
                self.val[k].setValue(x)
        self._again.start()

    # ---------- linha média ----------
    def _mid_row(self, g):
        """A faixa que gira o scan dentro do articulador: aparece no lugar dos movimentos."""
        self.mid = QWidget(); h = QHBoxLayout(self.mid); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(10)
        a = QLabel(self.tx("mid.turn")); a.setStyleSheet("font-weight: 600;"); h.addWidget(a)
        self.turn = QSlider(Qt.Horizontal); self.turn.setRange(int(-TURN * 10), int(TURN * 10)); self.turn.setSingleStep(1); self.turn.setPageStep(10)
        self.turn.setAccessibleName(self.tx("mid.turn")); h.addWidget(self.turn, 1)
        w = self.val["turn"]; w.setSingleStep(0.5); h.addWidget(w)
        b = self.btn_auto = QPushButton(self.tx("mid.auto")); b.setMinimumHeight(32); b.setToolTip(self.tx("mid.auto.tip")); h.addWidget(b)
        b.clicked.connect(lambda: w.setValue(0.0))
        self.turn.valueChanged.connect(lambda x: w.setValue(x / 10)); w.valueChanged.connect(self._mid_moved)
        g.addWidget(self.mid, 2, 0, 1, 4); self.mid.hide()

    def _mid_on(self) -> bool:
        return self.btn_mid.isChecked()

    def _mid_toggled(self, on):
        if on and (self._glass_of or self.art) is None:
            self.btn_mid.setChecked(False); return
        if on:
            self._no_kind(); self.zero()
        for w in (self.lb_open, self.open, self.mm, self.play_open, self.lb_slide, self.slide, self.lb_mm, self.play_slide, self.slides):
            w.setVisible(not on)
        for b in (self.btn_rec, self.btn_values, self.btn_axis):
            b.setEnabled(not on)
        self.mid.setVisible(on)
        if on:
            self.btn_axis.setChecked(False)
        if not self.on:
            return
        self.solo(on); art = self.art or self._mid_art
        if on:
            self._mid_art = art; self._mid_at = art.turned; self._mid_look(art)
        elif self._again.isActive():
            self._again.stop(); self.sync()                # saiu antes de montar com o último ângulo
        if not on and art is not None:
            self._overview(art)
        self._draw_mid(); self._pose_ghost(); self._say(); self.view.plotter.render()

    def _mid_look(self, art):
        """A superior vista pela oclusal, com a linha média do aparelho em pé na tela."""
        pl = self.view.plotter; cam = pl.camera; w, h = pl.window_size; half = np.tan(np.radians(cam.view_angle / 2))
        c = art.condyle_mid + 64.0 * art.h_front - 45.0 * art.h_up
        cam.focal_point = tuple(c); cam.position = tuple(c - art.up * 46.0 / (half * min(w / max(h, 1), 1.0))); cam.up = tuple(art.front); pl.reset_camera_clipping_range()

    def _lag(self, art) -> np.ndarray:
        """O que falta girar em `art` para ele ficar no ângulo escolhido, enquanto o novo não fica pronto."""
        return _about(art, -self.val["turn"].value() - art.turned)

    def _mid_moved(self, x):
        """O scan gira na tela junto com o controle: quem anda é o aparelho com a câmera, e o scan fica onde foi escaneado."""
        self.turn.blockSignals(True); self.turn.setValue(round(x * 10)); self.turn.blockSignals(False)
        self.btn_mid.setText(self.tx("mid") + (f"  {num(x, 1)}°" if abs(x) > 0.04 else ""))
        if not self._mid_on() or self._mid_art is None:
            return
        T = _about(self._mid_art, -x - self._mid_at); self._mid_at = -x; cam = self.view.plotter.camera
        cam.position, cam.focal_point = (tuple(T[:3, :3] @ np.asarray(p) + T[:3, 3]) for p in (cam.position, cam.focal_point))
        cam.up = tuple(T[:3, :3] @ np.asarray(cam.up))
        self._draw_mid(); self._pose_ghost(); self.view.plotter.render()

    def _draw_mid(self):
        """A linha média do aparelho, com duas travessas para comparar um lado da arcada com o outro."""
        import pyvista as pv
        pl = self.view.plotter; pl.remove_actor("ax_turn", render=False)
        if not self.on or not self._mid_on() or self._mid_art is None:
            return
        a = self._mid_art; f = np.asarray(a.front); base = a.condyle_mid + ((a.incisal - a.condyle_mid) @ a.up - 7.0) * a.up; at = (a.incisal - base) @ f
        bar = lambda p, q, r: pv.Tube(pointa=p, pointb=q, radius=r)  # noqa: E731
        m = bar(base + f * (at + 14), base + f * (at - 62), 0.32)
        for back in (12.0, 34.0):
            m = m + bar(base + f * (at - back) - a.lat * 34, base + f * (at - back) + a.lat * 34, 0.16)
        pl.add_mesh(m, color="#4f8cff", name="ax_turn", pickable=False, reset_camera=False, render=False, lighting=False).user_matrix = self._lag(a)

    def _fresh_case(self):
        """Outro paciente: a linha média volta à automática, e os ângulos lidos do registro do anterior saem."""
        k = self.case_key()
        if k != self._case:
            old, self._case = self._case, k
            if old is not None:
                if self.found is not None:
                    self._mean_values()
                self.val["turn"].setValue(0.0); self._again.stop()

    def _no_kind(self):
        self._group.setExclusive(False)
        for b in self.kinds.values():
            b.setChecked(False)
        self._group.setExclusive(True)

    # ---------- registro do paciente ----------
    def read_record(self, *_a, files=None):
        """Lê a mandíbula escaneada em protrusão ou lateralidade e põe os ângulos do paciente no lugar dos médios."""
        if self.art is None or self.__dict__.get("_reading"):
            return
        if not files:
            files, _ = QFileDialog.getOpenFileNames(self, self.tx("record.pick"), "", "3D (" + " ".join(f"*{e}" for e in sorted(SUPPORTED_MESH_EXTENSIONS)) + ")")
        if not files:
            return
        if len(files) > 2:
            self.text.setText(self.tx("record.fit")); return
        self._reading = True; self.btn_rec.setEnabled(False); self._start_play(None); me = self.view_key()

        def done(res):
            self._reading = False; self.btn_rec.setEnabled(True); self._show_running()
            if self.on and me == self.view_key():
                self._take(*res)

        def fail(tb):
            self._reading = False; self.btn_rec.setEnabled(True); self._show_running()
            code = next((k for k in ("short", "odd", "fit") if tb.strip().endswith(f"RecordError: {k}")), "fit")
            self.text.setText(self.tx("record." + code))
        self.text.setText(""); self._busy(self.tx("record.wait"))
        start_task(self, _record, self.art, self.arches(), list(files), on_done=done, on_fail=fail)

    def view_key(self):
        """Muda quando o caso na tela é outro."""
        return None

    def _take(self, found, off):
        vals = found["values"]
        for k, (x, _d) in vals.items():
            self.val[k].setValue(x)
        if any(k.startswith("bennett") for k in vals):
            self.val["side_shift"].setValue(0.0)
        said = ", ".join(f"{self.tx('v.' + k).lower()} {num(x, 0)}° (±{num(max(d, 1.0), 0)}°)" for k, (x, d) in vals.items())
        self.found = self.tx("record.done", kind=self.tx(SLIDES[found["kind"]]).lower(), values=said, off=num(off, 2))
        self._again.stop(); self.sync()

    # ---------- ligar e preparar ----------
    def set_on(self, on: bool):
        on = bool(on) and self.ready()
        if on == self.on:
            return
        if not on:
            self.btn_mid.setChecked(False)
        self.on = on; self.setVisible(on); self._start_play(None); self._running = None
        self._no_kind()                                    # nenhum movimento escolhido: só se calcula o que for clicado
        self.zero(quiet=True); self.art, self.mov = None, {}
        self._token += 1; self.btn_axis.setChecked(False); self._draw_ghost(); self._show_all = on; self._busy(None)
        if on:
            self.sync()

    def pose_key(self):
        """Muda quando as arcadas, ou onde elas estão, mudam: o articulador montado antes deixa de valer."""
        raise NotImplementedError

    def _want(self):
        return self.pose_key(), tuple(w.value() for w in self.val.values())

    def warm(self):
        """Monta o articulador antes de alguém pedir, para ele aparecer na hora do clique."""
        if self.ready():
            self._fresh_case(); self._make()

    def _make(self):
        """Monta (fora da tela) o articulador para o que está na tela agora, se ainda não foi montado."""
        want = self._want()
        if self._made is not None and self._made[0] == want or self._making == want:
            return
        self._making = want
        val = {k: w.value() for k, w in self.val.items()}; turn = val.pop("turn")
        fn, args = self.job(ArticulatorSettings(**val, curve=CURVE, light=LIGHT, contact_distance=TOUCH, max_opening=self.MAX_OPEN, steps=13, samples=3500), -turn)         # girar o scan para um lado é girar o aparelho para o outro

        def done(art):
            if self._making != want:
                return                                     # já foi pedido outro
            art.turned = -turn; self._making, self._made = None, (want, art)
            self._shape(art)
            if self.on:
                self.sync()

        def fail(_tb):
            if self._making == want:
                self._making = None
                if self.on:
                    self._busy(None); self.text.setText(self.tx("fail"))
        start_task(self, fn, *args, on_done=done, on_fail=fail)

    def _shape(self, art):
        """Calcula o desenho do aparelho para `art` e o guarda nele."""
        if art.__dict__.setdefault("ghost_job", False):
            return
        art.ghost_job = True

        def done(parts):
            art.ghost = parts
            if self.on and self.art is art:
                self._draw_ghost()
        start_task(self, art_ghost.ghost, art, on_done=done, on_fail=lambda _tb: None)

    def sync(self):
        """A oclusão de partida ou um valor mudou: o articulador é montado de novo por trás."""
        if not self.on or not self.ready():
            return
        self._fresh_case(); self._token += 1
        self.art, self.mov, self._running = None, {}, None
        if self._made is None or self._made[0] != self._want():
            self._busy(self.tx("wait")); self.text.setText(""); self._make(); return
        self.art = self._made[1]; self.mov = self.art.__dict__.setdefault("mov", {})     # o que já foi calculado para ele continua valendo
        if self._mid_on():
            self._mid_art = self.art; self._mid_at = self.art.turned; self._draw_mid()
        self._need(); self._draw_axis(); self._draw_ghost(); self._moved()

    # ---------- mostrar que está calculando ----------
    def _busy(self, text, pct=None):
        """Barra ao lado dos movimentos; sem `pct` ela corre sem parar. `None` some com ela."""
        self.bar.setVisible(text is not None); self.lb_busy.setVisible(text is not None)
        if text is not None:
            self.lb_busy.setText(text if pct is None else f"{text}  {pct}%")
            self.bar.setRange(0, 0 if pct is None else 100)
            if pct is not None:
                self.bar.setValue(pct)

    def _show_running(self):
        if self.__dict__.get("_reading"):
            return
        k, pct = self._running or (None, None)
        self._busy(None if k is None else self.tx("calc", kind=self.tx(SLIDES[k]).lower()), pct)

    def kind(self) -> str | None:
        """O movimento escolhido, ou None enquanto ninguém clicou em um."""
        return next((k for k, b in self.kinds.items() if b.isChecked()), None)

    def _picked(self, *_):
        self._start_play(None); self.slide.setValue(0); self._need(); self._draw_axis(); self._moved()

    def _need(self):
        """Calcula o movimento escolhido, se ainda não foi calculado. Os outros esperam o clique."""
        k = self.kind(); have = k in self.mov
        self.slide.setEnabled(have); self.play_slide.setEnabled(have)
        if self.art is None:
            return
        if k is None or have:
            self._running = None                           # o que estava em conta e não interessa mais para sozinho
        elif self._running is None or self._running[0] != k:
            run = self._running = [k, 0]
            wanted = lambda: self._running is run  # noqa: E731

            def step(msg):
                if wanted() and "/" in msg:
                    a, b = msg.rsplit(" ", 1)[1].split("/"); run[1] = int(100 * (int(a) - 1) / max(int(b), 1)); self._show_running()

            def done(res, mov=self.mov):
                mov.update(res)
                if wanted():
                    self._running = None; self._need(); self._draw_axis(); self._moved()

            def fail(_tb):
                if wanted():
                    self._running = None; self._show_running(); self.text.setText(self.tx("fail"))
            start_task(self, _slide, self.art, k, wanted, on_done=done, on_fail=fail, on_progress=step)
        self._show_running()

    def _draw_ghost(self):
        """O articulador transparente em volta das arcadas. A forma é calculada fora da tela, uma vez por articulador."""
        pl, art = self.view.plotter, self.art
        if not self.on or not self.btn_ghost.isChecked():
            self._glass, self._glass_of = {}, None
            for n in art_ghost.NAMES:
                pl.remove_actor("ax_ghost_" + n, render=False)
            if self._depth is not None:
                pl.renderer.RemoveObserver(self._depth); self._depth = None
            pl.render(); return
        if art is None or self._glass_of is art:
            return
        if self._show_all:
            self._show_all = False; self._overview(art)
        parts = getattr(art, "ghost", None)
        if parts is None:                                  # ainda calculando: aparece quando terminar
            self._shape(art); return
        self._glass_of = art
        for n, m in parts.items():
            a = self._glass[n] = pl.add_mesh(m, name="ax_ghost_" + n, pickable=False, reset_camera=False, render=False, smooth_shading=True)
            art_ghost.paint(a, n)
        if self._depth is None:                            # fora dos limites da cena, a câmera o cortaria
            self._depth = pl.renderer.AddObserver("StartEvent", lambda *_: self._deepen())
        self._pose_ghost(); pl.render()

    def _overview(self, a):
        """O articulador inteiro na tela, de frente e um pouco de lado."""
        pl = self.view.plotter; cam = pl.camera
        c = a.incisal - 32.0 * a.front; low = float(getattr(a, "pin", (0, 0, -101.0))[2]) - 22.0; high = 40.0      # do pé ao alto do aparelho, contados do côndilo
        c = c + ((low + high) / 2 - (c - a.condyle_mid) @ a.h_up) * a.h_up; tall = (high - low) / 2 + 30.0
        d = a.h_front * 0.8 + a.lat * 0.5 + a.h_up * 0.22; d = d / np.linalg.norm(d)
        w, h = pl.window_size; half = np.tan(np.radians(cam.view_angle / 2))
        far = max(tall / half, 90.0 / (half * max(w / max(h, 1), 0.2)))
        cam.focal_point = tuple(c); cam.position = tuple(c + d * far); cam.up = tuple(a.h_up); pl.reset_camera_clipping_range()

    def _deepen(self):
        cam = self.view.plotter.camera; d = cam.GetDistance(); near, far = cam.GetClippingRange()
        if self._glass and (near > max(d - 220, 1.0) or far < d + 220):
            cam.SetClippingRange(max(min(near, d - 220), 1.0), max(far, d + 220))

    def _pose_ghost(self):
        for n, a in self._glass.items():
            if n.startswith("lo"):
                a.user_matrix = self.matrix(); a.SetVisibility(not self._mid_on())
            else:
                a.user_matrix = self._lag(self._glass_of) if self._mid_on() else np.eye(4)
        art = self._glass_of
        if art is None or "up_pin" not in self._glass:
            return
        on = self.btn_pin.isChecked(); down, touch = art_ghost.reach(art, self.matrix())
        if self._rod is None or self._rod[0] is not self._glass["up_pin"]:     # a ponta anda e a haste estica: o pino está sempre na altura da mordida
            m = self._glass["up_pin"].mapper.dataset; P = np.array(m.points, float); self._rod = self._glass["up_pin"], P, ((P - art.condyle_mid) @ art.h_up < art.pin[2] + 8.0)[:, None], m
        self._rod[3].points = self._rod[1] + self._rod[2] * down * art.h_up; T = np.eye(4); T[:3, 3] = down * art.h_up; self._glass["up_spot"].user_matrix = T
        if self._mid_on():                                 # de baixo para cima: a mesa e a base tapariam a arcada
            on = False
        for n in art_ghost.PIN:
            self._glass[n].SetVisibility(on and (touch or n != "up_spot"))

    def _draw_axis(self, frame=None):
        """Os côndilos supostos, o eixo de abertura e a linha média, para conferir contra o paciente. `frame` enquadra."""
        import pyvista as pv
        pl = self.view.plotter
        for n in ("ax_hinge", "ax_mid", "ax_tri", "ax_path"):
            pl.remove_actor(n, render=False)
        if self.on and self.art is not None and self.btn_axis.isChecked():
            a = self.art; c1, c2, I = a.condyles[1], a.condyles[-1], a.incisal
            add = lambda m, c, n: pl.add_mesh(m, color=c, name=n, pickable=False, reset_camera=False, render=False)  # noqa: E731
            add(pv.Tube(pointa=c1, pointb=c2, radius=0.6) + pv.Sphere(radius=4, center=c1) + pv.Sphere(radius=4, center=c2), "#e2574f", "ax_hinge")
            add(pv.Tube(pointa=c1, pointb=I, radius=0.25) + pv.Tube(pointa=c2, pointb=I, radius=0.25), "#e2aa3f", "ax_tri")
            if self.kind() in self.mov and np.ptp(self.mov[self.kind()]["caminho"], axis=0).max() > 0.2:
                add(pv.lines_from_points(self.mov[self.kind()]["caminho"]).tube(radius=0.2), "#39c6b4", "ax_path")
            add(pv.Tube(pointa=I + a.front * 8, pointb=I - a.front * 70, radius=0.35), "#4f8cff", "ax_mid")
        if self._glass:
            pl.render(); return                            # com o aparelho à vista, a câmera fica onde está
        if frame is True and self.art is not None:         # de lado e um pouco de cima: vê-se a altura e o alinhamento
            a = self.art; c = (a.incisal + a.condyle_mid) / 2; cam = pl.camera
            cam.focal_point = tuple(c); cam.position = tuple(c + (a.h_front * 0.75 + a.lat * 0.55 + a.h_up * 0.5) * 250); cam.up = tuple(a.h_up)
            pl.reset_camera_clipping_range()
        elif frame is False and self.ready():
            self.front()
        pl.render()

    # ---------- posição ----------
    def opening(self) -> float:
        return self.open.value() / FINE

    def _slide_at(self):
        k = self.kind()
        if self.art is None or k not in self.mov or self.slide.value() == 0:
            return None
        return pose_at(self.mov[k]["matrizes"], self.slide.value() / self.slide.maximum(), self.art.incisal)

    def moved(self) -> bool:
        return self.on and self.art is not None and (self.opening() > 0 or self._slide_at() is not None)

    def matrix(self) -> np.ndarray:
        """O que a mandíbula andou: abre na dobradiça e desliza levando a dobradiça junto."""
        if not self.on or not self.ready():
            return np.eye(4)
        o, M = self.opening(), np.eye(4)
        if self.art is None:
            return M
        if o > 0:
            M = self.art.opening_pose(o)
        S = self._slide_at()
        return M if S is None else S @ M

    def slid(self) -> float:
        """Milímetros que os incisivos deslizaram (sem contar a abertura)."""
        S = self._slide_at()
        if S is None:
            return 0.0
        p = self.art.incisal; q = S[:3, :3] @ p + S[:3, 3] - p
        return float(np.linalg.norm(q - (q @ self.art.up) * self.art.up))

    def zero(self, *_a, quiet=False):
        self._start_play(None)
        for w in (self.open, self.mm, self.slide):
            w.blockSignals(True); w.setValue(0); w.blockSignals(False)
        self.fields = self.space = None; self._wait.stop()
        if not quiet:
            self._moved()

    def _open_slid(self, x):
        self.mm.blockSignals(True); self.mm.setValue(x / FINE); self.mm.blockSignals(False); self._moved()

    def _open_typed(self, x):
        self.open.blockSignals(True); self.open.setValue(round(x * FINE)); self.open.blockSignals(False); self._moved()

    def straight_up(self) -> np.ndarray:
        raise NotImplementedError

    def _moved(self, *_):
        if not self.on:
            return
        self.fields = self.space = None
        self.lb_mm.setText("" if self.kind() is None else num(self.slid(), 1) + " mm")
        self.btn_zero.setEnabled(self.moved())
        self._say(); self._pose_ghost(); self.show_pose()
        if self.moved():
            self._wait.start()

    def _say(self):
        if self._mid_on():
            self.text.setText(self.tx("mid.hint")); return
        if self.art is None:
            self.text.setText(""); return
        out = []
        if self.space is not None:
            mm = lambda x: "> " + num(self._reach(), 0) + " mm" if x is None else num(max(x, 0.0), 1) + " mm"  # noqa: E731
            a, b = self.space
            out.append(self.tx("space", a=mm(a), b=mm(b)))
        out.append(self.tx("mean") if self.found is None else self.found)
        out.append(self.more())
        self.text.setText("  ".join(x for x in out if x))

    def _reach(self) -> float:
        return float(np.ceil(self.opening() + 3.0))

    def _measure(self):
        """Com a mandíbula parada: o contato e o espaço de verdade nessa posição."""
        if not self.moved() or self._playing:
            return
        if self.__dict__.get("_measuring"):
            self._wait.start(); return
        self._measuring = True
        key = (self._token, self.open.value(), self.kind(), self.slide.value())
        fn, args = self.space_job(self.matrix(), self._reach())

        def done(res):
            self._measuring = False
            if self.on and key == (self._token, self.open.value(), self.kind(), self.slide.value()):
                self.fields, self.space = res; self._say(); self.show_pose()

        def fail(_tb):
            self._measuring = False
        start_task(self, fn, *args, on_done=done, on_fail=fail)

    # ---------- mostrar o movimento ----------
    def _start_play(self, what):
        self._playing = what
        self.play_open.setChecked(what == "open"); self.play_slide.setChecked(what == "slide")
        if what:
            self._dir = 1; self._tick.start()
        elif self._tick.isActive():
            self._tick.stop(); self._wait.start()

    def _step(self):
        s = self.open if self._playing == "open" else self.slide
        x = s.value() + self._dir * s.maximum() / 60
        if x >= s.maximum() or x <= 0:
            self._dir = -self._dir
        s.setValue(int(np.clip(round(x), 0, s.maximum())))

    # ---------- nome do que foi salvo ----------
    def suffix(self) -> str:
        """"mordida aberta 5,0 mm", "protrusão 3,0 mm"… para o nome dos arquivos."""
        out = [self.tx("suffix", mm=num(self.opening(), 1))] if self.opening() > 0 else []
        if self._slide_at() is not None:
            out.append(f"{self.tx(SLIDES[self.kind()]).lower()} {num(self.slid(), 1)} mm")
        return ", ".join(out)

"""Pintar uma área da arcada para o programa procurar o scanbody só ali.

Uma barra por cima do 3D escolhe entre clicar no scanbody e pintar a área; na pintura, arrastar com o botão esquerdo
sobre a arcada pinta, Ctrl apaga, e fora da arcada (ou com os outros botões) a vista gira como sempre."""

from __future__ import annotations

import numpy as np
import pyvista as pv
import vtk
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout
from scipy.spatial import cKDTree

from ..i18n import t
from . import theme
from .icons import icon

PAINT = np.array([64, 156, 255], np.uint8)
MIN_POINTS = 30

_QSS = f"""
QFrame#areabar {{ background: rgba(20,24,26,0.88); border: 1px solid rgba(255,255,255,0.12); border-radius: 12px; }}
QFrame#areabar QLabel {{ color: #e5e7eb; background: transparent; border: none; font-size: 9pt; }}
QFrame#areabar QPushButton {{ background: rgba(255,255,255,0.08); color: #e5e7eb; border: none; border-radius: 8px;
                              padding: 6px 14px; }}
QFrame#areabar QPushButton:hover {{ background: rgba(255,255,255,0.16); }}
QFrame#areabar QPushButton:checked {{ background: {theme.ACCENT}; color: white; }}
QFrame#areabar QPushButton#go {{ background: #16a34a; color: white; font-weight: 700; }}
QFrame#areabar QPushButton#go:disabled {{ background: rgba(255,255,255,0.08); color: rgba(255,255,255,0.35); }}
"""


class AreaPaint:
    """Barra do modo "adicionar scanbody" e a pintura em si. `view` é a tela da troca."""

    def __init__(self, view):
        self.view = view
        self.host = view.plotter.interactor
        self.on = False  # modo adicionar ligado
        self.painting_mode = False
        self.mask = None
        self._scan = None
        self._stroke = None  # +1 pinta, -1 apaga
        self._last = None
        self._ring = None
        self._timer = QTimer(self.host); self._timer.setSingleShot(True); self._timer.setInterval(15)
        self._timer.timeout.connect(self._draw)

        f = self.bar = QFrame(self.host); f.setObjectName("areabar"); f.setStyleSheet(_QSS)
        col = QVBoxLayout(f); col.setContentsMargins(12, 9, 12, 9); col.setSpacing(6)
        row = QHBoxLayout(); row.setSpacing(6); col.addLayout(row)
        self.b_click = QPushButton("  " + t("area.click")); self.b_click.setIcon(icon("target", "white"))
        self.b_paint = QPushButton("  " + t("area.paint")); self.b_paint.setIcon(icon("paintbrush", "white"))
        for b, m in ((self.b_click, False), (self.b_paint, True)):
            b.setCheckable(True); b.setAutoExclusive(True); b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, m=m: self.set_mode(m)); row.addWidget(b)
        self.lb_size = QLabel(t("area.size")); row.addSpacing(8); row.addWidget(self.lb_size)
        self.size = QSlider(Qt.Horizontal); self.size.setRange(8, 60); self.size.setValue(25); self.size.setFixedWidth(110)
        row.addWidget(self.size)
        self.b_clear = QPushButton(t("area.clear")); self.b_clear.clicked.connect(self.clear); row.addWidget(self.b_clear)
        self.b_go = QPushButton(t("area.go")); self.b_go.setObjectName("go"); self.b_go.setCursor(Qt.PointingHandCursor)
        self.b_go.clicked.connect(view.search_area); row.addWidget(self.b_go)
        self.hint = QLabel(""); self.hint.setAlignment(Qt.AlignCenter); col.addWidget(self.hint)
        for w in (self.b_click, self.b_paint, self.b_clear, self.b_go, self.size):
            w.setFocusPolicy(Qt.NoFocus)
        f.hide()

    # ---- estado
    def start(self, mask=None):
        """Liga a barra. Com `mask`, volta a uma área já pintada (a busca não achou nada: dá para corrigir)."""
        self.on = True
        scan = self.view.scan
        if self._scan is not scan:
            self._scan = scan
            v = np.asarray(scan.vertices, float)
            self._tree = cKDTree(v)
            self._normals = np.asarray(scan.vertex_normals, float)
            self._poly = pv.PolyData.from_regular_faces(v, np.asarray(scan.faces))
            self._loc = vtk.vtkStaticCellLocator(); self._loc.SetDataSet(self._poly); self._loc.BuildLocator()
        self.mask = np.zeros(len(scan.vertices), bool) if mask is None else mask.copy()
        self.bar.show(); self.bar.raise_()
        self.set_mode(mask is not None)
        self.refresh()

    def stop(self):
        had = self.on and self.mask is not None and self.mask.any()
        self.on = self.painting_mode = False
        self._stroke = None
        self.bar.hide(); self._hide_ring()
        self.host.unsetCursor()
        if had:
            self.mask[:] = False
            self.refresh()
        self.mask = None

    def set_mode(self, paint: bool):
        self.painting_mode = paint
        self.b_paint.setChecked(paint); self.b_click.setChecked(not paint)
        for w in (self.lb_size, self.size, self.b_clear, self.b_go):
            w.setVisible(paint)
        self.hint.setText(t("area.hint") if paint else t("add.hint"))
        self.view.set_click_picking(not paint)
        if not paint:
            self._hide_ring(); self.host.unsetCursor()
        self._buttons(); self.place()

    def clear(self):
        if self.mask is not None:
            self.mask[:] = False
            self.refresh(); self._buttons()

    def _buttons(self):
        n = 0 if self.mask is None else int(self.mask.sum())
        self.b_go.setEnabled(n >= MIN_POINTS); self.b_clear.setEnabled(n > 0)

    def place(self):
        self.bar.setMaximumWidth(max(200, self.host.width() - 16))
        self.bar.adjustSize()
        self.bar.move(max(8, (self.host.width() - self.bar.width()) // 2), 12)

    # ---- mouse (chamado pelo filtro de eventos da tela; True = não passa para o 3D)
    def event(self, ev) -> bool:
        if not (self.on and self.painting_mode):
            return False
        k = ev.type()
        if k == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            hit = self._hit(ev.position())
            if hit is None:
                return False
            self._stroke = -1 if ev.modifiers() & Qt.ControlModifier else 1
            self._last = ev.position()
            self._stamp(hit); self._show_ring(hit); self._later()
            return True
        if k == QEvent.MouseMove:
            if self._stroke is None:
                if ev.buttons() == Qt.NoButton:
                    self._show_ring(self._hit(ev.position())); self._later()
                return False
            p, q = self._last, ev.position()
            n = min(12, max(1, int(max(abs(q.x() - p.x()), abs(q.y() - p.y())) // 6)))
            hit = None
            for i in range(1, n + 1):  # mouse rápido: pinta também entre uma posição e outra
                hit = self._hit(p + (q - p) * (i / n))
                if hit is not None:
                    self._stamp(hit)
            self._last = q
            self._show_ring(hit); self._later()
            return True
        if k == QEvent.MouseButtonRelease and ev.button() == Qt.LeftButton and self._stroke is not None:
            self._stroke = None
            self._buttons()
            return True
        if k == QEvent.Leave:
            self._hide_ring(); self._later()
        return False

    def _hit(self, pos):
        """(ponto, normal, direção do olhar) da arcada sob o mouse, ou None."""
        ren = self.view.plotter.renderer
        w, h = self.view.plotter.render_window.GetSize()
        x = pos.x() * w / max(1, self.host.width())
        y = (self.host.height() - pos.y()) * h / max(1, self.host.height())
        ends = []
        for z in (0.0, 1.0):
            ren.SetDisplayPoint(x, y, z); ren.DisplayToWorld()
            q = np.array(ren.GetWorldPoint()); ends.append(q[:3] / q[3])
        s, p, pc = vtk.mutable(0.0), [0.0] * 3, [0.0] * 3
        sub, cell = vtk.mutable(0), vtk.mutable(0)
        if not self._loc.IntersectWithLine(ends[0], ends[1], 1e-6, s, p, pc, sub, cell):
            return None
        look = ends[1] - ends[0]; look /= np.linalg.norm(look)
        n = np.asarray(self._scan.face_normals[int(cell)], float)
        return np.asarray(p), (n if n @ look < 0 else -n), look

    def radius(self) -> float:
        return self.size.value() / 10.0

    def _stamp(self, hit):
        p, _, look = hit
        idx = np.asarray(self._tree.query_ball_point(p, self.radius()), int)
        if len(idx):  # só o lado voltado para quem pinta: o que está atrás da peça não entra
            self.mask[idx[self._normals[idx] @ look < 0.1]] = self._stroke > 0

    # ---- desenho
    def _later(self):
        if not self._timer.isActive():
            self._timer.start()

    def _draw(self):
        if self.on:
            self._colors()
            self.view.plotter.render()

    def refresh(self):
        self._colors(); self.view.plotter.render()

    def _colors(self):
        a = self.view.plotter.actors.get("scan")
        if a is None or self.mask is None:
            return
        mesh = a.mapper.dataset
        if mesh.n_points != len(self.mask):
            return
        rgb = np.asarray(mesh.point_data["rgb"])
        rgb[:] = np.where(self.mask[:, None], PAINT, self.view.scan_color)
        mesh.GetPointData().GetArray("rgb").Modified(); mesh.Modified()

    def _show_ring(self, hit):
        if hit is None:
            self._hide_ring(); return
        self.host.setCursor(Qt.CrossCursor)
        p, n, _ = hit
        a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); a /= np.linalg.norm(a)
        b = np.cross(n, a)
        th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        pts = p + n * 0.15 + self.radius() * (np.outer(np.cos(th), a) + np.outer(np.sin(th), b))
        pl = self.view.plotter
        if self._ring is None or pl.actors.get("arearing") is not self._ring[0]:
            line = pv.lines_from_points(pts, close=True)
            self._ring = (pl.add_mesh(line, color="white", line_width=2.5, name="arearing", reset_camera=False,
                                      pickable=False, render=False), line)
        self._ring[1].points[:] = pts
        self._ring[1].Modified()
        self._ring[0].SetVisibility(True)

    def _hide_ring(self):
        if self._ring is not None:
            self._ring[0].SetVisibility(False)
        self.host.unsetCursor()

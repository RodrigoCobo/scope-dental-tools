"""Escolher à mão as áreas que fazem o encaixe (`bitefit.fit_bite` com `masks`), quando o automático não basta.

Página com duas vistas 3D lado a lado (a superior à esquerda, a inferior à direita), cada uma olhando a oclusal de
frente e com a câmera própria. Barra em cima: Pintar / Apagar, tamanho do pincel (também Shift + rodinha), pintura
automática, Limpar e Voltar ao resultado. O botão verde do painel (Ajustar a oclusão) encaixa. Arrastar com o botão esquerdo sobre a arcada pinta (ou apaga; Shift ou Ctrl inverte);
fora da arcada, ou com os outros botões, a vista gira como sempre. Ao abrir, a oclusal já vem pintada
(`occlusion.occlusal_mask`)."""

from __future__ import annotations

import numpy as np
import pyvista as pv
import vtk
from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from scipy.spatial import cKDTree

from ..colors import BASE_LOWER, BASE_UPPER
from ..i18n import num, t
from . import theme
from .icons import icon

PAINT = np.array([64, 156, 255], np.uint8)
MIN_POINTS = 200
JAWS = ("upper", "lower")

_QSS = f"""
QFrame#paintbar {{ background: rgba(255,255,255,0.035); border: 1px solid rgba(255,255,255,0.07); border-radius: 12px; }}
QFrame#paintbar QLabel {{ color: #cbd0d6; background: transparent; font-size: 9pt; }}
QFrame#seg {{ background: rgba(0,0,0,0.25); border-radius: 10px; }}
QFrame#seg QPushButton {{ background: transparent; color: #cbd0d6; border: none; border-radius: 8px; padding: 7px 16px;
                          font-weight: 600; }}
QFrame#seg QPushButton:hover {{ background: rgba(255,255,255,0.07); }}
QFrame#seg QPushButton:checked {{ background: {theme.ACCENT}; color: white; }}
QFrame#paintbar QPushButton#tool {{ background: rgba(255,255,255,0.06); color: #e5e7eb; border: none; border-radius: 9px;
                                    padding: 7px 14px; }}
QFrame#paintbar QPushButton#tool:hover {{ background: rgba(255,255,255,0.13); }}
QFrame#paintbar QPushButton#tool:disabled {{ color: rgba(255,255,255,0.3); }}
QFrame#paintbar QSlider::groove:horizontal {{ height: 4px; background: rgba(255,255,255,0.15); border-radius: 2px; }}
QFrame#paintbar QSlider::sub-page:horizontal {{ background: {theme.ACCENT}; border-radius: 2px; }}
QFrame#paintbar QSlider::handle:horizontal {{ background: white; width: 14px; margin: -6px 0; border-radius: 7px; }}
"""


class _Pane(QObject):
    """Uma arcada numa vista 3D própria, com o pincel."""

    def __init__(self, owner, jaw, parent):
        super().__init__(parent)
        self.owner, self.jaw = owner, jaw
        self.plotter = QtInteractor(parent)
        self.plotter.set_background(theme.VIEW_BOTTOM, top=theme.VIEW_TOP)
        self.plotter.enable_anti_aliasing("fxaa")
        self.host = self.plotter.interactor
        self.host.installEventFilter(self)
        self.host.setMouseTracking(True)
        self.mesh = None
        self._stroke = None
        self._last = None
        self._ring = None
        self._timer = QTimer(self); self._timer.setSingleShot(True); self._timer.setInterval(15)
        self._timer.timeout.connect(self.refresh)

    def show(self, mesh, mask):
        """Mostra `mesh` (posição do arquivo) com a oclusal de frente para a câmera."""
        from ..occlusion import occlusal_axis
        self.mesh, self.mask = mesh, mask
        v = np.asarray(mesh.vertices, float)
        self.base = np.tile(np.asarray(BASE_UPPER if self.jaw == "upper" else BASE_LOWER, np.uint8), (len(v), 1))
        pl = self.plotter
        pl.clear(); pl.enable_lightkit()
        self.poly = pv.PolyData.from_regular_faces(v, np.asarray(mesh.faces))
        self.poly["rgb"] = self.base.copy()
        pl.add_mesh(self.poly, scalars="rgb", rgb=True, smooth_shading=True, name="arch")
        self._ring = None
        self.tree = cKDTree(v)
        self.normals = np.asarray(mesh.vertex_normals, float)
        self.loc = vtk.vtkStaticCellLocator(); self.loc.SetDataSet(self.poly); self.loc.BuildLocator()
        c, occ = occlusal_axis(mesh)
        flat = v - np.outer((v - c) @ occ, occ)
        _, _, vt = np.linalg.svd(flat[:: max(1, len(v) // 20000)] - flat.mean(0), full_matrices=False)
        cam = pl.camera
        cam.focal_point = tuple(c)
        cam.position = tuple(c + occ * 100.0)
        cam.up = tuple(vt[1])  # o eixo de trás para a frente do arco fica na vertical da tela
        pl.reset_camera()
        self.refresh()

    # ---- mouse
    def eventFilter(self, obj, ev):
        if obj is not self.host or self.mesh is None:
            return False
        k = ev.type()
        if k == QEvent.Wheel and ev.modifiers() & Qt.ShiftModifier:
            d = ev.angleDelta().y() or ev.angleDelta().x()  # com Shift, alguns mouses mandam a rodinha no eixo x
            self.owner.grow(1 if d > 0 else -1)
            self._show_ring(self._hit(ev.position()))
            return True
        if k == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            hit = self._hit(ev.position())
            if hit is None:
                return False
            erase = self.owner.erasing() != bool(ev.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier))
            self._stroke = -1 if erase else 1
            self._last = ev.position()
            self._stamp(hit); self._show_ring(hit); self._later()
            return True
        if k == QEvent.MouseMove:
            if self._stroke is None:
                if ev.buttons() == Qt.NoButton:
                    self._show_ring(self._hit(ev.position()))
                    self.plotter.render()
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
            self.owner.changed()
            return True
        if k == QEvent.Leave:
            self._hide_ring(); self.plotter.render()
        return False

    def _hit(self, pos):
        """(ponto, normal, direção do olhar) da arcada sob o mouse, ou None."""
        ren = self.plotter.renderer
        w, h = self.plotter.render_window.GetSize()
        x = pos.x() * w / max(1, self.host.width())
        y = (self.host.height() - pos.y()) * h / max(1, self.host.height())
        ends = []
        for z in (0.0, 1.0):
            ren.SetDisplayPoint(x, y, z); ren.DisplayToWorld()
            q = np.array(ren.GetWorldPoint()); ends.append(q[:3] / q[3])
        s, p, pc = vtk.mutable(0.0), [0.0] * 3, [0.0] * 3
        sub, cell = vtk.mutable(0), vtk.mutable(0)
        if not self.loc.IntersectWithLine(ends[0], ends[1], 1e-6, s, p, pc, sub, cell):
            return None
        look = ends[1] - ends[0]; look /= np.linalg.norm(look)
        p = np.asarray(p)
        n = self.normals[self.tree.query(p)[1]]
        return p, (n if n @ look < 0 else -n), look

    def _stamp(self, hit):
        p, _, look = hit
        idx = np.asarray(self.tree.query_ball_point(p, self.owner.radius()), int)
        if len(idx):  # só o lado voltado para quem pinta: o que está atrás da peça não entra
            self.mask[idx[self.normals[idx] @ look < 0.1]] = self._stroke > 0

    # ---- desenho
    def _later(self):
        if not self._timer.isActive():
            self._timer.start()

    def refresh(self):
        if self.mesh is None:
            return
        self.poly["rgb"] = np.where(self.mask[:, None], PAINT, self.base).astype(np.uint8)
        self.poly.Modified()
        self.plotter.render()

    def _show_ring(self, hit):
        if hit is None:
            self._hide_ring(); return
        self.host.setCursor(Qt.CrossCursor)
        p, n, _ = hit
        a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); a /= np.linalg.norm(a)
        b = np.cross(n, a)
        th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        pts = p + n * 0.15 + self.owner.radius() * (np.outer(np.cos(th), a) + np.outer(np.sin(th), b))
        pl = self.plotter
        color = "#f87171" if self.owner.erasing() else "white"
        if self._ring is None or pl.actors.get("ring") is not self._ring[0]:
            line = pv.lines_from_points(pts, close=True)
            self._ring = (pl.add_mesh(line, color=color, line_width=2.5, name="ring", reset_camera=False,
                                      pickable=False, render=False), line)
        self._ring[0].prop.color = color
        self._ring[1].points[:] = pts
        self._ring[1].Modified()
        self._ring[0].SetVisibility(True)

    def _hide_ring(self):
        if self._ring is not None:
            self._ring[0].SetVisibility(False)
        self.host.unsetCursor()


class BitePaint(QWidget):
    """Página da pintura. `view` é a tela do encaixe."""

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.on = False
        self.mask, self.auto_mask = {}, {}
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(6)

        f = QFrame(); f.setObjectName("paintbar"); f.setStyleSheet(_QSS)
        row = QHBoxLayout(f); row.setContentsMargins(8, 6, 8, 6); row.setSpacing(8)
        seg = QFrame(); seg.setObjectName("seg")
        sl = QHBoxLayout(seg); sl.setContentsMargins(3, 3, 3, 3); sl.setSpacing(2)
        self.b_paint = QPushButton("  " + t("bite.paint.brush"))
        self.b_erase = QPushButton("  " + t("bite.paint.erase"))
        grp = QButtonGroup(self); grp.setExclusive(True)
        for b, ic in ((self.b_paint, "paintbrush"), (self.b_erase, "eraser")):
            b.setCheckable(True); b.setCursor(Qt.PointingHandCursor); grp.addButton(b); sl.addWidget(b)
            b.toggled.connect(lambda on, b=b, ic=ic: b.setIcon(icon(ic, "white" if on else "#cbd0d6")))
        self.b_erase.setIcon(icon("eraser", "#cbd0d6"))
        self.b_paint.setChecked(True)
        row.addWidget(seg)
        row.addSpacing(12)
        lb = QLabel(); lb.setPixmap(icon("target", "#cbd0d6").pixmap(16, 16)); row.addWidget(lb)
        self.size = QSlider(Qt.Horizontal); self.size.setRange(5, 60); self.size.setValue(20); self.size.setFixedWidth(130)
        self.size.setToolTip(t("bite.paint.size.tip"))
        self.lb_size = QLabel(""); self.lb_size.setMinimumWidth(52)
        self.size.valueChanged.connect(self._size_text); self._size_text()
        row.addWidget(self.size); row.addWidget(self.lb_size)
        row.addStretch()
        self.b_auto = QPushButton("  " + t("bite.paint.auto")); self.b_auto.setIcon(icon("wand", "#e5e7eb"))
        self.b_auto.clicked.connect(self.auto)
        self.b_clear = QPushButton("  " + t("bite.paint.clear")); self.b_clear.setIcon(icon("trash", "#e5e7eb"))
        self.b_clear.clicked.connect(self.clear)
        self.b_cancel = QPushButton("  " + t("bite.paint.back")); self.b_cancel.setIcon(icon("back", "#e5e7eb"))
        self.b_cancel.clicked.connect(view.stop_paint)
        for b in (self.b_auto, self.b_clear, self.b_cancel):
            b.setObjectName("tool"); b.setCursor(Qt.PointingHandCursor); row.addWidget(b)
        for w in (self.b_paint, self.b_erase, self.b_auto, self.b_clear, self.b_cancel, self.size):
            w.setFocusPolicy(Qt.NoFocus)
        lay.addWidget(f)

        views = QHBoxLayout(); views.setSpacing(8)
        self.panes = {}
        for jaw in JAWS:
            col = QVBoxLayout(); col.setSpacing(4)
            title = QLabel(t(f"bite.{jaw}")); title.setObjectName("muted"); title.setAlignment(Qt.AlignCenter)
            pane = self.panes[jaw] = _Pane(self, jaw, self)
            col.addWidget(title); col.addWidget(pane.host, 1)
            views.addLayout(col, 1)
        lay.addLayout(views, 1)
        self.hint = QLabel(t("bite.paint.hint")); self.hint.setObjectName("muted"); self.hint.setWordWrap(True)
        lay.addWidget(self.hint)

    # ---- estado
    def start(self, meshes):
        """`meshes`: {"upper": malha, "lower": malha} na posição do arquivo. Sem pintura anterior, pinta a oclusal."""
        from ..occlusion import occlusal_mask
        self.on = True
        self._meshes = meshes
        for jaw in JAWS:
            m = meshes[jaw]
            if jaw not in self.mask or len(self.mask[jaw]) != len(m.vertices):
                self.mask[jaw] = occlusal_mask(m)
                self.auto_mask[jaw] = self.mask[jaw].copy()
            self.panes[jaw].show(m, self.mask[jaw])
        self.changed()

    def stop(self):
        self.on = False
        for p in self.panes.values():
            p._stroke = None; p._hide_ring()

    def ready(self) -> bool:
        return all(int(self.mask.get(j, np.zeros(0)).sum()) >= MIN_POINTS for j in JAWS)

    def erasing(self) -> bool:
        return self.b_erase.isChecked()

    def radius(self) -> float:
        return self.size.value() / 10.0

    def grow(self, step: int):
        self.size.setValue(self.size.value() + 2 * step)

    def _size_text(self):
        self.lb_size.setText(f"{num(self.radius(), 1)} mm")

    def auto(self):
        for jaw in JAWS:
            self.mask[jaw][:] = self.auto_mask[jaw]
            self.panes[jaw].refresh()
        self.changed()

    def clear(self):
        for jaw in JAWS:
            self.mask[jaw][:] = False
            self.panes[jaw].refresh()
        self.changed()

    def changed(self):
        self.b_clear.setEnabled(any(m.any() for m in self.mask.values()))
        self.view._update()

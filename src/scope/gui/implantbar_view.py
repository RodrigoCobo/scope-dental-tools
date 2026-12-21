"""Módulo da barra sobre implantes: passo a passo para separar uma prótese sobre implantes em barra e supraestrutura (`scope.implantbar`).

Etapas: prótese e lado oclusal → implantes → eixo de inserção → margem → barra (medidas, ao vivo) → modelar (pincéis na
barra e na prótese) → acabamento (ranhuras e cimento), conferência e exportação. Cada etapa já vem preenchida e pode ser
corrigida no 3D. Na etapa da barra, um desenho rápido (`_live`) acompanha cada mudança."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFontMetrics, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QShortcut, QTransform
from PySide6.QtWidgets import (
    QAbstractButton, QButtonGroup, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget,
    QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSlider, QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)
from pyvistaqt import QtInteractor

from ..i18n import num, t
from ..meshes import SUPPORTED_MESH_EXTENSIONS, load_mesh, save_mesh
from . import theme
from .icons import icon
from .widgets import DropZone, LoadingRing, round_button, section_title, start_task

PAGE_DROP, PAGE_LOADING, PAGE_VIEW = range(3)
RING = np.array([(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)])
S_FILE, S_IMPLANTS, S_AXIS, S_MARGIN, S_BAR, S_MODEL, S_RESULT = range(7)
STEPS = ("file", "implants", "axis", "margin", "bar", "model", "result")
BRUSHES = (("add", "plus"), ("remove", "eraser"), ("smooth", "smooth"), ("pull", "grab"),
           ("level", "ruler"), ("fill", "paintbrush"))
C_PROSTHESIS, C_BAR, C_TOP = "#d9c8a9", "#9fb0c3", "#efe4cf"
C_CONE, C_SEL, C_LINE, C_BLOCK = "#2fb5a2", "#f2b134", "#e5484d", "#f08a3c"
RED = np.array([229.0, 72, 77])
ARROW = 22.0  # mm, seta do eixo de inserção
MAX_TILT = 40  # graus até a oclusal
_PCT = {"implantbar.step.open": 5, "implantbar.step.find": 30, "implantbar.step.margin": 30, "implantbar.step.grid": 8, "implantbar.step.distance": 25,
        "implantbar.step.bar": 50, "implantbar.step.block": 60, "implantbar.step.cut": 75, "implantbar.step.thicken": 40, "implantbar.step.check": 90}


# ---------- trabalho em segundo plano (devolve BarError como resultado: a tela mostra o texto dela) ----------
def _guard(fn, *args, progress):
    from ..implantbar import BarError
    try:
        return fn(*args, progress)
    except BarError as exc:
        return exc


def _open(path, info, progress):
    """`info`: constructionInfo enviado junto; sem ele, vale o da mesma pasta que descreve este arquivo."""
    from .. import construction, implantbar
    progress("implantbar.step.open")
    mesh = implantbar.prepare(load_mesh(path))
    progress("implantbar.step.find")
    axis = implantbar.find_axis(mesh)
    found = implantbar.find_implants(mesh, axis)
    info = construction.read(info) if info else construction.beside(path)
    if info is not None and not construction.fits(info, mesh):
        raise implantbar.BarError("implantbar.err.info_other")
    if info is not None:
        info = construction.pick(info, mesh)
        if info.implants or not info.margins:
            found = construction.merge(info, found)
            axis = axis if axis @ sum(i.axis for i in found) > 0 else -axis
        else:
            found = []
            _use_margins(mesh, info)
    preps = [] if found else implantbar.abutments(mesh, axis)
    return dict(path=path, mesh=mesh, axis=axis, implants=found, info=info, preps=preps,
                path_axis=_path_axis(mesh, axis, info) if preps else axis)


def _use_margins(mesh, info):
    """Términos do constructionInfo, quando a malha não os traz nas cascas."""
    from .. import implantbar
    if not implantbar.finish_lines(mesh):
        implantbar.set_finish(mesh, [q for _n, q in info.margins])


def _path_axis(mesh, axis, info):
    """Eixo de inserção sobre os dentes: o do CAD, se veio e serve; senão, o que menos prende nos preparos."""
    from .. import implantbar
    if info is not None and info.margins and info.axis is not None and abs(info.axis @ axis) > 0.9:
        return info.axis if info.axis @ axis > 0 else -info.axis
    return implantbar.tooth_axis(mesh, axis)


def _join(path, mesh, implants, progress):
    """constructionInfo aberto depois da prótese."""
    from .. import construction, implantbar
    progress("implantbar.step.open")
    info = construction.pick(construction.read(path), mesh)
    if not (info.implants or info.margins):
        raise implantbar.BarError("implantbar.err.info_other")
    if info.implants:
        return info, construction.merge(info, implants), [], None
    _use_margins(mesh, info)
    axis = implantbar.find_axis(mesh) if info.axis is None else info.axis
    return info, [], implantbar.abutments(mesh, axis), _path_axis(mesh, axis, info)


def _find(mesh, axis, teeth, info, progress):
    """Implantes; com `teeth` (sobre dentes), os preparos e o eixo de inserção deles. None: procura e decide."""
    from .. import implantbar
    progress("implantbar.step.find")
    found = [] if teeth else implantbar.find_implants(mesh, axis)
    preps = [] if found or teeth is False else implantbar.abutments(mesh, axis)
    return found, preps, _path_axis(mesh, axis, info) if preps else axis


def _margin(mesh, axis, implants, progress):
    from .. import implantbar
    progress("implantbar.step.margin")
    return implantbar.auto_margin(mesh, axis, implants)


def _design(mesh, axis, implants, margin, st, progress):
    from .. import implantbar
    return _model(mesh, axis, implants, implantbar.design(mesh, axis, implants, margin, st, progress), margin, progress)


def _model(mesh, axis, implants, shape, margin, progress):
    """O que os pincéis precisam: a escultura das duas malhas e a medida da parede."""
    from .. import implantbar
    progress("implantbar.step.check")
    return dict(walls=implantbar.Walls(mesh, axis, implants, shape, margin), bar=implantbar.Brush(shape),
                pros=implantbar.Brush(mesh, implantbar.locked(mesh, axis, implants)))


def _offset(mesh, axis, implants, shape, margin, d, progress):
    from .. import implantbar
    progress("implantbar.step.bar")
    return _model(mesh, axis, implants, implantbar.offset(shape, d), margin, progress)


def _thicken(mesh, axis, implants, shape, margin, wall, progress):
    from .. import implantbar
    progress("implantbar.step.thicken")
    new, mm = implantbar.thicken(mesh, axis, implants, shape, margin, wall)
    return mm, _model(new, axis, implants, shape, margin, progress)


def _live(job, _progress):
    """Desenho da barra para a etapa das medidas; o preparo se reaproveita enquanto só as medidas mudam. `fast`: na grade
    mais grossa, para acompanhar um controle que se arrasta."""
    from .. import implantbar
    key, mesh, axis, implants, margin, st, fast, old = job
    if old is None or old["key"] != key:
        studio = implantbar.Studio(mesh, axis, implants, margin, 0.3)
        spots = studio.stations()
        more = None if implants else studio.suggest(spots, st.height)  # sobre dentes: altura do espaço
        old = dict(key=key, studio=studio, coarse=studio.coarser(0.5), stations=spots, more=more,
                   level=studio.level(spots, more or [0.0] * len(spots)))
        fast = False
    keep = {k: old[k] for k in ("key", "studio", "coarse", "stations", "more", "level")}
    shape = old["coarse"].quick(st, st.bar_thickness + 0.4) if fast else old["studio"].quick(st)
    return dict(keep, fast=fast, **shape)


def _measure(live, _progress):
    """Prepara a medida da espessura da barra (`Studio.solid`), com a forma já na tela."""
    live["studio"].solid()
    live["coarse"].solid()
    return live["key"]


def _cut(mesh, axis, implants, margin, st, shape, adapt, progress):
    from .. import implantbar
    mm = 0.0
    if adapt:  # o usuário pediu: onde faltou parede, a anatomia ganha uma camada lisa (onde não falta, nada muda)
        progress("implantbar.step.thicken")
        mesh, mm = implantbar.thicken(mesh, axis, implants, shape, margin, st.min_thickness + st.cement)
    r = implantbar.separate(mesh, axis, implants, margin, replace(st, grooves=False, dots=False), progress, shape)
    return r, mm, implantbar.Retention(r, st)


def _refinish(result, st, progress):
    from .. import implantbar
    return implantbar.refinish(result, st, progress)


def _export(items, extra, _progress):
    """`extra`: (caminho, implantes, eixo, arquivo de origem, nomes, términos) para gerar também o constructionInfo."""
    for mesh, path in items:
        save_mesh(mesh, path)
    out = [p for _m, p in items]
    if extra:
        from .. import construction
        path, implants, axis, info, names, preps = extra
        parts = [(kind, name, p, m) for kind, name, (m, p) in zip(("Bar", "MergedWaxup"), names, items)]
        construction.write(path, parts, implants, axis, info, preps)
        out.append(path)
    return out


def _tube(line, r, sides=10):
    """Tubo pela linha: (pontos, faces). As faces só dependem do número de pontos, então mover é trocar os pontos."""
    line = np.asarray(line, float)
    d = np.gradient(line, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    ref = np.eye(3)[int(np.argmin(np.abs(d).max(0)))]  # um eixo que a linha não segue
    u = np.cross(d, ref); u /= np.maximum(np.linalg.norm(u, axis=1), 1e-9)[:, None]
    w = np.cross(d, u)
    a = np.arange(sides) * 2 * np.pi / sides
    pts = line[:, None] + r * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * w[:, None])
    i, j = np.meshgrid(np.arange(len(line) - 1), np.arange(sides), indexing="ij")
    k = (j + 1) % sides
    f = np.stack([np.full_like(i, 4), i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j], -1)
    return pts.reshape(-1, 3), f.ravel()


def _rgb(color):
    return QColor(color).getRgbF()[:3]


def _ball(center, r):
    if not hasattr(_ball, "unit"):
        import pyvista as pv
        b = pv.Sphere(radius=1.0)
        _ball.unit = np.array(b.points, float), np.array(b.faces)
    p, f = _ball.unit
    return p * r + center, f


def _wrapped(font, text, width) -> int:
    return QFontMetrics(font).boundingRect(QRect(0, 0, max(width, 20), 1000), Qt.TextWordWrap, text).height()


class Switch(QAbstractButton):
    """Liga e desliga: o texto à esquerda, a chave à direita."""
    W, H = 38, 22

    def __init__(self, text, parent=None):
        super().__init__(parent)
        self.setText(text); self.setCheckable(True); self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        p = self.sizePolicy(); p.setHorizontalPolicy(QSizePolicy.Expanding); p.setHeightForWidth(True)
        self.setSizePolicy(p)
        self._k = 0.0
        self._move = QVariantAnimation(self); self._move.setDuration(130)
        self._move.valueChanged.connect(self._slide)
        self.toggled.connect(self._go)

    def _slide(self, k):
        self._k = float(k)
        self.update()

    def _go(self, on):
        self._move.stop()
        if self.isVisible():
            self._move.setStartValue(self._k); self._move.setEndValue(float(on)); self._move.start()
        else:
            self._slide(on)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return max(self.H + 10, _wrapped(self.font(), self.text(), w - self.W - 12) + 10)

    def sizeHint(self):
        return QSize(200, self.heightForWidth(300))

    def minimumSizeHint(self):
        return QSize(80, self.H + 10)

    def paintEvent(self, _e):
        if not self._move.state() == QVariantAnimation.Running:
            self._k = float(self.isChecked())  # também quando os sinais estavam bloqueados
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        p.setOpacity(1.0 if self.isEnabled() else 0.38)
        r = QRectF(self.width() - self.W, (self.height() - self.H) / 2, self.W, self.H)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRect(0, 0, self.width() - self.W - 12, self.height()), Qt.AlignVCenter | Qt.TextWordWrap, self.text())
        off, on, k = QColor(255, 255, 255, 46 if self.underMouse() else 30), QColor(theme.ACCENT), self._k
        c = QColor.fromRgbF(*(x * (1 - k) + y * k for x, y in zip(off.getRgbF(), on.getRgbF())))
        p.setPen(QPen(QColor(theme.ACCENT_HOVER), 1.4) if self.hasFocus() else Qt.NoPen); p.setBrush(c)
        p.drawRoundedRect(r.adjusted(.7, .7, -.7, -.7), self.H / 2, self.H / 2)
        d = self.H - 6
        p.setPen(Qt.NoPen); p.setBrush(QColor("white"))
        p.drawEllipse(QRectF(r.x() + 3 + k * (self.W - d - 6), r.y() + 3, d, d))


class Choice(QAbstractButton):
    """Cartão de escolha com um desenho do que ele faz; o escolhido fica realçado. `tall`: desenho em cima do texto."""

    def __init__(self, text, art, tall=False, parent=None):
        super().__init__(parent)
        self.art, self.tall = art, tall
        self.setText(text); self.setCheckable(True); self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        p = self.sizePolicy(); p.setHorizontalPolicy(QSizePolicy.Expanding); p.setHeightForWidth(True)
        self.setSizePolicy(p)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        if self.tall:
            return 58 + _wrapped(self.font(), self.text(), w - 16)
        return max(48, _wrapped(self.font(), self.text(), w - 76) + 18)

    def sizeHint(self):
        return QSize(120, self.heightForWidth(150 if self.tall else 300))

    def minimumSizeHint(self):
        return QSize(60, 48)

    def paintEvent(self, _e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        p.setOpacity(1.0 if self.isEnabled() else 0.4)
        on = self.isChecked()
        edge = QColor(theme.ACCENT) if on else QColor(255, 255, 255, 60 if self.underMouse() or self.hasFocus() else 24)
        p.setPen(QPen(edge, 1.5 if on else 1.0))
        p.setBrush(QColor(42, 165, 149, 46) if on else QColor(255, 255, 255, 18 if self.underMouse() else 10))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 10, 10)
        box = QRectF((self.width() - 64) / 2, 10, 64, 32) if self.tall else QRectF(12, (self.height() - 26) / 2, 46, 26)
        self._picture(p, box, on)
        p.setPen(QColor("white" if on else theme.TEXT))
        if self.tall:
            p.drawText(QRect(8, 46, self.width() - 16, self.height() - 50), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
                       self.text())
        else:
            p.drawText(QRect(68, 0, self.width() - 76, self.height()), Qt.AlignVCenter | Qt.TextWordWrap, self.text())

    def _picture(self, p, b, on):
        """Corte da barra (cheia) sobre a gengiva; em `respect` e `pass`, com a parede da supraestrutura em volta."""
        fill = QColor(theme.ACCENT_HOVER if on else theme.MUTED)
        at = lambda x, y: QPointF(b.x() + x * b.width(), b.y() + y * b.height())  # noqa: E731
        q = QPainterPath()
        if self.art in ("organic", "flat"):
            q.moveTo(at(0, .92)); q.cubicTo(at(.25, .55), at(.4, .6), at(.55, .8)); q.cubicTo(at(.7, 1.0), at(.85, .9), at(1, .7))
            gum = QPainterPath(q)
            if self.art == "organic":
                q.lineTo(at(1, .22)); q.cubicTo(at(.85, .42), at(.7, .5), at(.55, .3)); q.cubicTo(at(.4, .08), at(.25, .05), at(0, .42))
            else:
                q.lineTo(at(1, .15)); q.lineTo(at(0, .15))
            q.closeSubpath()
            p.setPen(Qt.NoPen); p.setBrush(fill); p.drawPath(q)
            p.setBrush(Qt.NoBrush); p.setPen(QPen(QColor(theme.DANGER), 2)); p.drawPath(gum)
            return
        if self.art in ("none", "grooves", "dots"):  # a parede da barra de frente
            p.setPen(Qt.NoPen); p.setBrush(fill); p.drawRoundedRect(b.adjusted(6, 2, -6, -2), 4, 4)
            dark = QColor(theme.BG); dark.setAlpha(190)
            p.setBrush(dark)
            if self.art == "grooves":
                for y in (.28, .5, .72):
                    p.drawRoundedRect(QRectF(at(.16, y - .05), at(.84, y + .05)), 1.5, 1.5)
            elif self.art == "dots":
                for y, x0 in ((.34, .26), (.68, .34)):
                    for k in range(4 if x0 < .3 else 3):
                        p.drawEllipse(at(x0 + k * .16, y), 3.1, 3.1)
            return
        if self.art not in ("respect", "pass"):  # um ícone
            icon(self.art, fill.name()).paint(p, b.toRect())
            return
        q.moveTo(at(.04, 1)); q.cubicTo(at(.0, .2), at(.25, 0), at(.5, 0)); q.cubicTo(at(.75, 0), at(1, .2), at(.96, 1))
        p.setBrush(Qt.NoBrush); p.setPen(QPen(QColor(theme.MUTED), 1.6)); p.drawPath(q)
        p.setPen(Qt.NoPen); p.setBrush(fill)
        w, top = (.24, .34) if self.art == "respect" else (.09, .12)
        p.drawRoundedRect(QRectF(at(w, top), at(1 - w, 1)), 3, 3)
        if self.art == "pass":  # onde a parede ficou fina
            p.setBrush(QColor(theme.DANGER)); p.drawRoundedRect(QRectF(at(w, top), at(w + .12, .75)), 2, 2)


class BarView(QWidget):
    """Tela do módulo. `back` volta ao início."""
    back = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.setAcceptDrops(True)
        self._busy = False
        self.step = S_FILE
        self._reset_case()

        lay = QVBoxLayout(self); lay.setContentsMargins(16, 10, 16, 12); lay.setSpacing(8)
        head = QHBoxLayout()
        b = round_button("back"); b.setToolTip(t("nav.home")); b.clicked.connect(self.back)
        head.addWidget(b); head.addSpacing(10)
        col = QVBoxLayout(); col.setSpacing(0)
        ttl = QLabel(t("implantbar.title")); ttl.setObjectName("h2")
        sub = QLabel(t("implantbar.sub")); sub.setObjectName("muted")
        col.addWidget(ttl); col.addWidget(sub)
        head.addLayout(col, 1)
        self.btn_back, self.btn_fwd = QToolButton(), QToolButton()
        flip = QIcon(icon("undo", theme.TEXT).pixmap(24, 24).transformed(QTransform().scale(-1, 1)))
        for b, ic, key, keys, d in ((self.btn_back, icon("undo", theme.TEXT), "implantbar.undo", ("Ctrl+Z",), -1),
                                    (self.btn_fwd, flip, "implantbar.redo", ("Ctrl+Y", "Ctrl+Shift+Z"), 1)):
            b.setIcon(ic); b.setToolTip(f"{t(key)} ({keys[0]})"); b.setFixedSize(38, 38); b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, k=d: self.travel(k))
            for q in keys:
                sc = QShortcut(QKeySequence(q), self); sc.setContext(Qt.WidgetWithChildrenShortcut)
                sc.activated.connect(lambda k=d: self.travel(k))
            head.addWidget(b)
        self.btn_new = QPushButton("  " + t("implantbar.new")); self.btn_new.setIcon(icon("plus", theme.TEXT))
        self.btn_new.setMinimumHeight(38); self.btn_new.setCursor(Qt.PointingHandCursor)
        self.btn_new.clicked.connect(self.new)
        head.addWidget(self.btn_new)
        lay.addLayout(head)

        body = QHBoxLayout(); body.setSpacing(12)
        self.stack = QStackedWidget()
        self.drop = DropZone(title=t("implantbar.drop.title"), subtitle=t("implantbar.drop.sub"))
        self.drop.filesDropped.connect(self.open_files)
        self.drop.clicked.connect(self.browse)
        self.stack.addWidget(self.drop)
        load = QWidget(); ll = QVBoxLayout(load); ll.setAlignment(Qt.AlignCenter); ll.setSpacing(14)
        self.bar = LoadingRing()
        self.lb_load = QLabel(""); self.lb_load.setObjectName("h2"); self.lb_load.setAlignment(Qt.AlignCenter)
        ll.addWidget(self.bar, 0, Qt.AlignCenter); ll.addSpacing(10); ll.addWidget(self.lb_load)
        self.stack.addWidget(load)
        view = QWidget(); vl = QVBoxLayout(view); vl.setContentsMargins(0, 0, 0, 0); vl.setSpacing(6)
        self.plotter = QtInteractor(view)
        self.plotter.set_background(theme.VIEW_BOTTOM, top=theme.VIEW_TOP)
        self.plotter.enable_anti_aliasing("fxaa")
        self.plotter.interactor.installEventFilter(self)
        vl.addWidget(self.plotter.interactor, 1)
        row = QHBoxLayout(); row.setSpacing(8)
        for key in ("occlusal", "gum", "side"):
            b = QPushButton(t(f"implantbar.view.{key}")); b.setMinimumHeight(32); b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, k=key: self.look(k))
            row.addWidget(b)
        self.hint = QLabel(""); self.hint.setObjectName("muted"); self.hint.setStyleSheet("font-size: 8.5pt;")
        self.hint.setWordWrap(True)
        row.addSpacing(8); row.addWidget(self.hint, 1)
        lb = QPushButton(t("implantbar.section")); lb.setMinimumHeight(32); lb.setCursor(Qt.PointingHandCursor)
        lb.setToolTip(t("implantbar.section.face")); lb.clicked.connect(self._face_section)
        self.sec = QSlider(Qt.Horizontal); self.sec.setRange(0, 100); self.sec.setFixedWidth(150)
        self.sec.setToolTip(t("implantbar.section.tip")); self.sec.valueChanged.connect(self._section)
        row.addWidget(lb); row.addWidget(self.sec)
        vl.addLayout(row)
        self.stack.addWidget(view)
        body.addWidget(self.stack, 1)
        body.addWidget(self._build_panel())
        lay.addLayout(body, 1)
        self._note_timer = QTimer(self); self._note_timer.setSingleShot(True); self._note_timer.setInterval(350)
        self._note_timer.timeout.connect(self._commit)
        self._ring_timer = QTimer(self); self._ring_timer.setSingleShot(True)
        self._ring_timer.timeout.connect(self._brush_now)
        self._hint_back = QTimer(self); self._hint_back.setSingleShot(True); self._hint_back.setInterval(1500)
        self._hint_back.timeout.connect(self._update)
        self._drag_timer = QTimer(self); self._drag_timer.setSingleShot(True)
        self._drag_timer.timeout.connect(self._drag_now)
        for sp in self.findChildren(QDoubleSpinBox):  # Ctrl+Z num campo desfaz no programa, não só o texto
            sp.installEventFilter(self); sp.lineEdit().installEventFilter(self)
        self._go(S_FILE)

    # ---------- painel ----------
    def _build_panel(self) -> QFrame:
        pf = QFrame(); pf.setObjectName("panel"); pf.setFixedWidth(340); self._side_panel = pf
        pl = QVBoxLayout(pf); pl.setContentsMargins(16, 12, 16, 12); pl.setSpacing(4)
        self.step_btn = []
        steps = QHBoxLayout(); steps.setSpacing(5)
        for i, key in enumerate(STEPS):
            b = QPushButton(str(i + 1)); b.setCheckable(True); b.setToolTip(t(f"implantbar.s.{key}"))
            b.setFixedHeight(32); b.setMinimumWidth(10); b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(f"QPushButton {{ padding: 0; border: 1px solid {theme.BORDER}; border-radius: 8px;"
                            f" background: transparent; color: {theme.TEXT}; font-weight: 600; }}"
                            f" QPushButton:disabled {{ color: {theme.MUTED}; }}"
                            f" QPushButton:enabled:hover {{ background: rgba(255,255,255,0.06); }}"
                            f" QPushButton:checked {{ background: {theme.ACCENT_DIM}; color: white; font-weight: 700; }}")
            b.clicked.connect(lambda _c=False, k=i: self._step_to(k))
            steps.addWidget(b, 1)
            self.step_btn.append(b)
        pl.addLayout(steps)
        pl.addSpacing(10)
        self.panel = QStackedWidget()
        for make in (self._p_file, self._p_implants, self._p_axis, self._p_margin, self._p_bar, self._p_model,
                     self._p_result):
            w = QWidget(); v = QVBoxLayout(w); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(7)
            make(v)
            v.addStretch()
            sc = QScrollArea(); sc.setWidgetResizable(True); sc.setFrameShape(QFrame.NoFrame); sc.setWidget(w)
            sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            sc.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
            self.panel.addWidget(sc)
        pl.addWidget(self.panel, 1)
        pl.addSpacing(8)
        self.btn_next = QPushButton(""); self.btn_next.setMinimumHeight(42)
        self.btn_next.setCursor(Qt.PointingHandCursor); self.btn_next.setObjectName("accent")
        self.btn_next.clicked.connect(self.next)
        pl.addWidget(self.btn_next)
        return pf

    def resizeEvent(self, e):
        """O painel acompanha a largura da janela: numa tela grande os botões e os controles crescem com ela."""
        super().resizeEvent(e)
        self._side_panel.setFixedWidth(int(np.clip(self.width() * 0.245, 330, 480)))

    def _help(self, v, key):
        v.addWidget(section_title(f"{STEPS.index(key) + 1}.  " + t(f"implantbar.s.{key}")))
        lb = QLabel(t(f"implantbar.h.{key}")); lb.setWordWrap(True); lb.setObjectName("muted")
        v.addWidget(lb)

    def _button(self, v, key, name, fn):
        b = QPushButton("  " + t(key)); b.setIcon(icon(name, theme.TEXT)); b.setMinimumHeight(38)
        b.setCursor(Qt.PointingHandCursor); b.clicked.connect(lambda _c=False: fn())
        v.addWidget(b)
        return b

    def _spin(self, grid, key, value, lo, hi, step, fn, suffix=" mm", decimals=2):
        lb = QLabel(t(key)); lb.setWordWrap(True)
        s = QDoubleSpinBox(); s.setDecimals(decimals); s.setRange(lo, hi); s.setSingleStep(step); s.setValue(value)
        s.setSuffix(suffix); s.setMinimumHeight(30); s.setFixedWidth(112)
        s.valueChanged.connect(fn)
        r = grid.rowCount()
        grid.addWidget(lb, r, 0); grid.addWidget(s, r, 1)
        grid.setColumnStretch(0, 1)
        return s

    def _slide(self, v, key, value, lo, hi, step, fn, suffix=" mm", decimals=2):
        """Medida com campo e controle deslizante ligados."""
        g = QGridLayout(); g.setVerticalSpacing(1)
        sp = self._spin(g, key, value, lo, hi, step, fn, suffix, decimals)
        sl = QSlider(Qt.Horizontal); sl.setRange(round(lo / step), round(hi / step)); sl.setValue(round(value / step))
        sl.valueChanged.connect(lambda k: sp.setValue(k * step))

        def follow(x):
            sl.blockSignals(True); sl.setValue(round(x / step)); sl.blockSignals(False)
        sp.valueChanged.connect(follow)
        g.addWidget(sl, g.rowCount(), 0, 1, 3)
        back = self._back(lambda: sp.setValue(value))
        g.addWidget(back, g.rowCount() - 2, 2)
        see = lambda _x=0: back.setEnabled(abs(sp.value() - value) > 1e-6)  # noqa: E731
        sp.valueChanged.connect(see); see()
        v.addLayout(g)
        return sp

    def _back(self, fn):
        """Botão que volta uma medida ao padrão; apagado quando ela já está nele."""
        ic = icon("undo", theme.TEXT)
        ic.addPixmap(icon("undo", theme.BORDER).pixmap(28, 28), QIcon.Disabled)
        b = QToolButton(); b.setIcon(ic); b.setIconSize(QSize(14, 14)); b.setFixedSize(26, 30)
        b.setToolTip(t("implantbar.p.back")); b.setCursor(Qt.PointingHandCursor)
        b.setStyleSheet("QToolButton { background: transparent; border: none; border-radius: 6px; }"
                        f" QToolButton:hover {{ background: {theme.SURFACE_2}; }}")
        b.clicked.connect(lambda _c=False: fn())
        return b

    def _titled(self, v, key, first):
        """Título de uma escolha, com o botão que volta à primeira opção."""
        row = QHBoxLayout(); row.addWidget(QLabel(t(key)), 1)
        back = self._back(lambda: first.setChecked(True)); row.addWidget(back)
        see = lambda _x=0: back.setEnabled(not first.isChecked())  # noqa: E731
        first.toggled.connect(see); see()
        v.addLayout(row)

    def _p_file(self, v):
        self._help(v, "file")
        self.lb_file = QLabel(""); self.lb_file.setWordWrap(True)
        v.addWidget(self.lb_file)
        self.btn_open = self._button(v, "implantbar.open", "folder", self.browse)
        self.rb_imp, self.rb_teeth = Choice(t("implantbar.kind.implants"), "cylinder"), Choice(t("implantbar.kind.teeth"), "tooth")
        self.g_kind = QButtonGroup(self)
        for i, b in enumerate((self.rb_imp, self.rb_teeth)):
            self.g_kind.addButton(b, i); v.addWidget(b)
        self.rb_imp.setChecked(True)
        self.g_kind.idClicked.connect(lambda i: self.set_teeth(bool(i)))
        self.btn_info = self._button(v, "implantbar.info.open", "plus", self.browse_info)
        self.lb_info = QLabel(""); self.lb_info.setWordWrap(True); self.lb_info.setObjectName("muted")
        v.addWidget(self.lb_info)
        self.btn_flip = self._button(v, "implantbar.flip", "fold", self.flip)
        self.btn_top = self._button(v, "implantbar.fromview", "eye", self.occlusal_from_view)
        for b in (self.btn_open, self.rb_imp, self.rb_teeth, self.btn_info, self.btn_flip, self.btn_top):  # e com a altura
            q = b.sizePolicy(); q.setVerticalPolicy(QSizePolicy.Expanding); b.setSizePolicy(q)
            b.setMaximumHeight(64)
            v.setStretchFactor(b, 10)

    def _p_implants(self, v):
        self._help(v, "implants")
        self.lst = QListWidget(); self.lst.setMaximumHeight(130)
        self.lst.currentRowChanged.connect(self._pick_implant)
        v.addWidget(self.lst)
        g = QGridLayout(); g.setVerticalSpacing(6)
        self.sp_base = self._spin(g, "implantbar.imp.base", 2.8, 1, 6, .1, self._edit_implant)
        self.sp_top = self._spin(g, "implantbar.imp.top", 1.8, .8, 6, .1, self._edit_implant)
        self.sp_high = self._spin(g, "implantbar.imp.height", 4, 1, 20, .25, self._edit_implant)
        v.addLayout(g)
        self.sp_tooth = self._spin(g, "implantbar.imp.tooth", 0, 0, 48, 1, self._set_tooth, "", 0)
        self.sp_tooth.setSpecialValueText("-")
        self.sp_il = self._spin(g, "implantbar.axis.long", 0, -MAX_TILT, MAX_TILT, 1, self._tilt_implant, "°", 1)
        self.sp_is = self._spin(g, "implantbar.axis.short", 0, -MAX_TILT, MAX_TILT, 1, self._tilt_implant, "°", 1)
        self.btn_add = self._button(v, "implantbar.imp.add", "plus", self.add_mode); self.btn_add.setCheckable(True)
        self.btn_add.setStyleSheet(f"QPushButton:checked {{ background: {theme.ACCENT_DIM}; color: white; }}")
        self.btn_del = self._button(v, "implantbar.imp.remove", "trash", self.remove_implant)
        self.btn_find = self._button(v, "implantbar.imp.find", "wand", self.find_again)

    def _p_margin(self, v):
        self._help(v, "margin")
        self._button(v, "implantbar.margin.auto", "wand", self.auto_margin)
        self._button(v, "implantbar.margin.clear", "eraser", self.clear_margin)
        self.btn_close = self._button(v, "implantbar.margin.close", "check", self.close_margin)
        self.btn_close.setObjectName("primary")

    def _p_axis(self, v):
        self._help(v, "axis")
        g = QGridLayout(); g.setVerticalSpacing(6)
        self.sp_long = self._spin(g, "implantbar.axis.long", 0, -MAX_TILT, MAX_TILT, 1, self._tilt, "°", 1)
        self.sp_short = self._spin(g, "implantbar.axis.short", 0, -MAX_TILT, MAX_TILT, 1, self._tilt, "°", 1)
        v.addLayout(g)
        self.lb_axis = QLabel(""); self.lb_axis.setWordWrap(True)
        v.addWidget(self.lb_axis)
        self.lb_block = QLabel(""); self.lb_block.setWordWrap(True)
        v.addWidget(self.lb_block)
        self.btn_mean = self._button(v, "implantbar.axis.mean", "target", lambda: self._set_insertion(None))
        self._button(v, "implantbar.axis.view", "eye", self.axis_from_view)

    def _p_bar(self, v):
        from ..implantbar import Settings
        st = Settings()
        self._help(v, "bar")
        self.lb_live = QLabel(""); self.lb_live.setWordWrap(True); self.lb_live.setTextFormat(Qt.RichText)
        v.addWidget(self.lb_live)
        row = QHBoxLayout(); row.setSpacing(4)
        self._button(row, "implantbar.axis.camera", "camera", self.axis_from_view).setToolTip(t("implantbar.axis.camera.tip"))
        self.bk_axis = self._back(lambda: self._set_insertion(None)); row.addWidget(self.bk_axis)
        row.setStretch(0, 1)
        v.addLayout(row)
        self.rb_organic, self.rb_flat = (Choice(t(f"implantbar.p.{k}"), k, True) for k in ("organic", "flat"))
        self.g_top = QButtonGroup(self)
        self._titled(v, "implantbar.p.shape", self.rb_flat)
        row = QHBoxLayout(); row.setSpacing(8)
        for i, (b, k) in enumerate(((self.rb_flat, "flat"), (self.rb_organic, "organic"))):
            b.setToolTip(t(f"implantbar.p.{k}.tip")); self.g_top.addButton(b, i); row.addWidget(b, 1)
        self.rb_flat.setChecked(True); self.rb_flat.toggled.connect(self._stale_draw)
        v.addLayout(row); v.addSpacing(4)
        self.sp_height = self._slide(v, "implantbar.p.height", st.height, 1, 15, .1, self._stale)
        self.sp_taper = self._slide(v, "implantbar.p.taper", st.taper, 0, 45, .5, self._stale, "°", 1)
        self.sp_edge = self._slide(v, "implantbar.p.edge", st.edge_width, 0, 3, .05, self._stale)
        self.sp_edge_h = self._slide(v, "implantbar.p.edge_h", st.edge_height, .1, 2, .05, self._stale)
        self.sp_round = self._slide(v, "implantbar.p.round", st.rounding, 0, 2, .05, self._stale)
        self.sp_wall = self._slide(v, "implantbar.p.wall", st.min_thickness, .3, 3, .05, self._stale)
        self.w_coping = QWidget(); cl = QVBoxLayout(self.w_coping); cl.setContentsMargins(0, 0, 0, 0)
        self.sp_coping = self._slide(cl, "implantbar.p.coping", st.coping, .2, 2, .05, self._stale)
        v.addWidget(self.w_coping)
        self.sp_body = self._slide(v, "implantbar.p.body", st.bar_thickness, .1, 3, .05, self._stale)
        v.addSpacing(4)
        self.rb_respect, self.rb_pass = (Choice(t(f"implantbar.p.{k}"), k) for k in ("respect", "pass"))
        self._titled(v, "implantbar.p.limit", self.rb_respect)
        self.g_limit = QButtonGroup(self)
        for i, b in enumerate((self.rb_respect, self.rb_pass)):
            self.g_limit.addButton(b, i); v.addWidget(b)
        self.rb_respect.setChecked(True); self.rb_respect.toggled.connect(self._stale)
        self.ck_adapt = Switch(t("implantbar.p.adapt")); self.ck_adapt.setEnabled(False)  # só quando faltar parede
        self.ck_adapt.toggled.connect(self._adapt)
        v.addWidget(self.ck_adapt); v.addSpacing(4)
        self._button(v, "implantbar.p.level", "undo", self.reset_heights)

    def _p_model(self, v):
        self._help(v, "model")
        on = f"{{ background: {theme.ACCENT_DIM}; color: white; }}"
        row = QHBoxLayout(); row.setSpacing(5)
        self.g_target = QButtonGroup(self)
        for i, key in enumerate(("implantbar.bar", "implantbar.anatomy")):
            b = QPushButton(t(key)); b.setCheckable(True); b.setMinimumHeight(32); b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet("QPushButton:checked " + on)
            self.g_target.addButton(b, i); row.addWidget(b, 1)
        self.g_target.button(0).setChecked(True)
        self.g_target.idClicked.connect(lambda _i: self._draw())
        v.addLayout(row)
        g = QGridLayout(); g.setSpacing(5)
        self.g_tool = QButtonGroup(self)
        for i, (key, name) in enumerate(BRUSHES):
            b = QToolButton(); b.setCheckable(True); b.setText(" " + t(f"implantbar.b.{key}")); b.setIcon(icon(name, theme.TEXT))
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon); b.setMinimumHeight(34); b.setCursor(Qt.PointingHandCursor)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setStyleSheet(f"QToolButton {{ background: {theme.SURFACE_2}; border: 1px solid {theme.BORDER};"
                            f" border-radius: 7px; }} QToolButton:checked " + on)
            b.setStyleSheet(b.styleSheet() + "QToolButton { padding: 2px; }")
            self.g_tool.addButton(b, i); g.addWidget(b, i // 2, i % 2)
        self.g_tool.button(0).setChecked(True)
        v.addLayout(g)
        g = QGridLayout(); g.setVerticalSpacing(5)
        idle = lambda *_a: self._ring_timer.start(0)  # noqa: E731
        self.sp_size = self._spin(g, "implantbar.b.size", 4, .5, 20, .5, idle, " mm", 1)
        self.sp_force = self._spin(g, "implantbar.b.force", 50, 5, 100, 5, idle, " %", 0)
        self.sp_offset = self._spin(g, "implantbar.offset", .1, -2, 2, .05, idle)
        v.addLayout(g)
        self._button(v, "implantbar.offset.apply", "layers", self.offset)
        self._button(v, "implantbar.thicken", "wand", self.thicken)
        self.btn_undo = self._button(v, "implantbar.undo", "undo", self.undo)
        self.lb_model = QLabel(""); self.lb_model.setWordWrap(True)
        v.addWidget(self.lb_model)

    def _p_result(self, v):
        self._help(v, "result")
        self.lb_result = QLabel(""); self.lb_result.setWordWrap(True); self.lb_result.setTextFormat(Qt.RichText)
        v.addWidget(self.lb_result)
        self.ck_bar, self.ck_top, self.ck_glass = (Switch(t(k)) for k in ("implantbar.bar", "implantbar.top", "implantbar.glass"))
        for c in (self.ck_bar, self.ck_top, self.ck_glass):
            c.setChecked(True); c.toggled.connect(self._result_view); v.addWidget(c)
        self.g_ret = QButtonGroup(self)
        self.rb_plain, self.rb_groove, self.rb_dots = (Choice(t(f"implantbar.r.{k}"), k, True) for k in ("none", "grooves", "dots"))
        rets = QHBoxLayout(); rets.setSpacing(6)
        for i, b in enumerate((self.rb_plain, self.rb_groove, self.rb_dots)):
            self.g_ret.addButton(b, i); rets.addWidget(b, 1)
        self.rb_plain.setChecked(True)
        self.g_ret.idToggled.connect(lambda _i, on: on and self._finish_later())
        g = QGridLayout(); g.setVerticalSpacing(6)
        self.w_ret = QWidget(); rl = QVBoxLayout(self.w_ret); rl.setContentsMargins(0, 0, 0, 0)
        self.sp_gdepth = self._slide(rl, "implantbar.p.gdepth", .15, .05, .6, .05, self._finish_later)
        self.sp_gstep = self._slide(rl, "implantbar.p.gstep", 1.2, .6, 4, .1, self._finish_later)
        self.w_dot = QWidget(); dl = QVBoxLayout(self.w_dot); dl.setContentsMargins(0, 0, 0, 0)
        self.sp_dot = self._slide(dl, "implantbar.p.dot", .8, .4, 2, .05, self._finish_later)
        rl.addWidget(self.w_dot)
        self.sp_cement = self._spin(g, "implantbar.p.cement", .10, 0, .5, .01, self._finish_later)
        self.sp_mcement = self._spin(g, "implantbar.p.mcement", .03, 0, .5, .01, self._finish_later)
        v.addWidget(QLabel(t("implantbar.apart")))
        self.sl = QSlider(Qt.Horizontal); self.sl.setRange(0, 100); self.sl.valueChanged.connect(self._result_view)
        v.addWidget(self.sl)
        v.addWidget(section_title(t("implantbar.finish")))
        v.addLayout(rets)
        v.addWidget(self.w_ret); self.w_ret.hide()
        v.addLayout(g)
        self.ck_info = Switch(t("implantbar.info.write")); v.addWidget(self.ck_info)
        self._quick = QTimer(self); self._quick.setSingleShot(True); self._quick.timeout.connect(self._quick_now)
        self._measure = QTimer(self); self._measure.setSingleShot(True); self._measure.setInterval(700)
        self._measure.timeout.connect(self._measure_now)
        self._refine = QTimer(self); self._refine.setSingleShot(True); self._refine.setInterval(120)
        self._refine.timeout.connect(lambda: self._live_request(False))
        self._ahead = QTimer(self); self._ahead.setSingleShot(True); self._ahead.setInterval(400)
        self._ahead.timeout.connect(lambda: self._live_request(False))
        self._timer = QTimer(self); self._timer.setSingleShot(True); self._timer.setInterval(0)
        self._timer.timeout.connect(self._preview)
        self._weld = QTimer(self); self._weld.setSingleShot(True); self._weld.setInterval(180)
        self._weld.timeout.connect(self._weld_now)

    # ---------- caso ----------
    def _reset_case(self):
        self.path = ""
        self.info = None  # constructionInfo da prótese, se veio (`construction.Info`)
        self.mesh = None
        self.axis = np.array([0.0, 0.0, 1.0])  # para a oclusal
        self.teeth = False  # sobre dentes, sem implantes
        self.preps, self.path_axis = [], None  # preparos achados e eixo de inserção deles
        self._own_heights = False  # o usuário já mexeu nas alturas da barra
        self.insertion = None  # eixo de inserção escolhido; None: média dos implantes
        self.implants, self.margin, self.result = [], np.zeros((0, 3)), None
        self._auto = True  # a margem ainda é a automática (refaz quando os implantes ou o eixo mudam)
        self._drawing = False  # desenhando a linha do zero, ponto a ponto
        self._press = self._drag = None
        self._ret = self._bar = None  # retenção da barra pronta (`implantbar.Retention`) e a barra com ela, na tela
        self._pending = False  # a retenção ou o cimento mudou: as peças exatas saem ao exportar
        self.model = None  # desenho da barra, prótese e medida da parede, para os pincéis (`_model`)
        self._stroke, self._undo, self._redo = None, [], []  # pinceladas
        self._hist, self._pos = [], -1  # medidas, implantes, eixo e margem, para desfazer e refazer (`travel`)
        self._restoring = False
        self.live = None  # desenho rápido da etapa da barra (`_live`)
        self._live_on = False
        self._live_again = None  # pedido feito com outro a caminho: True rápido, False inteiro
        self._live_pd = None  # o que está na tela
        self._live_seq = self._live_asked = 0  # ordem dos desenhos, para não mostrar um atrasado
        self._quick_ms = 30.0  # quanto o desenho rápido tem demorado
        self._measuring = None  # caso cuja medida da espessura está sendo preparada
        self.heights = []  # altura a mais em cada ponto da barra: [ponto, mm]
        self.level = []  # o mesmo para o topo plano: os pontos por onde o plano passa
        self._adding = False  # o próximo clique põe um implante novo
        self._moved = set()  # peças esculpidas depois da última medida da parede
        self._actors = {}

    @property
    def ins(self) -> np.ndarray:
        from ..implantbar import mean_axis
        if self.insertion is not None:
            return self.insertion
        if self.teeth and self.path_axis is not None:
            return self.path_axis
        key = self.axis.tobytes(), *(i.axis.tobytes() for i in self.implants)
        if self._mean is None or self._mean[0] != key:  # consultado várias vezes a cada passo de um controle
            self._mean = key, mean_axis(self.implants, self.axis)
        return self._mean[1].copy()

    def new(self):
        if self._busy:
            return
        if self.mesh is not None and QMessageBox.question(self, t("implantbar.new"), t("implantbar.discard")) != QMessageBox.Yes:
            return
        self._reset_case()
        self.plotter.clear()
        self.stack.setCurrentIndex(PAGE_DROP)
        self._go(S_FILE)

    # ---------- arquivos ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open_files([u.toLocalFile() for u in e.mimeData().urls()])

    def browse(self):
        if self._busy:
            return
        exts = " ".join(f"*{x}" for x in (*sorted(SUPPORTED_MESH_EXTENSIONS), ".constructionInfo"))
        paths, _ = QFileDialog.getOpenFileNames(self, t("implantbar.open"), str(Path(self.path).parent) if self.path else "",
                                                f"{t('dlg.meshes')} ({exts})")
        if paths:
            self.open_files(paths)

    def browse_info(self):
        if self._busy or self.mesh is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, t("implantbar.info.open"), str(Path(self.path).parent),
                                              "constructionInfo (*.constructionInfo)")
        if path:
            self._join_info(path)

    def _join_info(self, path):
        self._work(_join, path, self.mesh, list(self.implants), done=self._joined)

    def _joined(self, r):
        self.info, self.implants, self.preps, path = r
        self.teeth = not self.implants
        if self.teeth:
            self.path_axis, self._auto = path, True
            self.margin = np.zeros((0, 3))
        self._fill_list()
        self._changed()
        self._update()

    def open_files(self, files):
        if self._busy:
            return
        info = next((f for f in files if Path(f).suffix.lower() == ".constructioninfo"), None)
        files = [f for f in files if Path(f).suffix.lower() in SUPPORTED_MESH_EXTENSIONS]
        if info and not files and self.mesh is not None:  # só o constructionInfo: junta à prótese aberta
            self._join_info(info)
            return
        if not files:
            QMessageBox.information(self, t("dlg.file"), t("dlg.badfile"))
            return
        self._work(_open, files[0], info, done=self._opened)

    def _opened(self, r):
        self._reset_case()
        self.path, self.mesh, self.axis, self.implants = r["path"], r["mesh"], r["axis"], r["implants"]
        self.info, self.preps, self.path_axis = r["info"], r["preps"], r["path_axis"]
        self.teeth = not self.implants and bool(self.preps)
        pl = self.plotter
        pl.clear()
        pl.enable_lightkit()
        self._show_mesh()
        self._go(S_FILE)
        self.look("occlusal")
        self._commit()

    # ---------- tarefas ----------
    def _work(self, fn, *args, done, page=True):
        """Tarefa demorada; `page=False` deixa o 3D à vista e avisa embaixo."""
        self._busy = True
        self._done = done
        self._page = self.stack.currentIndex()
        self.bar.setRange(0, 100); self.bar.setValue(0)
        self.lb_load.setText("")
        if page:
            self.stack.setCurrentIndex(PAGE_LOADING)
        self._update()
        start_task(self, _guard, fn, *args, on_done=self._finished, on_fail=self._failed, on_progress=self._progress)

    def _progress(self, key):
        self.lb_load.setText(t(key))
        if self.stack.currentIndex() == PAGE_VIEW:
            self.hint.setText(t(key))
        self.bar.setValue(max(self.bar.value(), _PCT.get(key, 0)))

    def _finished(self, r):
        from ..implantbar import BarError
        self._busy = False
        if isinstance(r, BarError):
            self.stack.setCurrentIndex(self._page)
            self._update()
            QMessageBox.warning(self, t("implantbar.title"), t(r.key, **r.values))
            return
        self.stack.setCurrentIndex(PAGE_VIEW)
        self._update()
        self._done(r)

    def _failed(self, tb):
        self._busy = False
        self.stack.setCurrentIndex(self._page)
        self._update()
        QMessageBox.critical(self, t("dlg.error"), tb[-2000:])

    # ---------- etapas ----------
    def _step_to(self, step):
        """Clique no número da etapa: voltar com a barra esculpida avisa que mudar algo lá refaz o desenho."""
        if step < S_MODEL <= self.step and self._undo and not self._busy \
                and QMessageBox.question(self, t("implantbar.title"), t("implantbar.remodel")) != QMessageBox.Yes:
            step = self.step
        self._go(step)

    def _go(self, step):
        if self._busy or not self._can(step):
            self._update()
            return
        self.step = step
        self.panel.setCurrentIndex(step)
        self._update()
        self._draw()
        self.sec.setValue(0)
        if step in (S_IMPLANTS, S_MARGIN):
            self.look("gum")
        elif step in (S_AXIS, S_RESULT):
            self.look("side")
        elif step in (S_BAR, S_MODEL):
            self.look("three")
        if step == S_MARGIN and self._auto and not len(self.margin):
            self.auto_margin()
        if step == S_BAR:
            self._live_request(False)

    def _can(self, step) -> bool:
        if step == S_FILE:
            return True
        if self.mesh is None:
            return False
        if step == S_IMPLANTS and self.teeth:
            return False
        if step == S_BAR:
            return self._closed
        if step == S_MODEL:
            return self.model is not None
        return step != S_RESULT or self.result is not None

    def next(self):
        if self._busy:
            return
        if self.step == S_FILE and self.mesh is None:
            self.browse()
        elif self.step == S_BAR:
            self.create()
        elif self.step == S_MODEL:
            self.separate()
        elif self.step == S_RESULT:
            self.export()
        else:
            self._go(self.step + (2 if self.teeth and self.step == S_FILE else 1))

    def _update(self):
        step = self.step
        for i, b in enumerate(self.step_btn):
            b.setEnabled(not self._busy and self._can(i)); b.setChecked(i == step)
        self.panel.setEnabled(not self._busy)
        self.btn_new.setEnabled(not self._busy)
        opened = self.mesh is not None
        key = "implantbar.open" if not opened else {
            S_BAR: "implantbar.create" if self.model is None else "implantbar.next", S_MODEL: "implantbar.cut",
            S_RESULT: "implantbar.export"}.get(step, "implantbar.next")
        self.btn_next.setText(t(key))
        self.btn_next.setEnabled(not self._busy and (step != S_MARGIN or self._closed))
        self.btn_close.setVisible(self._drawing); self.btn_close.setEnabled(len(self.margin) >= 4)
        self.lb_file.setText(t("implantbar.file.teeth" if self.teeth else "implantbar.file.info", f=Path(self.path).name,
                              n=len(self.preps if self.teeth else self.implants)) if opened else "")
        self.btn_info.setEnabled(opened and not self._busy)
        self.lb_info.setText(t("implantbar.info.teeth" if self.teeth else "implantbar.info.used", f=Path(self.info.path).name) if self.info else "")
        for b in (self.btn_open, self.btn_flip, self.btn_top, self.rb_imp, self.rb_teeth):
            b.setVisible(opened)
        self.g_kind.button(int(self.teeth)).setChecked(True)
        self.w_coping.setVisible(self.teeth)
        self.btn_mean.setText("  " + t("implantbar.axis.preps" if self.teeth else "implantbar.axis.mean"))
        self.hint.setText(t("implantbar.hint.draw" if step == S_MARGIN and self._drawing else f"implantbar.hint.{STEPS[step]}"))
        self._fill_list()
        self.btn_undo.setEnabled(bool(self._undo))
        self.bk_axis.setEnabled(self.insertion is not None)
        self._arrows()
        ins = self.ins
        for s, d in zip((self.sp_long, self.sp_short), self._tilt_dirs()):
            s.blockSignals(True); s.setValue(math.degrees(math.atan2(ins @ d, ins @ self.axis))); s.blockSignals(False)
        ang = max((math.degrees(math.acos(min(1.0, float(i.axis @ ins)))) for i in self.implants), default=0.0)
        if self.teeth:
            self.lb_axis.setText(t("implantbar.axis.teeth" if self.insertion is None else "implantbar.axis.custom"))
        else:
            self.lb_axis.setText(t("implantbar.axis.auto" if self.insertion is None else "implantbar.axis.own", a=num(ang, 0)))

    def _stale(self, *_a):
        """Mudou algo que muda o desenho da barra: ele precisa ser refeito (a prótese engrossada fica)."""
        if self._restoring:
            return
        self._note()
        self.result = self.model = None
        self._undo, self._redo = [], []
        self._update()
        self._live_request()

    def _stale_draw(self, *_a):
        """Mudou a forma do topo: os pontos de altura também mudam de lugar."""
        self._stale()
        if not self._restoring:
            self._draw()

    def _block_text(self) -> str:
        """Conexões que prenderiam neste eixo (o corte preenche a retenção delas)."""
        from ..implantbar import blocked
        bad = [f"{i + 1} ({num(a, 0)}°)" for i, a in enumerate(blocked(im, self.ins) for im in self.implants) if a >= 0.5]
        if not self.implants:
            return ""
        return t("implantbar.block.some", l=", ".join(bad)) if bad else t("implantbar.block.none")

    # ---------- barra ao vivo ----------
    def _live_key(self):
        """O que obriga a preparar o caso de novo; o resto são medidas, e o desenho sai na hora."""
        return (id(self.mesh), self.ins.tobytes(), self.margin.tobytes(),
                tuple((i.base.tobytes(), i.axis.tobytes(), i.base_radius, i.top_radius, i.height) for i in self.implants))

    def _live_request(self, fast=True):
        """Pede o desenho com as medidas de agora; com um a caminho, só o último pedido vale. Primeiro sai o rápido e,
        assim que o controle para, o inteiro com as medidas. Na etapa da margem ele se adianta, para a barra já estar
        pronta quando a etapa dela abrir."""
        if self.mesh is None or not self._closed or self._busy or self.step not in (S_MARGIN, S_BAR):
            return
        if self.step == S_MARGIN and (self._drag is not None or fast):
            self._ahead.start()
            return
        if fast and (self._quick_ms < 90 or not self._live_on) and self.live is not None and self.live["key"] == self._live_key():
            if not self._quick.isActive():  # vários passos do controle entre duas telas contam como um
                self._quick.start(0)
            return
        if self._live_on:
            self._live_again = fast if self._live_again is None else self._live_again and fast
            return
        key = self._live_key()
        if self.live is None or self.live["key"] != key:
            self.lb_live.setText(t("implantbar.step.bar"))
        self._live_on = True
        self._live_seq += 1
        self._live_asked = self._live_seq
        job = (key, self.mesh, self.ins, deepcopy(self.implants), self.margin.copy(), self.settings(), fast, self.live)
        start_task(self, _guard, _live, job, on_done=self._live_done, on_fail=self._live_failed)

    def _quick_now(self):
        """O desenho rápido, aqui mesmo: são poucos milissegundos, e numa thread ele disputaria com a tela e demoraria o
        dobro. Num computador em que ele pese, volta a ser em segundo plano."""
        from ..implantbar import BarError
        r = self.live
        if self._busy or self.step != S_BAR or r is None or r["key"] != self._live_key():
            return self._live_request(False)
        if self._measure.isActive():  # a medida espera a mão parar
            self._measure.start()
        t0 = perf_counter()
        self._live_seq += 1  # o inteiro que estiver a caminho já nasceu velho
        try:
            self.live = _live((r["key"], None, None, None, None, self.settings(), True, r), None)
        except BarError as exc:
            self.lb_live.setText(f"<span style='color:#e0a030'>{t(exc.key, **exc.values)}</span>")
        else:
            self._show_live()
        self._quick_ms += ((perf_counter() - t0) * 1000 - self._quick_ms) * 0.3
        self._refine.start()

    def _live_failed(self, tb):
        self._live_on, self._live_again = False, None
        self.lb_live.setText(tb.strip().splitlines()[-1][:200])

    def _live_done(self, r):
        from ..implantbar import BarError
        self._live_on = False
        again, self._live_again = self._live_again, None
        if self.mesh is None or self.step not in (S_MARGIN, S_BAR):
            return
        old = self.live is not None and not isinstance(r, BarError) and self.live["key"] == r["key"]
        if old and self._live_asked != self._live_seq:  # as medidas mudaram enquanto ele era feito
            if again is not None:
                self._live_request(again)
            return
        if isinstance(r, BarError):
            self.lb_live.setText(f"<span style='color:#e0a030'>{t(r.key, **r.values)}</span>")
        elif r["key"][0] == id(self.mesh):
            new = self.live is None or self.live["key"] != r["key"]
            if new or not self.heights:
                self._place_spots(r)
            self.live = r
            if self.step == S_BAR:
                if not r["fast"]:
                    self._live_text(r)
                self._show_live(new)
            if new and self.teeth and not self._own_heights:  # as alturas do espaço entram no desenho
                again = False
            elif r["fast"] and again is None:
                self._refine.start()
            self._prepare_measure(r)
        if again is not None:
            self._live_request(again)

    def _place_spots(self, r):
        """Pontos de altura do caso novo. Sobre dentes, a altura sai do espaço que a prótese tem em cada um; cada ajuste
        do usuário vai para o ponto novo mais perto."""
        for name, spots, more in (("heights", r["stations"], r["more"] or [0.0] * len(r["stations"])), ("level", *r["level"])):
            old = getattr(self, name)
            if self._own_heights and old:
                more = [min(old, key=lambda q: np.linalg.norm(q[0] - p))[1] for p in spots]
            setattr(self, name, [[np.array(p, float), float(m)] for p, m in zip(spots, more)])
        self._sync()

    def _prepare_measure(self, r):
        """Com a forma na tela, prepara a espessura da barra (demora mais) e refaz as medidas."""
        if self._measuring == r["key"]:
            return
        self._measure.start()

    def _measure_now(self):
        r = self.live
        if r is None or self._measuring == r["key"] or self.step not in (S_MARGIN, S_BAR):
            return
        if self._busy or self._live_on or self._drag is not None or self._quick.isActive() or self._refine.isActive():
            self._measure.start()
            return
        self._measuring = r["key"]

        def done(key):
            if self.live is not None and self.live["key"] == key:
                self._live_request(False)
        start_task(self, _guard, _measure, r, on_done=done, on_fail=lambda _tb: None)

    def _live_text(self, r):
        """Medidas do desenho, com aviso no que passou do mínimo."""
        from ..implantbar import MILL_BAR, MILL_COPING, MILL_EDGE
        body = r["body"][np.isfinite(r["body"])]
        least = np.percentile(body, 0.5) if len(body) else np.nan
        lines = []
        for key, d, low, color in (("implantbar.live.wall", r["thin"], self.sp_wall.value(), "#e5484d"),
                                   ("implantbar.live.bar", least, self.sp_body.value(), C_BLOCK)):
            if np.isfinite(d):
                text = t(key, d=num(max(d, 0), 2))
                lines.append(f"<span style='color:{color}'>{text}</span>" if d < low - 0.05 else text)
        if self.sp_edge_h.value() < MILL_EDGE - 1e-6 or least < MILL_BAR - 0.1:
            lines.append(f"<span style='color:{C_BLOCK}'>{t('implantbar.warn.mill')}</span>")
        if self.teeth and self.sp_coping.value() < MILL_COPING - 1e-6:
            lines.append(f"<span style='color:{C_BLOCK}'>{t('implantbar.warn.coping')}</span>")
        self.ck_adapt.setEnabled(bool(self.rb_pass.isChecked() and r["lack"].max() > 0.1))
        self.lb_live.setText("<br>".join(x for x in (*lines, self._block_text()) if x))

    def _show_live(self, new=False):
        """Põe o desenho na tela. Se a barra já está lá, só troca a forma dela: nada pisca nem se refaz."""
        if new or "live" not in self._actors:
            self._draw()
            return
        self._light = True
        try:
            self._draw_live()
            self._draw_ends()
            if self.sec.value():
                self._cut_bar()
        finally:
            self._light = False
        self.plotter.render()

    def _draw_live(self):
        import pyvista as pv
        r = self.live
        if r is None:
            return
        base = np.array([int(C_BAR[k:k + 2], 16) for k in (1, 3, 5)], float)
        k = np.clip((r["lack"] - 0.05) / 0.15, 0, 1)[:, None]
        rgb = base * (1 - k) + RED * k
        thin = np.nan_to_num(r["body"], nan=9.0) < self.sp_body.value() - 0.1  # a própria barra fina: laranja
        rgb[thin & (k[:, 0] < 0.5)] = [int(C_BLOCK[q:q + 2], 16) for q in (1, 3, 5)]
        pd = pv.PolyData(r["points"], np.column_stack([np.full(len(r["faces"]), 3), r["faces"]]).ravel())
        pd.point_data["rgb"] = rgb.astype(np.uint8)
        pd.point_data["Normals"] = r["normals"]
        pd.GetPointData().SetActiveNormals("Normals")
        self._live_pd = pd
        self._add("live", pd, scalars="rgb", rgb=True, smooth_shading=True)

    def _adapt(self, *_a):
        """Adaptar a anatomia só muda o corte: o desenho da barra fica."""
        if self._restoring:
            return
        self._note()
        self.result = None
        self._update()

    def reset_heights(self):
        for h in self._spots:
            h[1] = 0.0
        self._own_heights = True
        self._stale()
        self._draw()

    # ---------- lado oclusal ----------
    def _set_axis(self, axis):
        if self.mesh is None or self._busy:
            return
        self.axis, self.insertion = axis, None
        self._auto, self.margin = True, np.zeros((0, 3))
        self._stale()
        self._work(_find, self.mesh, axis, None, self.info, done=self._found)

    def set_teeth(self, on):
        """Com implantes ou sobre dentes: procura o que falta para o tipo escolhido."""
        if self.mesh is None or self._busy or on == self.teeth:
            self._update()
            return
        self.insertion, self._auto, self.margin, self.heights = None, True, np.zeros((0, 3)), []
        self.level, self._own_heights = [], False
        self._stale()
        self._work(_find, self.mesh, self.axis, on, self.info, done=lambda r: self._found(r, on))

    def flip(self):
        self._set_axis(-self.axis)

    def occlusal_from_view(self):
        self._set_axis(self._view_dir())

    def _view_dir(self) -> np.ndarray:
        """Direção da peça para quem olha."""
        cam = self.plotter.camera
        d = np.array(cam.position) - np.array(cam.focal_point)
        return d / np.linalg.norm(d)

    def _found(self, r, teeth=None):
        self.implants, self.preps, self.path_axis = r
        self.teeth = (not self.implants and bool(self.preps)) if teeth is None else teeth
        self._changed()
        self.look("occlusal" if self.step == S_FILE else "gum")

    # ---------- implantes ----------
    def _fill_list(self):
        cur = self.lst.currentRow()
        self.lst.blockSignals(True)
        self.lst.clear()
        for i in range(len(self.implants)):
            self.lst.addItem(self._implant_name(i))
        self.btn_add.setChecked(self._adding)
        self.lb_block.setText(self._block_text())
        if self.implants:
            self.lst.setCurrentRow(min(max(cur, 0), len(self.implants) - 1))
        self.lst.blockSignals(False)
        self._show_implant()

    def _show_implant(self):
        i = self.lst.currentRow()
        on = 0 <= i < len(self.implants)
        self.btn_del.setEnabled(on)
        self.sp_tooth.setEnabled(on)
        self.sp_tooth.blockSignals(True); self.sp_tooth.setValue(self.implants[i].tooth if on else 0)
        self.sp_tooth.blockSignals(False)
        for s, d in zip((self.sp_il, self.sp_is), self._tilt_dirs()):
            s.setEnabled(on)
            if on:
                ax = self.implants[i].axis
                s.blockSignals(True); s.setValue(math.degrees(math.atan2(ax @ d, ax @ self.axis))); s.blockSignals(False)
        for s, a in ((self.sp_base, "base_radius"), (self.sp_top, "top_radius"), (self.sp_high, "height")):
            s.setEnabled(on)
            if on:
                s.blockSignals(True); s.setValue(getattr(self.implants[i], a)); s.blockSignals(False)

    def _pick_implant(self, _row):
        self._show_implant()
        self._draw()

    def _edit_implant(self, *_a):
        i = self.lst.currentRow()
        if 0 <= i < len(self.implants):
            im = self.implants[i]
            im.base_radius, im.top_radius, im.height = (s.value() for s in (self.sp_base, self.sp_top, self.sp_high))
            self._changed()

    def _set_tooth(self, *_a):
        i = self.lst.currentRow()
        if 0 <= i < len(self.implants):  # só um rótulo: nada se recalcula
            self.implants[i].tooth = int(self.sp_tooth.value())
            self._note()
            self.lst.item(i).setText(self._implant_name(i))

    def _implant_name(self, i):
        n = self.implants[i].tooth
        return t("implantbar.imp.n", n=i + 1) + (f"  ·  {n}" if n else "")

    def _tilt_implant(self, *_a):
        i = self.lst.currentRow()
        if 0 <= i < len(self.implants):
            self.implants[i].axis = self._tilted(self.sp_il.value(), self.sp_is.value())
            self._changed()

    def add_mode(self):
        self._adding = self.btn_add.isChecked()
        self.hint.setText(t("implantbar.hint.add" if self._adding else "implantbar.hint.implants"))

    def _changed(self):
        if self._auto and self.step < S_MARGIN:  # refeita ao entrar na etapa da margem
            self.margin = np.zeros((0, 3))
        self._stale()
        self._draw()

    def remove_implant(self):
        i = self.lst.currentRow()
        if 0 <= i < len(self.implants):
            del self.implants[i]
            self._changed()

    def find_again(self):
        if not self._busy:
            self._work(_find, self.mesh, self.axis, False, self.info, done=lambda r: self._found(r, False))

    def _add_implant(self, p):
        from .. import implantbar
        if not self._adding:  # clique num implante da lista: só seleciona
            for i, o in enumerate(self.implants):
                q = p - o.base
                if np.linalg.norm(q - (q @ o.axis) * o.axis) < o.base_radius + 0.5:
                    self.lst.setCurrentRow(i)
                    return
        im = implantbar.implant_at(self.mesh, self.axis, p)
        if any(np.linalg.norm(o.base - im.base) < 1.5 for o in self.implants):  # o canal dali já tem dono
            im = implantbar.Implant(np.array(p, float), np.array(self.axis), 2.4, 1.8)
        self._adding = False
        self.implants.append(im)
        self._changed()
        self.lst.setCurrentRow(len(self.implants) - 1)

    # ---------- margem e eixo de inserção ----------
    def auto_margin(self):
        if self.mesh is not None and not self._busy:
            self._work(_margin, self.mesh, self.ins, list(self.implants), done=self._margin_done)

    def _margin_done(self, pts):
        self.margin, self._auto, self._drawing = pts, True, False
        self._stale()
        self._draw()

    def clear_margin(self):
        self._drawing = True
        self._edit_margin(np.zeros((0, 3)))
        self._update()

    def axis_from_view(self):
        d = self._view_dir()
        self._set_insertion(d if d @ self.axis >= 0 else -d)  # vista da gengiva ou da oclusal: o mesmo eixo

    def _set_insertion(self, axis):
        if axis is not None and axis @ self.axis < math.cos(math.radians(MAX_TILT + 10)):
            QMessageBox.warning(self, t("implantbar.title"), t("implantbar.axis.far"))
            return
        self.insertion = axis
        self._changed()

    def _tilt_dirs(self):
        """Direções da peça no plano oclusal: a do lado mais comprido e a do mais curto."""
        from ..implantbar import frame
        if self.mesh is None:
            return np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        key = self.axis.tobytes()
        if self._dirs is None or self._dirs[0] != key:
            R = frame(self.axis)
            vec = np.linalg.eigh(np.cov((self._V[::7] @ R.T)[:, :2].T))[1]
            self._dirs = key, np.array([*vec[:, 1], 0]) @ R, np.array([*vec[:, 0], 0]) @ R
        return self._dirs[1:]

    def _tilted(self, a, b) -> np.ndarray:
        """Eixo inclinado `a` graus para os lados e `b` para frente e trás, a partir da oclusal."""
        lo, sh = self._tilt_dirs()
        d = self.axis + math.tan(math.radians(a)) * lo + math.tan(math.radians(b)) * sh
        return d / np.linalg.norm(d)

    def _tilt(self, *_a):
        self._set_insertion(self._tilted(self.sp_long.value(), self.sp_short.value()))

    def _edit_margin(self, pts):
        self.margin, self._auto = np.asarray(pts, float).reshape(-1, 3), False
        if len(self.margin) < 4:  # apagou pontos demais: volta a desenhar
            self._drawing = True
        self._stale()
        self._draw()

    @property
    def _closed(self) -> bool:
        """A linha da margem está pronta para fazer a barra?"""
        return not self._drawing and len(self.margin) >= 4

    def close_margin(self):
        """Fecha a linha desenhada do zero, do último ponto ao primeiro."""
        if self._drawing and len(self.margin) >= 4:
            self._drawing = False
            self._edit_margin(self.margin)
            self._update()

    def _margin_click(self, p):
        """Desenhando do zero, o ponto entra no fim; com a linha pronta, entre os dois vizinhos do clique."""
        from .. import implantbar
        m = self.margin
        if self._drawing:
            self._edit_margin(np.vstack([m, p]))
            return
        curve = implantbar.closed_curve(m)
        at = np.array([int(np.argmin(np.linalg.norm(curve - q, axis=1))) for q in m])
        at[0] = 0
        k = int(np.argmin(np.linalg.norm(curve - p, axis=1)))
        self._edit_margin(np.insert(m, int(np.searchsorted(at, k, side="right")), p, axis=0))

    # ---------- barra ----------
    @property
    def _spots(self) -> list:
        """Os pontos de altura em uso: ao longo da barra ou os do topo plano."""
        return self.level if self.rb_flat.isChecked() else self.heights

    def settings(self):
        from ..implantbar import Settings
        return Settings(
            height=self.sp_height.value(), taper=self.sp_taper.value(), edge_width=self.sp_edge.value(),
            edge_height=self.sp_edge_h.value(), rounding=self.sp_round.value(),
            heights=tuple((p.copy(), h) for p, h in self._spots), flat=self.rb_flat.isChecked(), min_thickness=self.sp_wall.value(),
            bar_thickness=self.sp_body.value(), coping=self.sp_coping.value(),
            respect=self.rb_respect.isChecked(), cement=self.sp_cement.value(),
            margin_cement=min(self.sp_mcement.value(), self.sp_cement.value()), grooves=self.rb_groove.isChecked(),
            dots=self.rb_dots.isChecked(), dot_size=self.sp_dot.value(),
            groove_depth=self.sp_gdepth.value(), groove_step=self.sp_gstep.value())

    def create(self):
        if self._busy or not self._closed:
            return
        if self.model is not None:
            self._go(S_MODEL)
            return
        self._work(_design, self.mesh, self.ins, list(self.implants), self.margin.copy(), self.settings(),
                   done=self._designed)

    def _designed(self, model):
        self._set_model(model)
        self._undo, self._redo = [], []
        self.lb_model.setText("")
        self.g_target.button(0).setChecked(True)
        self._go(S_MODEL)

    # ---------- modelar ----------
    def _set_model(self, model):
        self.model, self.result, self._moved = model, None, set()

    @property
    def _which(self) -> str:
        return "bar" if self.g_target.checkedId() == 0 else "pros"

    def _args(self):
        return self.mesh, self.ins, list(self.implants), self.model["bar"].mesh(), self.margin.copy()

    def _snapshot(self):
        """Guarda a barra e a prótese para o Desfazer."""
        self._undo.append(self._sculpted())
        del self._undo[:-20]
        self._redo = []

    def _sculpted(self):
        bar, pros = self.model["bar"], self.model["pros"]
        return bar, bar.V.copy(), pros, pros.V.copy(), self.mesh

    def undo(self):
        self._swap(self._undo, self._redo)

    def redo(self):
        self._swap(self._redo, self._undo)

    def _swap(self, src, dst):
        """Volta (ou refaz) uma pincelada; a situação de agora vai para a outra pilha."""
        if self._busy or not src or self.model is None or self._stroke is not None:
            return
        dst.append(self._sculpted())
        bar, vb, pros, vp, mesh = src.pop()
        other = mesh is not self.mesh or bar is not self.model["bar"]
        bar.V, pros.V = vb, vp
        self.model["bar"], self.model["pros"], self.result = bar, pros, None
        self.lb_model.setText("")
        if mesh is not self.mesh:
            self.mesh = mesh
            self._mesh_old = True
        self._moved = {"bar", "pros"} if other else self._moved | {self._which}
        self._update()
        self._draw()

    # ---------- desfazer e refazer ----------
    _KEEP = ("teeth", "axis", "insertion", "implants", "margin", "_auto", "_drawing", "heights", "level", "_own_heights", "preps",
             "path_axis", "info")

    def _fields(self):
        """(campos que mudam o desenho, campos do acabamento)."""
        return ((self.sp_height, self.sp_taper, self.sp_edge, self.sp_edge_h, self.sp_round, self.sp_wall, self.sp_coping,
                 self.sp_body, self.rb_respect, self.rb_pass, self.rb_organic, self.rb_flat),
                (self.ck_adapt, self.rb_plain, self.rb_groove, self.rb_dots, self.sp_gdepth, self.sp_gstep, self.sp_dot,
                 self.sp_cement, self.sp_mcement))

    def _state(self) -> dict:
        def plain(x):
            if isinstance(x, np.ndarray):
                return x.tobytes()
            if isinstance(x, (list, tuple)):
                return tuple(plain(k) for k in x)
            return tuple(plain(k) for k in vars(x).values()) if hasattr(x, "base_radius") else x
        s = {k: getattr(self, k) if k == "info" else deepcopy(getattr(self, k)) for k in self._KEEP}
        val = [[w.value() if isinstance(w, QDoubleSpinBox) else w.isChecked() for w in part] for part in self._fields()]
        # o que o programa preenche sozinho (margem automática, alturas) não conta como mudança do usuário
        own = {k: id(v) if k == "info" else plain(v) for k, v in s.items()
               if not (k == "margin" and self._auto) and not (k in ("heights", "level") and not self._own_heights)}
        return dict(data=s, values=val, design=(tuple(own.items()), tuple(val[0])), finish=tuple(val[1]))

    def _note(self):
        """Algo mudou: entra no histórico assim que parar de mudar (arrastar um controle é uma mudança só)."""
        if self.mesh is not None and hasattr(self, "_note_timer"):
            self._note_timer.start()
            self._arrows()

    def _commit(self):
        self._note_timer.stop()
        if self.mesh is None:
            return
        if self._busy or self._drag is not None:
            self._note_timer.start()
            return
        s = self._state()
        last = self._hist[self._pos] if self._hist else None
        if last and (s["design"], s["finish"]) == (last["design"], last["finish"]):
            self._hist[self._pos] = s
        else:
            del self._hist[self._pos + 1:]
            self._hist.append(s)
            del self._hist[:-100]
            self._pos = len(self._hist) - 1
        self._arrows()

    def _sync(self):
        """O programa ajustou as alturas: faz parte da última mudança, não é outra."""
        if self._hist and not self._note_timer.isActive():
            self._hist[self._pos] = self._state()

    def _target(self, d):
        """O que `travel(d)` faz agora: "sculpt", o índice no histórico ou None."""
        strokes = self._undo if d < 0 else self._redo
        if self.step == S_MODEL:
            return "sculpt" if strokes else None
        k = self._pos + d
        if d < 0 and self._note_timer.isActive():  # a mudança que ainda não entrou no histórico é a primeira a sair
            k = self._pos
        if 0 <= k < len(self._hist) and (self.step != S_RESULT or self._hist[k]["design"] == self._state()["design"]):
            return k
        return "sculpt" if self.step == S_RESULT and d < 0 and strokes else None

    def _arrows(self):
        for b, d in ((self.btn_back, -1), (self.btn_fwd, 1)):
            b.setEnabled(self.mesh is not None and not self._busy and self._target(d) is not None)

    def travel(self, d):
        """Ctrl+Z (-1) e Ctrl+Y (+1): pinceladas na etapa de modelar; nas outras, medidas, implantes, eixo e margem."""
        if self._busy or self.mesh is None or self._drag is not None or self._stroke is not None:
            return
        if self._note_timer.isActive():
            self._commit()
        k = self._target(d)
        if k == "sculpt":
            if self.step != S_MODEL:
                self._go(S_MODEL)
            self.undo() if d < 0 else self.redo()
        elif k is not None:
            self._restore(k)

    def _restore(self, k):
        now, s = self._state(), self._hist[k]
        self._pos = k
        self._restoring = True
        try:
            for key, v in s["data"].items():
                setattr(self, key, v if key == "info" else deepcopy(v))
            for part, vals in zip(self._fields(), s["values"]):
                for w, v in zip(part, vals):
                    w.setValue(v) if isinstance(w, QDoubleSpinBox) else w.setChecked(v)
        finally:
            self._restoring = False
        self._adding = False
        if now["design"] != s["design"]:
            self._stale()
        elif now["finish"][0] != s["finish"][0]:
            self._adapt()
        elif now["finish"] != s["finish"]:
            self._finish_later()
        self._note_timer.stop()
        if self.step == S_IMPLANTS and self.teeth:
            self._go(S_FILE)
        elif self.step > S_MARGIN and not self._closed:
            self._go(S_MARGIN)
        elif self.step == S_MARGIN and self._auto and len(self.margin) < 4:
            self.auto_margin()
        elif self.step == S_RESULT and self.result is None:
            self._go(S_MODEL)
        self._update()
        self._draw()

    def _refreshed(self, m):
        self.model["walls"] = m["walls"]
        self._update()
        self._draw()

    def offset(self):
        d = self.sp_offset.value()
        if self._busy or self.model is None or abs(d) < 1e-6:
            return
        self._work(_offset, *self._args(), d, done=self._reshaped)

    def _reshaped(self, m):
        self._snapshot()
        m["pros"] = self.model["pros"]
        self._set_model(m)
        self.g_target.button(0).setChecked(True)
        self._update()
        self._draw()

    def thicken(self):
        if self._busy or self.model is None:
            return
        self._work(_thicken, *self._args(), self.sp_wall.value() + self.sp_cement.value(), done=self._thickened)

    def _thickened(self, r):
        mm, m = r
        if mm < 0.02:
            self.lb_model.setText(t("implantbar.thick.none"))
            return
        self._snapshot()
        self.mesh = m["pros"].mesh()
        m["bar"] = self.model["bar"]
        self._set_model(m)
        self.lb_model.setText(t("implantbar.thick.done", d=num(mm, 2)))
        self.g_target.button(1).setChecked(True)
        self._show_mesh()
        self._update()
        self._draw()

    def separate(self):
        if self._busy or self.model is None:
            return
        mesh, ins, imps, shape, margin = self._args()
        self._work(_cut, mesh, ins, imps, margin, self.settings(), shape,
                   self.rb_pass.isChecked() and self.ck_adapt.isChecked(), done=self._cut_done)

    def _colors(self, V, idx):
        """Cor de cada vértice: a da peça, indo ao vermelho onde falta parede."""
        wall = self.sp_wall.value() + self.sp_cement.value()
        w = self.model["walls"]
        if self._which == "bar":
            lack, base = w.lack_bar(V, wall), C_BAR
        else:
            lack, base = w.lack_outside(V, idx, wall), C_PROSTHESIS
        base = np.array([int(base[k:k + 2], 16) for k in (1, 3, 5)], float)
        k = np.clip((lack - 0.05) / 0.2, 0, 1)[:, None]
        return (base * (1 - k) + RED * k).astype(np.uint8)

    def _probe(self, xy):
        """(ponto, face) da peça esculpida embaixo do mouse. A busca é feita na forma do começo da pincelada e corrigida
        pela de agora: não se refaz a árvore das faces a cada pincelada."""
        b = self.model[self._which]
        if self._loc is None or self._loc[0] is not b or self._loc[1] is not b.V:
            import pyvista as pv
            from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
            pd = pv.PolyData(b.V.copy(), np.column_stack([np.full(len(b.F), 3), b.F]).ravel())
            loc = vtkStaticCellLocator(); loc.SetDataSet(pd); loc.BuildLocator()
            self._loc = b, b.V, loc, pd
        from vtkmodules.vtkCommonCore import mutable, reference
        a, d = self._ray(xy)
        t_, x, pc, sub, cell = mutable(0.0), [0.0] * 3, [0.0] * 3, reference(0), reference(0)
        if not self._loc[2].IntersectWithLine(a, a + d * 5e3, 1e-6, t_, x, pc, sub, cell):
            return None
        face = int(cell)
        u, w = pc[0], pc[1]
        return np.array([1 - u - w, u, w]) @ b.V[b.F[face]], face

    def _paint(self, xy, phase, swap=False) -> bool:
        """Pincel: aperta (começa) e arrasta. Devolve False se o clique caiu fora da peça (a vista gira)."""
        b = self.model[self._which]
        tool = BRUSHES[self.g_tool.checkedId()][0]
        r = self.sp_size.value() / 2
        if phase == "move" and tool == "pull":
            st = self._stroke
            a, d = self._ray(xy)
            n = self._view_dir()
            move = a + d * (((st["last"] - a) @ n) / (d @ n)) - st["last"]  # anda no plano da tela
            b.pull(st["idx"], st["w"], st["start"], move)
            self._touch(b, st["idx"])
            self._ring_at(b, st["last"] + move, st["face"])
            self.plotter.render()
            return True
        if phase == "press":
            hit = self._probe(xy)
            if hit is None:
                return False
            self._snapshot()
            self._stroke = dict(last=hit[0], swap=swap, xy=xy, face=hit[1])
            if tool == "pull":
                idx, w = b.region(hit[1], hit[0], r)
                self._stroke.update(idx=idx, w=w, start=b.V[idx].copy())
                return True
            spots = [hit]
        else:  # o mouse pula vários pixels por quadro: a pincelada preenche o caminho
            st = self._stroke
            hit = self._probe(xy)
            if hit is None:
                return True
            n = int(np.clip(np.linalg.norm(hit[0] - st["last"]) / (r * 0.3), 0, 4))
            if n == 0:
                self._ring_at(b, *hit)
                self.plotter.render()
                return True
            way = [np.add(st["xy"], np.subtract(xy, st["xy"]) * k / n) for k in range(1, n)]
            spots = [q for q in map(self._probe, way) if q is not None] + [hit]
            st.update(last=hit[0], xy=xy, face=hit[1])
        if self._stroke["swap"]:
            tool = {"add": "remove", "remove": "add"}.get(tool, tool)
        force = self.sp_force.value() / 100
        done = []
        for p, face in spots:
            idx, w = b.region(face, p, r)
            if tool == "smooth":
                b.smooth(idx, w, force)
            elif tool in ("level", "fill"):
                b.level(idx, w, force * 0.5, fill=tool == "fill")
            else:
                b.push(idx, w, (0.2 if tool == "add" else -0.2) * force)
            done.append(idx)
        self._touch(b, done[0] if len(done) == 1 else np.unique(np.concatenate(done)))
        face = spots[-1][1]
        self._ring_at(b, b.V[b.F[face]].mean(0) if phase == "press" else spots[-1][0], face)
        self.plotter.render()
        return True

    # círculo do pincel: desliza na peça e mostra onde ele atua
    _loc = _ring = _ring_xy = None
    _painted = 0.0
    _unpainted: list = []

    def _ring_at(self, b, p, face):
        """Põe o círculo na superfície em volta de `p`: o de fora é o tamanho; o de dentro, a intensidade."""
        r = self.sp_size.value() / 2
        near = b.F[face]
        n = np.cross(b.V[near[1]] - b.V[near[0]], b.V[near[2]] - b.V[near[0]])
        idx = b.near(p, min(max(r * 0.6, 0.4), 1.0))
        if len(idx):  # a normal da região, para o círculo não tremer de uma face para a outra
            m = b.normals(idx)
            n = m[m @ n > 0].sum(0) if (m @ n > 0).any() else n
        n = n / max(np.linalg.norm(n), 1e-12)
        u = np.cross(n, np.eye(3)[np.argmin(np.abs(n))]); u /= np.linalg.norm(u)
        w = np.cross(n, u)
        k = RING @ np.vstack([u, w])
        inner = 0.12 + 0.6 * self.sp_force.value() / 100
        loc = self._loc[2]
        from vtkmodules.vtkCommonCore import mutable, reference
        t_, x, pc, sub = mutable(0.0), [0.0] * 3, [0.0] * 3, reference(0)
        m = len(k)
        pts = np.empty((m + m // 2, 3), np.float32)
        for i, q in enumerate(np.vstack([p + k * r, p + k[::2] * (r * inner)])):
            up = n * (r + 0.5)
            pts[i] = x if loc.IntersectWithLine(q + up, q - up, 1e-6, t_, x, pc, sub) else q
        pts += (n * 0.06).astype(np.float32)
        if self._ring is None or "ring" not in self._actors:
            import pyvista as pv
            j = m // 2
            pd = pv.PolyData(pts, lines=np.r_[m + 1, np.arange(m), 0, j + 1, np.arange(j) + m, m])
            self._add("ring", pd, color="#ffffff", line_width=2.5, lighting=False)
            a = self._actors["ring"]
            a.PickableOff()
            a.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
            a.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(-4, -4)  # por cima da peça, sem piscar
            self._ring = a.GetMapper().GetInput()
        else:
            from vtkmodules.util.numpy_support import vtk_to_numpy
            d = self._ring.GetPoints().GetData()
            vtk_to_numpy(d)[:] = pts
            d.Modified(); self._ring.GetPoints().Modified(); self._ring.Modified()
        self._actors["ring"].SetVisibility(True)

    def _ring_hide(self):
        a = self._actors.get("ring")
        if a is not None and a.GetVisibility():
            a.SetVisibility(False)
            self.plotter.render()

    def _ring_show(self):
        """Desenha o círculo onde o mouse está, com o tamanho e a intensidade de agora."""
        if self._ring_xy is None or self.step != S_MODEL or self._busy or self.model is None or "sculpt" not in self._actors:
            return
        hit = self._probe(self._ring_xy)
        if hit is None:
            self._ring_hide()
            return
        self._ring_at(self.model[self._which], *hit)
        self.plotter.render()

    def _brush_now(self):
        """O mouse manda mais posições do que a tela mostra: vale a última."""
        if self._ring_xy is None or self._busy or self.step != S_MODEL:
            return
        if self._stroke is not None:
            self._paint(self._ring_xy, "move")
        else:
            self._ring_show()

    def _brush_wheel(self, ev) -> bool:
        """Shift + rodinha: tamanho; Ctrl + rodinha: intensidade."""
        mods = ev.modifiers()
        sp = self.sp_size if mods & Qt.ShiftModifier else self.sp_force if mods & Qt.ControlModifier else None
        if sp is None:
            return False
        d = ev.angleDelta()
        k = (d.y() or d.x()) / 120
        self._ring_xy = self._xy(ev)
        sp.setValue(sp.value() + sp.singleStep() * k)
        self.hint.setText(t("implantbar.b.now", s=num(self.sp_size.value(), 1), f=int(self.sp_force.value())))
        self._hint_back.start()
        return True

    def _touch(self, b, idx):
        """Leva à tela só o que a pincelada mexeu."""
        pd = self._sculpt_pd
        pts, rgb, normals = self._sculpt_np
        pts[idx], normals[idx] = b.V[idx], b.normals(idx)
        # medir a parede é o que mais demora: no arrasto as cores vêm logo atrás da forma, cinco vezes por segundo
        self._unpainted.append(idx)
        if self._stroke is None or perf_counter() - self._painted > 0.2:
            every = np.unique(np.concatenate(self._unpainted))
            rgb[every] = self._colors(b.V[every], every)
            self._unpainted, self._painted = [], perf_counter()
        pd.GetPoints().GetData().Modified(); pd.GetPoints().Modified()
        for name in ("rgb", "Normals"):
            pd.GetPointData().GetAbstractArray(name).Modified()
        pd.Modified()

    def _stroke_end(self):
        self._stroke = self.result = self._loc = None  # a árvore das faces é da forma de antes
        if self._unpainted:
            self._touch(self.model[self._which], np.unique(np.concatenate(self._unpainted)))
            self.plotter.render()
        if self._which == "pros":
            self.mesh = self.model["pros"].mesh()
            self._mesh_old = True  # ela está escondida: a tela a refaz quando for aparecer
        self._moved.add(self._which)
        self._update()

    def _cut_done(self, r):
        self.result, self._added, self._ret = r
        self._bar = None
        self._pending = self.g_ret.checkedId() > 0
        self._show_result()
        for w in (self.ck_bar, self.ck_top, self.ck_glass):
            w.blockSignals(True); w.setChecked(True); w.blockSignals(False)
        self.sl.blockSignals(True); self.sl.setValue(0); self.sl.blockSignals(False)
        self._go(S_RESULT)

    def _show_result(self):
        r = self.result
        lines = [f"<b>{t('implantbar.done')}</b>"]
        if r.retention <= 0.05:
            lines.append(t("implantbar.res.free"))
        if np.isfinite(r.bar_thickness):
            lines.append(t("implantbar.res.bar", d=num(r.bar_thickness, 2)))
        if np.isfinite(r.coping):
            lines.append(t("implantbar.res.coping", d=num(r.coping, 2)))
        if np.isfinite(r.thickness):
            lines.append(t("implantbar.res.wall", d=num(r.thickness, 2)))
        if np.isfinite(r.implant_thickness):
            lines.append(t("implantbar.res.wall_implant", d=num(r.implant_thickness, 2)))
        if self._added:
            lines.append(t("implantbar.thick.done", d=num(self._added, 2)))
        lines += [f"<br><span style='color:#e0a030'>{t(w)}</span>" for w in r.warnings]
        self.lb_result.setText("<br>".join(lines))

    def _finish_later(self, *_a):
        """Retenção ou cimento mudou: a barra na tela acompanha na hora; o corte exato fica para a exportação."""
        kind = self.g_ret.checkedId()
        self.w_ret.setVisible(kind > 0); self.w_dot.setVisible(kind == 2)
        if self._restoring:
            return
        self._note()
        if self.result is not None:
            self._pending = True
            self._timer.start()

    def _preview(self):
        """A barra com a retenção escolhida, sem refazer o corte."""
        if self.result is None or self._ret is None or self.step != S_RESULT:
            return
        import pyvista as pv
        self._bar = self._ret.bar(self.settings()) if self.g_ret.checkedId() > 0 else None
        if "bar" not in self._actors:
            self._draw()
            return
        self._show_bar(pv)
        self._result_view()
        if self.sec.value():
            self._section()
        if self.rb_dots.isChecked():  # parou de mexer: entra a malha soldada, a mesma que vai para o STL
            self._weld.start()

    def _weld_now(self):
        import pyvista as pv
        if self.step != S_RESULT or self._busy or self.result is None or not self._pending or not self.rb_dots.isChecked():
            return
        self._bar = self._ret.solid(self.settings())
        self._show_bar(pv)
        self.plotter.render()

    def _show_bar(self, pv):
        pd = self._bar
        if pd is None:
            pd = pv.wrap(self.result.bar).compute_normals(cell_normals=False, split_vertices=True, feature_angle=40,
                                                          consistent_normals=False, auto_orient_normals=False)
        # o fundo da retenção mais escuro, como a luz faz de verdade: sem isso ela parece só um risco
        shade = np.ones(pd.n_points)
        if "deep" in pd.point_data:
            shade -= 0.55 * np.clip(np.asarray(pd.point_data["deep"]) / 0.2, 0, 1) ** 0.8
        pd.point_data["rgb"] = (np.array(_rgb(C_BAR)) * 255 * shade[:, None]).astype(np.uint8)
        pd.set_active_scalars("rgb")
        a = self._actors.get("bar")
        if a is not None:
            a.GetMapper().SetInputData(pd)
        else:
            self._add("bar", pd, scalars="rgb", rgb=True, smooth_shading=True)

    def _refinished(self, r):
        self.result, self._bar, self._pending = r, None, False
        self._show_result()
        self._draw()

    def export(self):
        if self.result is None or self._busy:
            return
        if self._pending:  # as peças exatas, com a retenção e o cimento de agora
            def done(r):
                self._refinished(r)
                self.export()
            self._work(_refinish, self.result, self.settings(), done=done)
            return
        folder = QFileDialog.getExistingDirectory(self, t("implantbar.export"), str(Path(self.path).parent))
        if not folder:
            return
        from ..implantbar import finish_lines
        stem = Path(self.path).stem
        items = [(m, str(Path(folder) / f"{stem} - {t(k)}.stl")) for m, k in
                 ((self.result.bar, "implantbar.bar"), (self.result.top, "implantbar.top"))]
        extra = None
        if self.ck_info.isChecked():
            extra = (str(Path(folder) / f"{stem} - {t('implantbar.bar')}.constructionInfo"), deepcopy(self.implants), self.ins,
                     self.info, (t("implantbar.bar"), t("implantbar.top")), list(finish_lines(self.mesh)))
        exist = [Path(p).name for p in [p for _m, p in items] + ([extra[0]] if extra else []) if Path(p).exists()]
        if exist and QMessageBox.question(self, t("implantbar.export"),
                                          t("implantbar.overwrite", f=", ".join(exist))) != QMessageBox.Yes:
            return
        self._work(_export, items, extra, done=self._saved)

    def _saved(self, paths):
        self.hint.setText(t("implantbar.exported", f="  ·  ".join(Path(p).name for p in paths)))

    # ---------- 3D ----------
    def _drop_actor(self, key):
        if key in self._actors:
            self.plotter.remove_actor(self._actors.pop(key), render=False)

    def _add(self, key, mesh, **kw):
        a = self._actors.get(key) if self._light else None  # arrastando: troca só a forma do que já está na tela
        if isinstance(mesh, tuple):  # (pontos, faces)
            pd = a.GetMapper().GetInput() if a is not None else None
            if pd is not None and pd.GetNumberOfPoints() == len(mesh[0]):
                from vtkmodules.util.numpy_support import vtk_to_numpy
                vtk_to_numpy(pd.GetPoints().GetData())[:] = mesh[0]
                pd.GetPoints().GetData().Modified(); pd.GetPoints().Modified(); pd.Modified()
                a.GetProperty().SetColor(*_rgb(kw["color"]))
                return
            import pyvista as pv
            mesh = pv.PolyData(*mesh)
        if a is not None:
            a.GetMapper().SetInputData(mesh)
            if "color" in kw:
                a.GetProperty().SetColor(*_rgb(kw["color"]))
            return
        self._actors[key] = self.plotter.add_mesh(mesh, name=key, reset_camera=False, render=False, **kw)

    _mesh_old = False
    _near_mesh = None  # (prótese, árvore dos vértices dela)

    def _show_mesh(self):
        import pyvista as pv
        self._mesh_old = False
        # cópias simples: a trimesh confere a malha inteira a cada consulta, caro demais durante um arrasto
        self._V, self._F = np.array(self.mesh.vertices, float), np.asarray(self.mesh.faces).view(np.ndarray)
        self._skin = self._V + np.asarray(self.mesh.vertex_normals) * 0.04
        self._mid = (self._V.min(0) + self._V.max(0)) / 2
        self._dirs = None
        self._actors["mesh"] = self.plotter.add_mesh(pv.wrap(self.mesh), color=C_PROSTHESIS, smooth_shading=True,
                                                     split_sharp_edges=True, name="mesh", reset_camera=False,
                                                     render=False)

    def _draw_model(self):
        """A peça que está sendo esculpida, com as cores da parede; esculpindo a barra, a prótese fica transparente."""
        import pyvista as pv
        if self._moved - {self._which}:  # as cores de uma peça medem até a outra
            self._moved = set()
            self._work(_model, *self._args(), done=self._refreshed)
            return
        b = self.model[self._which]
        every = np.arange(len(b.V))
        pd = pv.PolyData(b.V.astype(np.float32), np.column_stack([np.full(len(b.F), 3), b.F]).ravel())  # float32: sobe à placa sem converter
        pd.point_data["rgb"] = self._colors(b.V, every)
        pd.point_data["Normals"] = b.normals(every).astype(np.float32)
        pd.GetPointData().SetActiveNormals("Normals")
        self._sculpt_pd = pd
        self._add("sculpt", pd, scalars="rgb", rgb=True, smooth_shading=True)
        self._sculpt_pd = self._actors["sculpt"].mapper.dataset  # o que está na tela
        from vtkmodules.util.numpy_support import vtk_to_numpy
        q = self._sculpt_pd
        self._sculpt_np = [vtk_to_numpy(x) for x in (q.GetPoints().GetData(), q.GetPointData().GetAbstractArray("rgb"),
                                                     q.GetPointData().GetAbstractArray("Normals"))]
        self._loc, self._unpainted = None, []
        b.prepare()
        self._actors["mesh"].SetVisibility(self._which == "bar")
        self._actors["mesh"].prop.opacity = 0.18
        self._draw_margin()

    _light = False  # durante um arrasto (`_add`)
    _dirs = _near = _mean = None

    def _drag_now(self):
        self._drag_timer.stop()
        if isinstance(self._drag, str) and not self._busy:
            self._move_end(self._drag, self._drag_xy)
            self._drag_draw()

    def _drag_draw(self):
        """Só o que o arrasto muda, uma vez por atualização da tela."""
        self._light = True
        try:
            self._draw_ends()
            if self.step == S_IMPLANTS:
                self._draw_cone(self.lst.currentRow())
            elif self.step == S_AXIS:
                self._draw_axes()
        finally:
            self._light = False
        if self.sec.value():
            self._section()
        else:
            self.plotter.render()

    # pontas de arrastar: seta do eixo de inserção; cone selecionado (topo inclina, pé move)
    _low = None

    def _center(self):
        return self._mid

    def _ends(self):
        """[(nome, começo da haste, ponta, cor, tamanho)] da etapa; com a vista cortada, nenhuma: o corte fica limpo."""
        if self.sec.value() and self.step == S_BAR:
            return []
        if self.step in (S_AXIS, S_BAR):
            c = self._center()
            out = [("axis", c, c + self.ins * ARROW, C_LINE, 1.4)]
            if self.step == S_BAR:  # altura em cada ponto da barra
                h = self.sp_height.value()
                out += [(f"st{i}", p, p + self.ins * (h + m + 1.5), C_SEL, 0.7) for i, (p, m) in enumerate(self._spots)]
            return out
        if self.step == S_IMPLANTS and 0 <= self.lst.currentRow() < len(self.implants):
            im = self.implants[self.lst.currentRow()]
            side = self._side(im)
            top = im.base + im.axis * im.height
            low = im.base - im.axis * self._below(im)
            return [("tip", im.base, im.base + im.axis * (im.height + 6), C_SEL, 0.8),
                    ("foot", im.base, low - im.axis * 2.5, C_SEL, 0.8),
                    ("rb", low, low + side * im.base_radius, "white", 0.55),
                    ("rt", top, top + side * im.top_radius, "white", 0.55),
                    ("hh", top, top - side * im.top_radius, C_LINE, 0.55)]
        return []

    def _below(self, im) -> float:
        """Até onde a proteção aparece abaixo da base: passa 2,5 mm do ponto mais baixo da peça ali."""
        if self._drag is not None and self._low is not None:  # firme enquanto se arrasta
            return self._low
        q = self._V - im.base
        s = q @ im.axis
        near = (np.linalg.norm(q - s[:, None] * im.axis, axis=1) < im.base_radius + 0.5) & (s < 2) & (s > -8)
        self._low = float(np.clip(-s[near].min(), 0, 6)) + 2.5 if near.any() else 4.0
        return self._low

    def _guarded(self, im) -> np.ndarray:
        """Faces da prótese dentro da proteção do implante."""
        F, V = self._F, self._V
        if self._drag is not None:  # arrastando: só as faces ali perto, separadas uma vez
            size = np.array([*im.base / 2, *im.axis * 8, im.height / 2, max(im.base_radius, im.top_radius)])
            if self._near is None or np.abs(self._near[0] - size).max() > 1 or self._near[1] is not F:
                q = V - im.base
                s = q @ im.axis
                far = max(im.base_radius, im.top_radius) + 3.5 + im.height * 0.25  # folga até a próxima separação
                ok = ((q * q).sum(1) - s * s < far * far) & (s > -11) & (s < im.height + 5)
                self._near = size, F, *np.unique(F[ok[F].all(1)], return_inverse=True)
            idx, f = self._near[2:]
        else:
            self._near, idx, f = None, None, F
        q = (V if idx is None else V[idx]) - im.base
        s = q @ im.axis
        r = np.linalg.norm(q - s[:, None] * im.axis, axis=1)
        k = (im.top_radius - im.base_radius) / max(im.height, 0.5)
        ok = (r < im.base_radius + k * np.clip(s, 0, im.height)) & (s < im.height) & (s > -8)
        f = f.reshape(-1, 3)
        f = f[ok[f].all(1)]
        return f if idx is None else idx[f]

    def _side(self, im):
        d = self._tilt_dirs()[0]
        d = d - (d @ im.axis) * im.axis
        return d / np.linalg.norm(d)

    @staticmethod
    def _along(o, u, a, d) -> float:
        """Posição na reta o + s·u mais perto do raio do mouse a + t·d."""
        b, w = u @ d, a - o
        return float((w @ u - b * (w @ d)) / max(1 - b * b, 1e-6))

    def _near_end(self, xy):
        """Ponta de arrastar embaixo do mouse; com duas no mesmo lugar da tela, a que está na frente."""
        ren = self.plotter.renderer
        found = []
        for name, _o, p, *_x in self._ends():
            ren.SetWorldPoint(*p, 1.0); ren.WorldToDisplay()
            x, y, z = ren.GetDisplayPoint()
            away = math.hypot(x - xy[0], y - xy[1]) / self.plotter.interactor.devicePixelRatioF()
            if away < 18:
                found.append((away > 8, z, name))
        return min(found)[2] if found else None

    def _move_end(self, name, xy):
        a, d = self._ray(xy)
        if name.startswith("st"):
            p, _m = self._spots[int(name[2:])]
            h = self.sp_height.value()
            self._own_heights = True
            self._spots[int(name[2:])][1] = float(np.clip(self._along(p, self.ins, a, d) - 1.5, 0.5, 15) - h)
            self._live_request()
            return
        im = self.implants[self.lst.currentRow()] if name != "axis" else None
        if name in ("rb", "rt", "hh"):
            side, top = self._side(im), im.base + im.axis * im.height
            if name == "rb":
                im.base_radius = round(float(np.clip(self._along(im.base - im.axis * self._below(im), side, a, d), 1, 6)), 2)
            elif name == "rt":
                im.top_radius = round(float(np.clip(self._along(top, side, a, d), 0.8, 6)), 2)
            else:
                im.height = round(float(np.clip(im.height + self._along(top - side * im.top_radius, im.axis, a, d), 1, 20)), 2)
            self._show_implant()
            return
        if name == "foot":  # o pé anda no plano da conexão
            k = d @ im.axis
            if abs(k) > 0.2:
                foot = im.base - im.axis * (self._below(im) + 2.5)
                im.base = im.base + a + d * (((foot - a) @ im.axis) / k) - foot
            return
        o, r, now = (im.base, im.height + 6, im.axis) if im is not None else (self._center(), ARROW, self.ins)
        q = a + d * ((o - a) @ d) - o  # ponto do raio mais perto do centro, levado à esfera da ponta
        k = np.linalg.norm(q)
        if k < r:
            q = q + d * math.copysign(math.sqrt(r * r - k * k), now @ d)
        new = q / np.linalg.norm(q)
        if new @ self.axis < math.cos(math.radians(MAX_TILT)):
            return
        if im is not None:
            im.axis = new
            self._show_implant()
        else:
            self.insertion = new
            self._live_request()

    def _ray(self, xy):
        ren = self.plotter.renderer
        p = []
        for z in (0.0, 1.0):
            ren.SetDisplayPoint(*xy, z); ren.DisplayToWorld()
            w = np.array(ren.GetWorldPoint())
            p.append(w[:3] / w[3])
        return p[0], (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])

    def _section_plane(self):
        """(origem, normal) do corte atravessado na peça: planos em leque, pelo centro do arco da margem."""
        k = self.sec.value() / 100
        if not k or self.mesh is None:
            return None
        from ..implantbar import frame
        R = frame(self.ins)
        pts = (self.margin if len(self.margin) >= 4 else self.mesh.vertices[::50]) @ R.T
        x, y = pts[:, 0], pts[:, 1]
        c = np.linalg.lstsq(np.column_stack([2 * x, 2 * y, np.ones(len(x))]), x * x + y * y, rcond=None)[0][:2]
        mid = np.array([x.mean(), y.mean()])
        r = mid - c
        n = np.linalg.norm(r)
        if n < 3:  # margem redonda: sem arco, corta reto
            r, n = np.array([0, 60.0]), 60.0
            c = mid - r
        r = r / n
        q = np.column_stack([x, y]) - c
        ang = np.arctan2(q @ [-r[1], r[0]], q @ r)
        a = ang.min() + k * np.ptp(ang)
        u = math.cos(a) * r + math.sin(a) * np.array([-r[1], r[0]])
        normal = np.array([-u[1], u[0], 0.0]) @ R
        return np.array([*(c + u * n), pts[:, 2].mean()]) @ R, normal

    def _section(self, *_a):
        """Corte da vista: 0 desliga. A linha do corte mostra quanto a barra entra na prótese."""
        import pyvista as pv
        from vtkmodules.vtkCommonDataModel import vtkPlane
        for k in ("cut_mesh", "cut_bar"):
            self._drop_actor(k)
        cut = self._section_plane()
        plane = None
        if cut is not None:
            plane = vtkPlane(); plane.SetOrigin(*cut[0]); plane.SetNormal(*cut[1])
        for key, a in self._actors.items():
            m = a.GetMapper()
            m.RemoveAllClippingPlanes()
            if plane is not None and key in ("mesh", "bar", "top", "sculpt", "live"):
                m.AddClippingPlane(plane)
            if self.step == S_BAR and (key in ("line", "pts", "axis", "axis_rod") or key.startswith("st")):
                a.SetVisibility(plane is None)
        if cut is not None:
            res = self.step == S_RESULT and self.result is not None
            inner = (self._bar if self._bar is not None else self.result.bar) if res else self._live_pd if self.step == S_BAR else \
                self.model["bar"].mesh() if self.step == S_MODEL and self.model else None
            for key, m, color in (("cut_mesh", self.result.top if res else self.mesh, "white"), ("cut_bar", inner, C_SEL)):
                if m is None:
                    continue
                line = pv.wrap(m).slice(normal=cut[1], origin=cut[0])
                if line.n_points:
                    self._add(key, line, color=color, line_width=3, lighting=False)
                    if key == "cut_mesh" and res:
                        self._actors[key].SetPosition(*(self.ins * self.sl.value() / 100 * 15.0))
        self.plotter.render()

    def _cut_bar(self):
        """Só a linha da barra no corte, durante um arrasto."""
        o, n = self._section_plane()
        line = self._live_pd.slice(normal=n, origin=o)
        if line.n_points:
            self._add("cut_bar", line, color=C_SEL, line_width=3, lighting=False)

    def _face_section(self):
        """Olha o corte de frente."""
        if self.mesh is None:
            return
        if not self.sec.value():
            self.sec.setValue(50)
        o, n = self._section_plane()
        pl = self.plotter
        pl.camera_position = [tuple(o - n * 60), tuple(o), tuple(self.ins)]
        pl.reset_camera(bounds=[o[0] - 9, o[0] + 9, o[1] - 9, o[1] + 9, o[2] - 9, o[2] + 9])
        pl.camera.zoom(1.3)
        pl.renderer.ResetCameraClippingRange()
        pl.render()

    def _draw(self):
        """Redesenha o que muda: cones, margem e peças. A prótese fica (só troca a opacidade)."""
        import pyvista as pv
        if self.mesh is None:
            return
        from .. import implantbar
        if self._mesh_old and not (self.step == S_MODEL and self._which == "pros"):
            self._show_mesh()
        for k in [k for k in self._actors if k != "mesh"]:
            self._drop_actor(k)
        res = self.step == S_RESULT and self.result is not None
        self._actors["mesh"].SetVisibility(not res)
        self._actors["mesh"].prop.opacity = \
            {S_IMPLANTS: 0.55, S_AXIS: 0.55, S_BAR: 0.3}.get(self.step, 1.0)
        if res:
            if self.g_ret.checkedId() > 0 and self._bar is None:
                st = self.settings()
                self._bar = self._ret.solid(st) if st.dots else self._ret.bar(st)
            self._show_bar(pv)
            self._add("top", pv.wrap(self.result.top), color=C_TOP, smooth_shading=True, split_sharp_edges=True)
            self._result_view()
            self._section()
            return
        if self.step == S_MODEL and self.model is not None:
            self._draw_model()
            self._section()
            return
        if self.teeth and self.step in (S_FILE, S_AXIS, S_MARGIN):  # término de cada preparo
            for i, line in enumerate(implantbar.finish_lines(self.mesh)):
                self._add(f"fin{i}", pv.lines_from_points(line, close=True).tube(radius=0.08), color=C_CONE)
        if self.step == S_BAR:
            self._draw_live()
        self._draw_ends()
        if self.step == S_AXIS:
            self._draw_axes()
        if self.step == S_IMPLANTS:
            for i in range(len(self.implants)):
                self._draw_cone(i)
        if self.step == S_MARGIN:  # a margem não deve passar por cima deles
            for i in range(len(self.implants)):
                self._draw_cone(i, C_LINE)
        if self.step in (S_MARGIN, S_BAR):
            self._draw_margin()
        self._section()

    def _draw_ends(self):
        for name, o, p, color, size in self._ends():
            self._add(name + "_rod", _tube([o, p], 0.18 * size), color=color)
            self._add(name, _ball(p, 0.75 * size), color=color)

    def _draw_axes(self):
        from .. import implantbar
        for i, im in enumerate(self.implants):
            self._add(f"ax{i}", _tube([im.base, im.base + im.axis * 18], 0.15),
                      color=C_BLOCK if implantbar.blocked(im, self.ins) >= 0.5 else C_CONE)

    def _draw_cone(self, i, color=None):
        """Cone de proteção de um implante, com os contornos e a área da peça que ele protege."""
        import pyvista as pv
        from .. import implantbar
        a = np.linspace(0, 2 * np.pi, 49)
        ring = np.column_stack([np.cos(a), np.sin(a), 0 * a])
        n = len(a)
        quads = np.array([[4, j * n + k, j * n + k + 1, (j + 1) * n + k + 1, (j + 1) * n + k]
                          for j in range(2) for k in range(n - 1)]).ravel()
        im = self.implants[i]
        R = implantbar.frame(im.axis)
        color = color or (C_SEL if i == self.lst.currentRow() else C_CONE)
        low = im.base - im.axis * self._below(im)
        pts = np.vstack([low + (ring * im.base_radius) @ R, im.base + (ring * im.base_radius) @ R,
                         im.base + im.axis * im.height + (ring * im.top_radius) @ R])
        self._add(f"cone{i}", (pts, quads), opacity=0.35, color=color)
        for name, k in (("low", 0), ("mid", n), ("high", 2 * n)):  # contornos: embaixo, na conexão e no topo
            self._add(f"{name}{i}", _tube(pts[k:k + n], 0.07), color=color)
        f = self._guarded(im)
        if len(f):  # o que da peça fica protegido
            used, f = np.unique(f, return_inverse=True)
            face = pv.PolyData(self._skin[used], np.hstack([np.full((len(f.reshape(-1, 3)), 1), 3), f.reshape(-1, 3)]).ravel())
            self._add(f"guard{i}", face, color=color, opacity=0.45 if self.step == S_MARGIN else 1.0)
        elif not self._light:
            self._drop_actor(f"guard{i}")

    def _draw_margin(self):
        import pyvista as pv
        from .. import implantbar
        self._drop_actor("line"); self._drop_actor("pts")
        if not len(self.margin):
            return
        off = -self.ins * 0.06  # um fio fora da superfície, do lado da gengiva
        if len(self.margin) >= (2 if self._drawing else 3):
            curve = (implantbar.open_curve if self._drawing else implantbar.closed_curve)(self.margin)
            if self._drawing:  # com poucos pontos a curva passaria por dentro da peça: apoia na superfície
                if self._near_mesh is None or self._near_mesh[0] is not self.mesh:
                    from scipy.spatial import cKDTree
                    self._near_mesh = self.mesh, cKDTree(self.mesh.vertices)
                k = self._near_mesh[1].query(curve)[1]
                n = self.mesh.vertex_normals[k]
                curve = curve + np.einsum("ij,ij->i", self.mesh.vertices[k] - curve, n)[:, None] * n
            self._add("line", pv.lines_from_points(curve + off, close=not self._drawing), color=C_LINE, line_width=4)
        self._drop_actor("first")
        if self._drawing and self.step == S_MARGIN:  # onde o duplo clique fecha
            self._add("first", pv.PolyData(self.margin[:1] + off), color=theme.ACCENT, point_size=20,
                      render_points_as_spheres=True)
        if self.step == S_MARGIN:
            self._add("pts", pv.PolyData(self.margin + off), color="white", point_size=12,
                      render_points_as_spheres=True)

    def _result_view(self, *_a):
        if "bar" not in self._actors:
            return
        self._actors["bar"].SetVisibility(self.ck_bar.isChecked())
        self._actors["top"].SetVisibility(self.ck_top.isChecked())
        self._actors["top"].prop.opacity = 0.4 if self.ck_glass.isChecked() else 1.0
        for k in ("top", "cut_mesh"):
            if k in self._actors:
                self._actors[k].SetPosition(*(self.ins * self.sl.value() / 100 * 15.0))
        self.plotter.render()

    def look(self, key):
        if self.mesh is None:
            return
        from .. import implantbar
        ax = self.ins if self.step >= S_MARGIN else self.axis
        R = implantbar.frame(ax)
        flat = (self.mesh.vertices - self.mesh.vertices.mean(0)) @ R.T
        vec = np.linalg.eigh(np.cov(flat[:, :2].T))[1]
        short = np.array([*vec[:, 0], 0]) @ R  # a peça fica deitada na tela
        d, up = {"occlusal": (ax, short), "gum": (-ax, short), "side": (short, ax),
                 "three": (short * 0.75 + ax * 0.66, ax)}[key]
        pl = self.plotter
        c = np.asarray(self.mesh.bounds).mean(0)
        dist = float(np.linalg.norm(self.mesh.extents)) * 2
        pl.camera_position = [tuple(c + d * dist), tuple(c), tuple(up)]
        pl.reset_camera()
        pl.camera.zoom(1.25)
        pl.render()

    # ---------- mouse: clique põe ponto, arrastar um ponto move, botão direito apaga ----------
    def _xy(self, ev):
        w = self.plotter.interactor
        k = w.devicePixelRatioF()
        p = ev.position()
        return p.x() * k, (w.height() - p.y()) * k - 1

    def _pick(self, xy, key="mesh"):
        """Ponto da prótese embaixo do mouse; com `key="sculpt"`, (ponto, face) da peça que está sendo esculpida."""
        from vtkmodules.vtkRenderingCore import vtkCellPicker
        picker = vtkCellPicker()
        picker.SetTolerance(0.0005)
        picker.PickFromListOn()
        picker.AddPickList(self._actors[key])
        if not picker.Pick(*xy, 0, self.plotter.renderer):
            return None
        p = np.array(picker.GetPickPosition())
        return p if key == "mesh" else (p, picker.GetCellId())

    def _near_point(self, xy):
        """Ponto da margem embaixo do mouse, se estiver deste lado da peça."""
        if self.step != S_MARGIN or not len(self.margin):
            return None
        ren = self.plotter.renderer
        best, bi = 12.0 * self.plotter.interactor.devicePixelRatioF(), None
        for i, p in enumerate(self.margin):
            ren.SetWorldPoint(*p, 1.0); ren.WorldToDisplay()
            x, y, _z = ren.GetDisplayPoint()
            d = math.hypot(x - xy[0], y - xy[1])
            if d < best:
                best, bi = d, i
        if bi is not None:
            hit = self._pick(xy)
            if hit is not None and np.linalg.norm(hit - self.margin[bi]) > 3.0:
                return None
        return bi

    def eventFilter(self, obj, ev):
        kind = ev.type()
        if kind == QEvent.ShortcutOverride and obj is not self.plotter.interactor and ev.key() in (Qt.Key_Z, Qt.Key_Y) \
                and ev.modifiers() & Qt.ControlModifier:
            ev.ignore()
            return True
        if obj is not self.plotter.interactor or self.mesh is None or self._busy \
                or kind not in (QEvent.MouseButtonPress, QEvent.MouseMove, QEvent.MouseButtonRelease) \
                and not (self.step == S_MARGIN and kind == QEvent.MouseButtonDblClick) \
                and not (self.step == S_MODEL and kind in (QEvent.Wheel, QEvent.Leave)):
            return super().eventFilter(obj, ev)
        xy = None if kind == QEvent.Leave else self._xy(ev)
        if self.step == S_MODEL and "sculpt" in self._actors:
            if kind == QEvent.Wheel:
                if self._brush_wheel(ev):
                    return True
                self._ring_timer.start(0)  # a vista aproximou: o círculo acompanha
                return super().eventFilter(obj, ev)
            if kind == QEvent.Leave:
                self._ring_xy = None
                self._ring_hide()
                return super().eventFilter(obj, ev)
            if kind == QEvent.MouseButtonPress:
                self._ring_timer.stop()
            if kind == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton \
                    and self._paint(xy, "press", bool(ev.modifiers() & Qt.ControlModifier)):
                return True
            if self._stroke is not None:
                if kind == QEvent.MouseMove:
                    self._ring_xy = xy
                    if not self._ring_timer.isActive():
                        self._ring_timer.start(0)
                elif kind == QEvent.MouseButtonRelease:
                    if self._ring_timer.isActive():
                        self._ring_timer.stop()
                        self._paint(xy, "move")
                    self._stroke_end()
                return True
            if kind == QEvent.MouseMove:
                self._ring_xy = xy
                if ev.buttons() == Qt.NoButton:
                    if not self._ring_timer.isActive():
                        self._ring_timer.start(0)
                else:  # girando a vista
                    self._ring_hide()
            return super().eventFilter(obj, ev)
        if kind == QEvent.MouseButtonDblClick:
            if ev.button() == Qt.LeftButton and self._drawing and self._near_point(xy) == 0 and len(self.margin) >= 4:
                self._press = self._drag = None
                self.close_margin()
                return True
            kind = QEvent.MouseButtonPress  # cliques rápidos seguidos: cada um é um ponto
        if kind == QEvent.MouseButtonPress:
            end = self._near_end(xy) if ev.button() == Qt.LeftButton else None
            if end is not None:
                self._drag = end
                return True
            self._press = (xy, ev.button())
            i = self._near_point(xy) if ev.button() in (Qt.LeftButton, Qt.RightButton) else None
            if i is not None:
                if ev.button() == Qt.RightButton:
                    self._press = None
                    self._edit_margin(np.delete(self.margin, i, axis=0))
                else:
                    self._drag = i
                return True  # a vista não gira
        elif kind == QEvent.MouseMove and isinstance(self._drag, str):
            self._drag_xy = xy  # o mouse manda mais posições do que a tela mostra: vale a última
            if not self._drag_timer.isActive():
                self._drag_timer.start(0)
            return True
        elif kind == QEvent.MouseMove and self._drag is not None:
            p = self._pick(xy)
            if p is not None:
                self.margin[self._drag] = p
                self._draw_margin()
                self.plotter.render()
            return True
        elif kind == QEvent.MouseButtonRelease:
            press, self._press = self._press, None
            if isinstance(self._drag, str):
                if self._drag_timer.isActive():
                    self._drag_now()
                name, self._drag = self._drag, None
                self._stale() if name.startswith("st") else self._changed()
                self._draw()
                return True
            if self._drag is not None:
                self._drag = None
                self._edit_margin(self.margin)
                return True
            if press and press[1] == Qt.LeftButton and math.dist(press[0], xy) < 5 \
                    and self.step in (S_IMPLANTS, S_MARGIN):
                p = self._pick(xy)
                if p is not None:
                    (self._add_implant if self.step == S_IMPLANTS else self._margin_click)(p)
        return super().eventFilter(obj, ev)

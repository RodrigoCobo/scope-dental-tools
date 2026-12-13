"""Trocar scanbody: arrasta a arcada, o programa identifica cada scanbody pela biblioteca e troca por outro
compatível, na profundidade da plataforma do implante. A arcada nunca é movida: a posição global do arquivo
original (a oclusão do scanner) é a mesma no arquivo exportado."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6.QtCore import QSettings, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QMenu, QDialogButtonBox, QFileDialog, QLineEdit, QTreeWidget, QTreeWidgetItem, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QProgressBar, QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)
from pyvistaqt import QtInteractor

from ..colors import fit_colors, fit_gradient_css
from ..meshes import SUPPORTED_MESH_EXTENSIONS, load_mesh
from ..scanbody.detect import Found, find_at, identify, refit
from ..scanbody.library import ScanbodyEntry, compatible_many, default_root, scan_library, usable
from ..scanbody.swap import Swap, apply_swaps, check_swap, make_swap, removal_mask, verify_export
from ..i18n import num, t
from . import theme
from .icons import icon
from .widgets import DropZone, round_button, section_title, start_task

SCAN_COLOR = np.array([226, 220, 208], np.uint8)
NEW_COLOR = np.array([42, 165, 149], np.uint8)
OLD_COLOR = "#e2aa3f"
HEAT_MAX = 0.30  # mm: vermelho
LOOK = dict(specular=0.35, specular_power=25, ambient=0.2, diffuse=0.85, backface_params={"ambient": 0.45, "diffuse": 0.5})
PAGE_DROP, PAGE_LOADING, PAGE_VIEW = range(3)


def _n(x: float, d: int = 2) -> str:
    return num(x, d)


def family_name(e: ScanbodyEntry) -> str:
    if e.group in ("mini-pilar", "mini-pilar-5.0", "micro-pilar"):
        return t("fam." + e.group)
    return e.family or t("fam.unknown")


def progress_text(m: str) -> str:
    """As mensagens da tarefa são chaves ("chave|a|b|c"): traduz no idioma atual."""
    key, *a = m.split("|")
    if key == "loading.compare" and len(a) == 3:
        return t(key, i=a[0], n=a[1], m=a[2])
    return t(key) if key.startswith("loading.") else m


def _poly(mesh, colors) -> pv.PolyData:
    poly = pv.wrap(mesh).compute_normals(split_vertices=False, consistent_normals=False, auto_orient_normals=False)
    poly.point_data["rgb"] = np.asarray(colors, np.uint8) if np.ndim(colors) == 2 else \
        np.tile(np.asarray(colors, np.uint8), (poly.n_points, 1))
    return poly


def pretty(e: ScanbodyEntry) -> str:
    """Nome curto para a lista: fabricante e peça."""
    maker = e.manufacturer.replace("Dental Group", "").strip()
    name = e.name.replace("SCANBODY_", "").replace("S_D-", "").replace("_", " ").strip()
    return f"{maker} — {name}"


def _work(path, root, progress=None):
    """Tarefa em segundo plano: lê a arcada e a biblioteca e identifica os scanbodies."""
    say = progress or (lambda _m: None)
    say("loading.arch")
    scan = load_mesh(path)
    say("loading.lib")
    entries, warns = usable(scan_library(root))
    found = identify(scan, entries, say) if entries else []
    for f in found:
        f.removed = removal_mask(scan, f.entry, f.matrix)  # triângulos do scanbody antigo (para esconder/retirar)
    return {"scan": scan, "entries": entries, "warns": warns, "found": found}


def _add_work(scan, entries, point, up, known, index, progress=None):
    """Tarefa: procura um scanbody em volta do ponto clicado."""
    f = find_at(scan, entries, point, up, known, index)
    if f is not None:
        f.removed = removal_mask(scan, f.entry, f.matrix)
    return {"found": f}


def _refit_work(scan, found, entry, entries, progress=None):
    """Tarefa: reencaixa só este scanbody com o modelo escolhido."""
    try:
        nf = refit(scan, found, entry, entries)
    except ValueError:
        return {"found": None}
    nf.removed = removal_mask(scan, nf.entry, nf.matrix)
    return {"found": nf}


_PREVIEWS: dict = {}


def preview_pixmap(e: ScanbodyEntry, w: int = 340, h: int = 400) -> QPixmap:
    """Imagem 3D do formato do scanbody (a plataforma embaixo, o topo em cima), guardada para não renderizar de novo."""
    key = (str(e.path), e.scale)
    if key not in _PREVIEWS:
        pl = pv.Plotter(off_screen=True, window_size=(w, h))
        pl.set_background(theme.VIEW_BOTTOM, top=theme.VIEW_TOP)
        pl.add_mesh(_poly(e.mesh, SCAN_COLOR), scalars="rgb", rgb=True, smooth_shading=True, **{"specular": 0.3})
        b = np.asarray(e.mesh.bounds)
        ctr = b.mean(0)
        size = float((b[1] - b[0]).max())
        pl.camera_position = [tuple(ctr + np.array([1.0, -1.4, 0.55]) * size * 1.5), tuple(ctr), (0, 0, 1)]
        pl.reset_camera()  # enquadra a peça inteira, qualquer que seja o tamanho
        pl.camera.zoom(0.85)
        img = pl.screenshot(return_img=True)
        pl.close()
        img = np.ascontiguousarray(img[:, :, :3])
        qi = QImage(img.data, img.shape[1], img.shape[0], 3 * img.shape[1], QImage.Format_RGB888).copy()
        _PREVIEWS[key] = QPixmap.fromImage(qi)
    return _PREVIEWS[key]


def show_preview(view, e: ScanbodyEntry | None) -> None:
    """Mostra o scanbody num visualizador 3D pequeno (gira com o mouse)."""
    view.clear()
    view.enable_lightkit()
    if e is not None:
        view.add_mesh(_poly(e.mesh, SCAN_COLOR), scalars="rgb", rgb=True, smooth_shading=True, specular=0.3)
        b = np.asarray(e.mesh.bounds)
        ctr = b.mean(0)
        size = float((b[1] - b[0]).max())
        view.camera_position = [tuple(ctr + np.array([1.0, -1.4, 0.55]) * size * 1.5), tuple(ctr), (0, 0, 1)]
        view.reset_camera()
        view.camera.zoom(0.85)
    view.render()


TREE_QSS = f"""
QTreeWidget {{ background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); border-radius: 10px;
               padding: 6px; outline: 0; font-size: 10pt; }}
QTreeWidget::item {{ padding: 6px 6px; border-radius: 7px; margin: 1px 0; }}
QTreeWidget::item:hover {{ background: rgba(255,255,255,0.06); }}
QTreeWidget::item:selected {{ background: rgba(42,165,149,0.28); color: {theme.TEXT}; }}
"""


def _refit_many(scan, founds, entry, entries, progress=None):
    """Tarefa: o mesmo modelo em vários scanbodies (cada um continua no seu lugar)."""
    pairs = []
    for f in founds:
        try:
            nf = refit(scan, f, entry, entries)
            nf.removed = removal_mask(scan, nf.entry, nf.matrix)
        except ValueError:
            nf = None
        pairs.append((f, nf))
    return {"pairs": pairs}


def _tint(col):
    """Clareia de leve e puxa para a cor de destaque: marca o scanbody selecionado sem esconder o mapa de calor."""
    c = np.asarray(col, float)
    acc = np.array([int(theme.ACCENT_HOVER[i:i + 2], 16) for i in (1, 3, 5)], float)
    if c.max() <= 1.0:
        acc = acc / 255.0
        return np.clip(c * 0.62 + acc * 0.38 + 0.06, 0, 1)
    return np.clip(c * 0.62 + acc * 0.38 + 15, 0, 255).astype(c.dtype)


class LoadingRing(QWidget):
    """Loading moderno: anel girando com cauda em degradê, progresso que anda suave até o valor, porcentagem
    no meio e uma barra fina com brilho correndo. Nunca fica parado (60 quadros por segundo)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from PySide6.QtCore import QTimer
        self.setFixedSize(460, 230)
        self._min, self._max = 0, 100
        self._target = 0.0
        self._shown = 0.0
        self._phase = 0.0
        self._timer = QTimer(self); self._timer.timeout.connect(self._tick); self._timer.start(16)

    # mesma interface usada antes com QProgressBar
    def setRange(self, lo, hi):
        self._min, self._max = lo, hi

    def setValue(self, v):
        self._target = float(v)
        if v == 0:
            self._shown = 0.0

    def value(self):
        return int(self._target)

    def _busy(self):
        return self._max == 0

    def _tick(self):
        if not self.isVisible():
            return
        self._phase = (self._phase + 0.016) % 1000.0
        if not self._busy():
            # anda devagar até o alvo e, enquanto espera, ainda avança um pouquinho (nunca parece travado)
            goal = self._target if self._target >= 100 else min(self._target + 6.0, 99.0)
            speed = 0.10 if self._shown < self._target else 0.004
            self._shown += (goal - self._shown) * speed
        self.update()

    def paintEvent(self, _ev):
        from PySide6.QtGui import QPainter, QPen, QConicalGradient, QLinearGradient, QBrush
        from PySide6.QtCore import QRectF
        import math
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        acc = QColor(theme.ACCENT); acc2 = QColor(theme.ACCENT_HOVER)
        cx, cy, R = self.width() / 2, 92, 66
        ring = QRectF(cx - R, cy - R, 2 * R, 2 * R)
        # trilho
        p.setPen(QPen(QColor(255, 255, 255, 22), 9, Qt.SolidLine, Qt.RoundCap)); p.drawEllipse(ring)
        # brilho suave atrás
        glow = 0.5 + 0.5 * math.sin(self._phase * 3.0)
        g = QColor(acc); g.setAlpha(int(18 + 22 * glow))
        p.setPen(Qt.NoPen); p.setBrush(g); p.drawEllipse(ring.adjusted(14, 14, -14, -14))
        rot = (self._phase * 360 * 0.9) % 360
        if self._busy():
            span = 90 + 70 * math.sin(self._phase * 2.2)
            frac = None
        else:
            frac = max(0.0, min(1.0, self._shown / 100.0))
            span = max(8.0, 360 * frac)
        grad = QConicalGradient(cx, cy, -rot)
        c0 = QColor(acc2); c1 = QColor(acc); c1.setAlpha(40)
        grad.setColorAt(0.0, c0); grad.setColorAt(min(0.99, span / 360), c1); grad.setColorAt(1.0, c1)
        p.setPen(QPen(QBrush(grad), 9, Qt.SolidLine, Qt.RoundCap))
        start = (90 - rot) if self._busy() else 90
        if frac is not None:
            # progresso fixo desde o topo + um cometa girando por cima
            p.setPen(QPen(acc, 9, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(ring, 90 * 16, int(-span * 16))
            cg = QConicalGradient(cx, cy, -rot); w = QColor(255, 255, 255, 170); z = QColor(255, 255, 255, 0)
            cg.setColorAt(0.0, w); cg.setColorAt(0.12, z); cg.setColorAt(1.0, z)
            p.setPen(QPen(QBrush(cg), 3, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(ring.adjusted(-9, -9, 9, 9), int(-rot * 16), int(-60 * 16))
        else:
            p.drawArc(ring, int(start * 16), int(-span * 16))
        # texto no meio
        p.setPen(QColor(theme.TEXT))
        f = QFont(self.font()); f.setPointSizeF(22); f.setBold(True); p.setFont(f)
        txt = f"{int(round(self._shown))}%" if frac is not None else ""
        if txt:
            p.drawText(ring, Qt.AlignCenter, txt)
        else:  # três pontinhos pulando
            for i in range(3):
                y = cy + 6 * math.sin(self._phase * 7 - i * 0.7)
                p.setPen(Qt.NoPen); p.setBrush(acc2 if i == 1 else acc)
                p.drawEllipse(QRectF(cx - 22 + i * 18, y - 5, 10, 10))
        # barra fina com brilho correndo
        bw, by = 380, 196
        bx = cx - bw / 2
        p.setPen(Qt.NoPen); p.setBrush(QColor(255, 255, 255, 20)); p.drawRoundedRect(QRectF(bx, by, bw, 6), 3, 3)
        fill = bw * (frac if frac is not None else 1.0)
        lg = QLinearGradient(bx, 0, bx + bw, 0); lg.setColorAt(0, acc); lg.setColorAt(1, acc2)
        p.setBrush(QBrush(lg)); p.drawRoundedRect(QRectF(bx, by, fill, 6), 3, 3)
        sx = bx + ((self._phase * 0.6) % 1.0) * (bw + 120) - 60
        sh = QLinearGradient(sx - 60, 0, sx + 60, 0)
        sh.setColorAt(0, QColor(255, 255, 255, 0)); sh.setColorAt(0.5, QColor(255, 255, 255, 120)); sh.setColorAt(1, QColor(255, 255, 255, 0))
        p.setBrush(QBrush(sh)); p.setClipRect(QRectF(bx, by, fill, 6)); p.drawRect(QRectF(sx - 60, by, 120, 6))
        p.end()


class TargetPicker(QDialog):
    """Escolha (várias) dos scanbodies que vão receber o modelo."""

    def __init__(self, items: list[tuple[int, str]], parent=None):
        super().__init__(parent)
        self.setWindowTitle(t("copy.title"))
        self.resize(420, 380)
        lay = QVBoxLayout(self)
        lb = QLabel(t("copy.title")); lb.setObjectName("h2"); lay.addWidget(lb)
        self.lst = QListWidget(); self.lst.setStyleSheet(TREE_QSS.replace("QTreeWidget", "QListWidget"))
        for idx, text in items:
            it = QListWidgetItem(text); it.setData(Qt.UserRole, idx)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable); it.setCheckState(Qt.Unchecked)
            self.lst.addItem(it)
        self.lst.itemClicked.connect(lambda it: it.setCheckState(Qt.Unchecked if it.checkState() == Qt.Checked else Qt.Checked))
        lay.addWidget(self.lst, 1)
        allb = QCheckBox(t("copy.all")); allb.toggled.connect(
            lambda on: [self.lst.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked) for i in range(self.lst.count())])
        lay.addWidget(allb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText(t("btn.apply"))
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def chosen(self) -> list[int]:
        return [self.lst.item(i).data(Qt.UserRole) for i in range(self.lst.count())
                if self.lst.item(i).checkState() == Qt.Checked]


class ModelPicker(QDialog):
    """Escolha do modelo de scanbody: marca → tipo de implante → modelo, com busca e prévia do formato."""

    def __init__(self, entries, current: ScanbodyEntry | None, parent=None, recommended=None, note: str | None = None):
        super().__init__(parent)
        self.setWindowTitle(t("model.title"))
        self.resize(860, 600)
        root = QHBoxLayout(self); root.setSpacing(12)
        left = QVBoxLayout(); left.setSpacing(8)
        self.search = QLineEdit(); self.search.setPlaceholderText(t("model.search")); self.search.setMinimumHeight(34)
        self.search.textChanged.connect(self._filter)
        left.addWidget(self.search)
        self.tree = QTreeWidget(); self.tree.setHeaderHidden(True); self.tree.setIndentation(16)
        self.tree.setStyleSheet(TREE_QSS); self.tree.setAnimated(True); self.tree.setUniformRowHeights(False)
        left.addWidget(self.tree, 1)
        note_lb = QLabel(t("model.note") if note is None else note); note_lb.setObjectName("muted"); note_lb.setWordWrap(True)
        left.addWidget(note_lb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        left.addWidget(bb)
        root.addLayout(left, 3)

        right = QVBoxLayout(); right.setSpacing(8)
        self.view = QtInteractor(self)  # prévia 3D: gira com o botão esquerdo, zoom com a roda
        self.view.set_background(theme.VIEW_BOTTOM, top=theme.VIEW_TOP)
        self.view.interactor.setFixedSize(340, 400)
        self.view.enable_lightkit()
        self.img = self.view.interactor
        self.finished.connect(lambda _r: self.view.close())
        self.lb_name = QLabel(""); self.lb_name.setWordWrap(True); self.lb_name.setTextFormat(Qt.RichText)
        right.addWidget(self.img); right.addWidget(self.lb_name); right.addStretch()
        root.addLayout(right, 2)

        self._entries: dict[str, ScanbodyEntry] = {}
        brands: dict[str, dict[str, list]] = {}
        seen = set()
        for e in sorted(entries, key=lambda e: (e.manufacturer.lower(), family_name(e).lower(), e.name.lower())):
            if str(e.path) in seen:
                continue
            seen.add(str(e.path))
            brands.setdefault(e.manufacturer.replace("Dental Group", "").strip() or t("model.other"), {}) \
                  .setdefault(family_name(e), []).append(e)
        cur_item = None
        if recommended:
            ri = QTreeWidgetItem([f"★  {t('swap.rec').strip('— ')}   ·   {len(recommended)}"])
            ri.setData(0, Qt.UserRole, None)
            fr = ri.font(0); fr.setBold(True); fr.setPointSizeF(11.0); ri.setFont(0, fr)
            ri.setForeground(0, QColor(theme.OK)); ri.setFlags(ri.flags() & ~Qt.ItemIsSelectable)
            self.tree.addTopLevelItem(ri)
            for e in recommended:
                li = QTreeWidgetItem([pretty(e)])
                li.setData(0, Qt.UserRole, e.key)
                li.setData(0, Qt.UserRole + 1, f"{pretty(e)} {family_name(e)}".lower())
                li.setForeground(0, QColor("#cdced1"))
                ri.addChild(li)
                self._entries[e.key] = e
                if current is not None and e.key == current.key and cur_item is None:
                    cur_item = li
            ri.setExpanded(True)
        for brand, fams in brands.items():
            bi = QTreeWidgetItem([f"{brand}   ·   {sum(len(v) for v in fams.values())}"])
            bi.setData(0, Qt.UserRole, None)
            fb = bi.font(0); fb.setBold(True); fb.setPointSizeF(11.0); bi.setFont(0, fb)
            bi.setForeground(0, QColor(theme.ACCENT_HOVER))
            bi.setFlags(bi.flags() & ~Qt.ItemIsSelectable)
            self.tree.addTopLevelItem(bi)
            for fam, items in fams.items():
                fi = QTreeWidgetItem([f"{fam}   ·   {len(items)}"])
                fi.setData(0, Qt.UserRole, None)
                ff = fi.font(0); ff.setWeight(QFont.DemiBold); fi.setFont(0, ff)
                fi.setFlags(fi.flags() & ~Qt.ItemIsSelectable)
                bi.addChild(fi)
                for e in items:
                    li = QTreeWidgetItem([e.name.replace("SCANBODY_", "").replace("S_D-", "").replace("_", " ")])
                    li.setForeground(0, QColor("#cdced1"))
                    li.setToolTip(0, f"{t('tip.height', h=_n(e.height, 1))} · {t('model.diam', d=_n(2 * e.radius, 1))}")
                    li.setData(0, Qt.UserRole, e.key)
                    li.setData(0, Qt.UserRole + 1, f"{brand} {fam} {e.name} {e.library}".lower())
                    fi.addChild(li)
                    self._entries[e.key] = e
                    if current is not None and str(e.path) == str(current.path) and cur_item is None:
                        cur_item = li
        self.tree.currentItemChanged.connect(self._changed)
        self.tree.itemClicked.connect(lambda it, _c: it.setExpanded(not it.isExpanded()) if it.childCount() else None)
        self.tree.itemDoubleClicked.connect(lambda it, _c: self.accept() if it.data(0, Qt.UserRole) else None)
        if cur_item is not None:
            par = cur_item.parent()
            while par is not None:
                par.setExpanded(True); par = par.parent()
            self.tree.setCurrentItem(cur_item)
            self.tree.scrollToItem(cur_item)

    def _changed(self, item, _prev):
        key = item.data(0, Qt.UserRole) if item is not None else None
        e = self._entries.get(key)
        if e is None:
            return
        try:
            show_preview(self.view, e)
        except Exception:  # noqa: BLE001  (sem prévia, o resto continua funcionando)
            pass
        d = 2 * e.radius
        self.lb_name.setText(f"<b>{pretty(e)}</b><br><span style='color:{theme.MUTED}'>{family_name(e)}<br>"
                             f"{t('tip.height', h=_n(e.height, 1))} · {t('model.diam', d=_n(d, 1))}</span>")

    def _filter(self, text):
        words = text.lower().split()

        def walk(item) -> bool:
            if item.childCount() == 0:
                key = item.data(0, Qt.UserRole + 1) or ""
                hit = all(w in key for w in words)
                item.setHidden(not hit)
                return hit
            anyc = False
            for i in range(item.childCount()):
                anyc |= walk(item.child(i))
            item.setHidden(not anyc)
            if words:
                item.setExpanded(anyc)
            return anyc
        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))

    def chosen(self) -> str | None:
        it = self.tree.currentItem()
        return it.data(0, Qt.UserRole) if it is not None else None


def _quality(f: Found) -> tuple[str, str]:
    st = f.stats()
    if getattr(f, "uncertain", False):
        return t("q.unsure"), theme.WARN
    if st["dentro_100"] >= 0.9 and st["rms"] < 0.08:
        return t("q.excellent"), theme.OK
    if st["dentro_100"] >= 0.75:
        return t("q.good"), theme.OK
    return t("q.partial"), theme.WARN


class ScanbodyView(QWidget):
    """Tela do módulo. `back` volta ao início."""
    back = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.setAcceptDrops(True)
        self.settings = QSettings("Scope", "Scope")
        self.root = Path(self.settings.value("scanbody/root", "") or default_root())
        self.scan = None
        self.scan_path = ""
        self.gum = None
        if hasattr(self, "ck_gum"):
            self.ck_gum.hide()
        self.entries: list[ScanbodyEntry] = []
        self.found: list[Found] = []
        self.swaps: dict[int, Swap] = {}
        self.current = -1
        self._task = self._thread = None
        self._busy = False

        lay = QVBoxLayout(self); lay.setContentsMargins(16, 10, 16, 12); lay.setSpacing(8)
        head = QHBoxLayout()
        b = round_button("back"); b.setToolTip(t("nav.home")); b.clicked.connect(self.back)
        head.addWidget(b)
        col = QVBoxLayout(); col.setSpacing(0)
        ttl = QLabel(t("swap.title")); ttl.setObjectName("h2")
        sub = QLabel(t("swap.sub"))
        sub.setObjectName("muted")
        col.addWidget(ttl); col.addWidget(sub)
        head.addSpacing(10); head.addLayout(col, 1)
        self.btn_new = QPushButton("  " + t("btn.new")); self.btn_new.setIcon(icon("plus", theme.TEXT))
        self.btn_new.setMinimumHeight(38); self.btn_new.setCursor(Qt.PointingHandCursor)
        self.btn_new.clicked.connect(self.new_swap)
        head.addWidget(self.btn_new)
        lay.addLayout(head)

        body = QHBoxLayout(); body.setSpacing(12)
        self.stack = QStackedWidget()
        # 0: arrastar
        self.drop = DropZone(title=t("drop.title"), subtitle=t("drop.sub"))
        self.drop.filesDropped.connect(self.open_files)
        self.drop.clicked.connect(self.browse)
        self.stack.addWidget(self.drop)
        # 1: carregando, no centro da área de trabalho
        load = QWidget(); ll = QVBoxLayout(load); ll.setAlignment(Qt.AlignCenter); ll.setSpacing(14)
        self.lb_load = QLabel(t("loading.title")); self.lb_load.setObjectName("h2"); self.lb_load.setAlignment(Qt.AlignCenter)
        self.lb_load_sub = QLabel(""); self.lb_load_sub.setObjectName("muted"); self.lb_load_sub.setAlignment(Qt.AlignCenter)
        self.bar = LoadingRing()
        ll.addWidget(self.bar, 0, Qt.AlignCenter); ll.addSpacing(10)
        ll.addWidget(self.lb_load); ll.addWidget(self.lb_load_sub)
        self.stack.addWidget(load)
        # 2: visualizador
        view = QWidget(); vl = QVBoxLayout(view); vl.setContentsMargins(0, 0, 0, 0); vl.setSpacing(6)
        self.plotter = QtInteractor(view)
        self.plotter.set_background(theme.VIEW_BOTTOM, top=theme.VIEW_TOP)
        self.plotter.enable_anti_aliasing("fxaa")
        vl.addWidget(self.plotter.interactor, 1)
        # clique = selecionar, só se o mouse não andou (arrastar para girar não seleciona nem trava)
        self._press_xy = None
        iren = self.plotter.iren
        iren.add_observer("LeftButtonPressEvent", self._on_press)
        iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        bar = QHBoxLayout()
        self.status = QLabel(""); self.status.setObjectName("muted")
        bar.addWidget(self.status, 1)
        self.legend = QWidget(); lg = QHBoxLayout(self.legend); lg.setContentsMargins(0, 0, 0, 0); lg.setSpacing(6)
        a = QLabel(t("legend.fits")); b2 = QLabel(t("legend.far", v=_n(HEAT_MAX)))
        for w in (a, b2):
            w.setStyleSheet("font-size: 8pt; color: #cdced1;")
        self.lg_bar = QLabel(); self.lg_bar.setFixedSize(150, 8)
        self.lg_bar.setStyleSheet(f"background: {fit_gradient_css(HEAT_MAX)}; border-radius: 4px;")
        lg.addWidget(a); lg.addWidget(self.lg_bar); lg.addWidget(b2)
        bar.addWidget(self.legend)
        vl.addLayout(bar)
        self.stack.addWidget(view)
        body.addWidget(self.stack, 1)

        # painel simples
        pf = QFrame(); pf.setObjectName("panel"); pf.setFixedWidth(330); self.panel = pf
        pl = QVBoxLayout(pf); pl.setContentsMargins(16, 14, 16, 14); pl.setSpacing(8)
        pl.addWidget(section_title(t("panel.found")))
        self.lst = QListWidget(); self.lst.setFixedHeight(150); self.lst.currentRowChanged.connect(self.select)
        self.lst.setSelectionMode(QListWidget.ExtendedSelection)
        self.lst.itemSelectionChanged.connect(self._update_buttons)
        self.lst.itemSelectionChanged.connect(lambda: self._recolor() if not self._busy else None)
        self.lst.setIconSize(QSize(12, 12))
        self.lst.setStyleSheet(f"""
            QListWidget {{ background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);
                           border-radius: 10px; padding: 4px; outline: 0; }}
            QListWidget::item {{ padding: 7px 8px; border-radius: 8px; margin: 2px 0; color: {theme.TEXT}; }}
            QListWidget::item:hover {{ background: rgba(255,255,255,0.06); }}
            QListWidget::item:selected {{ background: rgba(42,165,149,0.28); }}""")
        pl.addWidget(self.lst)
        sel_hint = QLabel(t("sel.hint")); sel_hint.setObjectName("muted"); sel_hint.setWordWrap(True)
        sel_hint.setStyleSheet("font-size: 8pt;")
        pl.addWidget(sel_hint)
        row0 = QHBoxLayout()
        self.btn_add = QPushButton("  " + t("btn.add")); self.btn_add.setCheckable(True); self.btn_add.setMinimumHeight(34)
        self.btn_add.setIcon(icon("plus")); self.btn_add.clicked.connect(self.toggle_add_mode)
        self.btn_rm = QPushButton(t("btn.remove.sb")); self.btn_rm.setMinimumHeight(34)
        self.btn_rm.clicked.connect(self.remove_selected)
        row0.addWidget(self.btn_add, 1); row0.addWidget(self.btn_rm)
        pl.addLayout(row0)
        self.lb_info = QLabel(""); self.lb_info.setWordWrap(True); self.lb_info.setTextFormat(Qt.RichText)
        pl.addWidget(self.lb_info)
        self.btn_model = QPushButton(t("btn.model")); self.btn_model.setMinimumHeight(32)
        self.btn_model.clicked.connect(self.change_model)
        self.btn_copy = QPushButton(t("btn.copy")); self.btn_copy.setMinimumHeight(32)
        self.btn_copy.clicked.connect(self.copy_model)
        pl.addWidget(self.btn_model); pl.addWidget(self.btn_copy)

        pl.addSpacing(6)
        pl.addWidget(section_title(t("panel.swapto")))
        self.cb_new = QComboBox(); self.cb_new.setMinimumHeight(34)
        self.cb_new.currentIndexChanged.connect(lambda _i: (self._update_buttons(), self._swap_preview()))
        pl.addWidget(self.cb_new)
        self.cb_new.hide()
        self.btn_pick = QPushButton(""); self.btn_pick.setMinimumHeight(38); self.btn_pick.setCursor(Qt.PointingHandCursor)
        self.btn_pick.setStyleSheet("text-align: left; padding-left: 12px;")
        self.btn_pick.clicked.connect(self.pick_swap_model)
        pl.addWidget(self.btn_pick)
        self.swap_view = QtInteractor(pf)  # prévia do scanbody escolhido para a troca (gira com o mouse)
        self.swap_view.set_background(theme.VIEW_BOTTOM, top=theme.VIEW_TOP)
        self.swap_view.interactor.setFixedHeight(140)
        pl.addWidget(self.swap_view.interactor)
        self.lb_hint = QLabel(""); self.lb_hint.setObjectName("muted"); self.lb_hint.setWordWrap(True)
        self.lb_hint.setStyleSheet("font-size: 8.5pt;")
        pl.addWidget(self.lb_hint)
        row = QHBoxLayout()
        self.btn_swap = QPushButton("  " + t("btn.swap")); self.btn_swap.setObjectName("accent"); self.btn_swap.setMinimumHeight(40)
        self.btn_swap.setIcon(icon("compare", "white")); self.btn_swap.clicked.connect(self.do_swap)
        self.btn_undo = QPushButton(); self.btn_undo.setToolTip(t("btn.undo")); self.btn_undo.setFixedSize(44, 40)
        self.btn_undo.setIcon(icon("undo")); self.btn_undo.clicked.connect(self.undo_swap)
        row.addWidget(self.btn_swap, 1); row.addWidget(self.btn_undo)
        pl.addLayout(row)
        self.lb_check = QLabel(""); self.lb_check.setWordWrap(True); self.lb_check.setTextFormat(Qt.RichText)
        pl.addWidget(self.lb_check)

        pl.addStretch()
        self.ck_ghost = QCheckBox(t("ck.ghost")); self.ck_ghost.setChecked(True)
        self.ck_ghost.toggled.connect(lambda _c: self.render_scene())
        self.ck_gum = QCheckBox(t("ck.gum")); self.ck_gum.setChecked(True); self.ck_gum.hide()
        self.ck_gum.toggled.connect(lambda _c: self.render_scene())
        self.btn_gum = QPushButton(t("btn.gum")); self.btn_gum.setMinimumHeight(32)
        self.btn_gum.clicked.connect(self.load_gum)
        self.gum = None
        self.ck_heat = QCheckBox(t("ck.heat")); self.ck_heat.setChecked(True)
        self.ck_heat.toggled.connect(lambda _c: (self.render_scene(), self._update_buttons()))
        pl.addWidget(self.btn_gum)
        pl.addWidget(self.ck_gum)
        pl.addWidget(self.ck_ghost)
        pl.addWidget(self.ck_heat)
        self.btn_export = QPushButton("  " + t("btn.save")); self.btn_export.setObjectName("accent")
        self.btn_export.setMinimumHeight(44); self.btn_export.setIcon(icon("save", "white"))
        self.btn_export.clicked.connect(self.export)
        pl.addWidget(self.btn_export)
        foot = QHBoxLayout()
        self.lb_lib = QLabel(); self.lb_lib.setObjectName("muted"); self.lb_lib.setStyleSheet("font-size: 8pt;")
        lib_btn = QPushButton(t("lib.change")); lib_btn.setFlat(True); lib_btn.setCursor(Qt.PointingHandCursor)
        lib_btn.setStyleSheet(f"color: {theme.ACCENT_HOVER}; font-size: 8pt; border: none; padding: 0;")
        lib_btn.clicked.connect(self.choose_root)
        foot.addWidget(self.lb_lib, 1); foot.addWidget(lib_btn)
        pl.addLayout(foot)
        body.addWidget(pf)
        lay.addLayout(body, 1)
        self._refresh_lib_label()
        self.stack.currentChanged.connect(
            lambda i: self.panel.setVisible(self.scan is not None and i == PAGE_VIEW))
        self._update_buttons()

    # ---------- biblioteca ----------
    def refresh_library(self):
        """Chamado depois de instalar/remover bibliotecas."""
        self.root = Path(self.settings.value("scanbody/root", "") or default_root())
        self._refresh_lib_label()

    def _refresh_lib_label(self):
        root = self.root

        def warm():  # liga os processos da identificação com a biblioteca já carregada, antes do primeiro arquivo
            try:
                from ..scanbody.detect import prewarm
                prewarm(usable(scan_library(root))[0])
            except Exception:  # noqa: BLE001
                pass
        import threading
        threading.Thread(target=warm, daemon=True).start()
        n = len(scan_library(self.root))
        self.lb_lib.setText(t("lib.label", name=self.root.name, n=n) if self.root.is_dir()
                            else t("lib.missing"))

    def choose_root(self):
        d = QFileDialog.getExistingDirectory(self, t("dlg.libfolder"), str(self.root))
        if d:
            self.root = Path(d)
            self.settings.setValue("scanbody/root", d)
            self._refresh_lib_label()
            if self.scan_path and not self._busy:
                self.start(self.scan_path)

    # ---------- arquivo ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open_files([u.toLocalFile() for u in e.mimeData().urls()])

    def browse(self):
        exts = " ".join(f"*{x}" for x in sorted(SUPPORTED_MESH_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(self, t("dlg.open"), "", f"{t('dlg.meshes')} ({exts})")
        if path:
            self.open_files([path])

    def open_files(self, files):
        files = [f for f in files if Path(f).suffix.lower() in SUPPORTED_MESH_EXTENSIONS]
        if not files:
            QMessageBox.information(self, t("dlg.file"), t("dlg.badfile"))
            return
        if self._busy:
            return
        if self.swaps and QMessageBox.question(self, t("dlg.discard.title"),
                                               t("dlg.discard")) != QMessageBox.Yes:
            return
        self.start(files[0])

    def load_gum(self):
        """Escaneamento só da gengiva (sem os scanbodies), no mesmo referencial do scanner: para conferir se o
        implante ficou no lugar. Só aparece na tela; não entra no arquivo salvo."""
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_MESH_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(self, t("btn.gum"), str(Path(self.scan_path).parent) if self.scan_path else "",
                                              f"3D ({exts})")
        if not path:
            return
        try:
            self.gum = load_mesh(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, t("btn.gum"), str(exc))
            return
        self.ck_gum.show(); self.ck_gum.setChecked(True)
        self.render_scene()

    def new_swap(self):
        """Começa outra troca: limpa a arcada atual e volta para a área de arrastar."""
        if self._busy:
            return
        if self.swaps and QMessageBox.question(self, t("dlg.discard.title"), t("dlg.discard")) != QMessageBox.Yes:
            return
        self._stop_picking()
        self.scan = None
        self.scan_path = ""
        self.gum = None
        self.ck_gum.hide()
        self.found = []; self.current = -1
        self.swaps.clear()
        self.lst.blockSignals(True); self.lst.clear(); self.lst.blockSignals(False)
        self.cb_new.clear()
        self.lb_info.setText(""); self.lb_check.setText(""); self.lb_hint.setText(""); self.status.setText("")
        self.plotter.clear()
        self.plotter.enable_lightkit()
        self.stack.setCurrentIndex(PAGE_DROP)
        self._update_buttons()

    def _on_progress(self, m: str):
        self.lb_load_sub.setText(progress_text(m))
        key, *a = m.split("|")
        pct = {"loading.arch": 3, "loading.lib": 8, "loading.search": 10}.get(key)
        if key == "loading.compare" and len(a) == 3:
            pct = 10 + int(85 * (int(a[0]) - 1) / max(1, int(a[1])))
        if pct is not None:
            self.bar.setValue(max(self.bar.value(), pct))

    def _loading(self, title, sub="", busy: bool = False):
        self.bar.setRange(0, 0 if busy else 100)
        self.bar.setValue(0)
        self.lb_load.setText(title); self.lb_load_sub.setText(sub)
        self.stack.setCurrentIndex(PAGE_LOADING)
        self.repaint()

    def start(self, path):
        self._busy = True
        self.scan_path = str(path)
        self.swaps.clear(); self.found = []; self.current = -1
        self.lst.clear(); self.lb_info.setText(""); self.lb_check.setText(""); self.cb_new.clear()
        self._loading(t("loading.title"), Path(path).name)
        self._update_buttons()
        start_task(self, _work, path, str(self.root), on_done=self._done, on_fail=self._fail,
                   on_progress=self._on_progress)

    def _fail(self, tb):
        self._busy = False
        self.stack.setCurrentIndex(PAGE_VIEW if self.scan is not None else PAGE_DROP)
        self._update_buttons()
        QMessageBox.critical(self, t("dlg.error"), tb[-2000:])

    def _done(self, r):
        self.bar.setValue(100)
        self._busy = False
        self.scan, self.entries, self.found = r["scan"], r["entries"], r["found"]
        self.swaps.clear()
        self._refresh_lib_label()
        self.stack.setCurrentIndex(PAGE_VIEW)
        self.lst.blockSignals(True); self.lst.clear()
        for f in self.found:
            self.lst.addItem(self._make_item(f))
        self.lst.blockSignals(False)
        if not self.entries:
            self.lb_info.setText(f"<span style='color:{theme.WARN}'><b>{t('empty.title')}</b></span><br>"
                                 f"{t('empty.body')}")
        elif not self.found:
            self.lb_info.setText(f"<span style='color:{theme.DANGER}'><b>{t('nofound.title')}</b></span><br>"
                                 f"{t('nofound.body', n=len(self.entries))}")
        self.status.setText(t("status.found", n=len(self.found)) if self.found else "")
        self.render_scene(reset=True)
        self._update_buttons()
        if self.found:
            self.lst.setCurrentRow(0)
        else:
            self.select(-1)

    def _item_text(self, f: Found) -> str:
        sw = self.swaps.get(f.index)
        label = t("sb.n", n=f.index + 1)
        return f"{label}   ✔\n→ {pretty(sw.new)}" if sw else f"{label}\n{pretty(f.entry)}"

    def _make_item(self, f: Found) -> QListWidgetItem:
        it = QListWidgetItem(self._item_text(f))
        _, color = _quality(f)
        pm = QPixmap(12, 12); pm.fill(Qt.transparent)
        from PySide6.QtGui import QPainter
        p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing); p.setBrush(QColor(theme.ACCENT if f.index in self.swaps else color))
        p.setPen(Qt.NoPen); p.drawEllipse(1, 1, 10, 10); p.end()
        it.setIcon(QIcon(pm))
        return it

    def _selected(self) -> list:
        rows = sorted(self.lst.row(i) for i in self.lst.selectedItems())
        return [self.found[r] for r in rows if 0 <= r < len(self.found)] or \
            ([self.found[self.current]] if 0 <= self.current < len(self.found) else [])

    def select(self, row):
        self.current = row
        f = self.found[row] if 0 <= row < len(self.found) else None
        self.cb_new.blockSignals(True); self.cb_new.clear()
        if f is None:
            self.cb_new.blockSignals(False)
            self._update_buttons()
            return
        text, color = _quality(f)
        names = list(dict.fromkeys(pretty(e) for e in (f.equivalents or [f.entry])))
        same = f"<br><span style='color:{theme.MUTED}'>{t('same.shape', names='; '.join(names[1:4]))}</span>" if len(names) > 1 else ""
        self.lb_info.setText(f"<b>{names[0]}</b><br>"
                             f"<span style='color:{color}'>● {text}</span><br>"
                             f"<span style='color:{theme.MUTED}'>{family_name(f.entry)}</span>{same}")
        seen = {str(x.path) for x in (f.equivalents or [f.entry])}
        rec = []
        for e in compatible_many(f.equivalents or [f.entry], self.entries):
            if str(e.path) not in seen:
                seen.add(str(e.path)); rec.append(e)
        rest = []
        for e in sorted(self.entries, key=lambda e: (e.manufacturer.lower(), e.name.lower())):
            if str(e.path) not in seen:
                seen.add(str(e.path)); rest.append(e)

        def header(text):
            self.cb_new.addItem(text, None)
            self.cb_new.model().item(self.cb_new.count() - 1).setEnabled(False)

        def add(e):
            self.cb_new.addItem(pretty(e), e.key)
            self.cb_new.setItemData(self.cb_new.count() - 1, family_name(e) + "\n" + t("tip.height", h=_n(e.height, 1)), Qt.ToolTipRole)
        if rec:
            header(t("swap.rec")); [add(e) for e in rec]
        if rest:
            header(t("swap.others")); [add(e) for e in rest]
        first = next((i for i in range(self.cb_new.count()) if self.cb_new.itemData(i) is not None), -1)
        self.cb_new.setCurrentIndex(first)
        self.lb_hint.setText(t("options", n=len(rec)) if rec else t("none.compat"))
        self.cb_new.blockSignals(False)
        self._swap_preview()
        self._show_check(self.swaps.get(f.index))
        self._update_buttons()
        self.plotter.set_focus(f.matrix[:3, 3])
        self._recolor()

    # ---------- lista: adicionar, remover, trocar modelo ----------
    def _refill_list(self, select: int = -1):
        self.lst.blockSignals(True); self.lst.clear()
        for f in self.found:
            self.lst.addItem(self._make_item(f))
        self.lst.blockSignals(False)
        self.status.setText(t("status.found", n=len(self.found)) if self.found else "")
        if self.found:
            self.lst.setCurrentRow(min(max(select, 0), len(self.found) - 1))
            self.select(self.lst.currentRow())
        else:
            self.select(-1)
            self.render_scene()

    def _renumber(self):
        """Numera da esquerda para a direita e leva as trocas já feitas junto."""
        if len(self.found) > 1:
            pos = np.array([f.fit.matrix[:3, 3] for f in self.found])
            _, _, vt = np.linalg.svd(pos - pos.mean(0), full_matrices=False)
            self.found = [self.found[i] for i in np.argsort(pos @ vt[0])]
        for k, f in enumerate(self.found):
            f.index = k
        self.swaps = {sw.found.index: sw for sw in self.swaps.values() if any(sw.found is x for x in self.found)}

    def _on_press(self, obj, _ev):
        self._press_xy = obj.GetEventPosition()

    def _on_release(self, obj, _ev):
        p0, self._press_xy = self._press_xy, None
        if p0 is None or self.btn_add.isChecked():
            return
        x, y = obj.GetEventPosition()
        if abs(x - p0[0]) + abs(y - p0[1]) > 4:  # foi um giro, não um clique
            return
        import vtk
        picker = vtk.vtkCellPicker(); picker.SetTolerance(0.0005)
        if picker.Pick(x, y, 0, self.plotter.renderer):
            self._clicked_3d(picker.GetPickPosition())

    def _clicked_3d(self, pos):
        """Clique no 3D em cima de um scanbody = selecionar na lista (Ctrl soma à seleção)."""
        if self.btn_add.isChecked() or self._busy or not self.found or pos is None:
            return
        from PySide6.QtWidgets import QApplication
        pos = np.asarray(pos, float)
        best, bd = None, 1.2
        for f in self.found:
            sw = self.swaps.get(f.index)
            if sw is not None:
                v = np.asarray(sw.new.mesh.vertices) @ sw.matrix[:3, :3].T + sw.matrix[:3, 3]
            elif f.heat_mesh is not None:
                v = np.asarray(f.heat_mesh.vertices)
            else:
                continue
            d = float(np.min(np.linalg.norm(v - pos, axis=1)))
            if d < bd:
                best, bd = f, d
        if best is None:
            return
        item = self.lst.item(best.index)
        if QApplication.keyboardModifiers() & Qt.ControlModifier:
            item.setSelected(not item.isSelected())
        else:
            self.lst.setCurrentRow(best.index)

    def toggle_add_mode(self, on: bool):
        if self.scan is None or self._busy:
            self.btn_add.setChecked(False)
            return
        if on:
            self.status.setText(t("add.hint"))
            self.plotter.enable_surface_point_picking(callback=self._picked, show_message=False, show_point=False,
                                                      left_clicking=True)
        else:
            self._stop_picking()

    def _stop_picking(self):
        try:
            self.plotter.disable_picking()
        except Exception:  # noqa: BLE001
            pass
        self.btn_add.setChecked(False)
        self.status.setText(t("status.found", n=len(self.found)) if self.found else "")

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self.btn_add.isChecked():
            self._stop_picking()
            return
        super().keyPressEvent(e)

    def _picked(self, point):
        if point is None or self._busy or self.scan is None:
            return
        self._stop_picking()
        up = self.found[0].site.up if self.found else None
        known = [f.entry for f in self.found]
        self._busy = True
        self._loading(t("loading.add"), Path(self.scan_path).name, busy=True)
        self._update_buttons()
        start_task(self, _add_work, self.scan, self.entries, np.asarray(point, float), up, known, len(self.found),
                   on_done=self._add_done, on_fail=self._fail)

    def _add_done(self, r):
        self._busy = False
        self.stack.setCurrentIndex(PAGE_VIEW)
        f = r["found"]
        if f is not None and any(np.linalg.norm(f.fit.matrix[:3, 3] - o.fit.matrix[:3, 3]) < 3.0 for o in self.found):
            QMessageBox.information(self, t("btn.add"), t("add.already"))
            f = None
        elif f is None:
            QMessageBox.information(self, t("btn.add"), t("add.none"))
        if f is not None:
            self.found.append(f)
            self._renumber()
            self._refill_list(next(i for i, x in enumerate(self.found) if x is f))
            self.render_scene()
        self._update_buttons()

    def remove_selected(self):
        if self.scan is None or not (0 <= self.current < len(self.found)) or self._busy:
            return
        f = self.found.pop(self.current)
        self.swaps.pop(f.index, None)
        self._renumber()
        self._refill_list(self.current)
        self.render_scene()

    def change_model(self):
        if self.scan is None or self._busy or not (0 <= self.current < len(self.found)):
            return
        f = self.found[self.current]
        dlg = ModelPicker(self.entries, f.entry, self)
        if dlg.exec() != QDialog.Accepted:
            return
        entry = next((e for e in self.entries if e.key == dlg.chosen()), None)
        if entry is None:
            return
        self._busy = True
        self._loading(t("loading.refit"), pretty(entry), busy=True)
        self._update_buttons()
        self._refit_row = self.current
        start_task(self, _refit_work, self.scan, f, entry, self.entries, on_done=self._refit_done, on_fail=self._fail)

    def pick_swap_model(self):
        if not (0 <= self.current < len(self.found)):
            return
        f = self.found[self.current]
        seen = {str(x.path) for x in (f.equivalents or [f.entry])}
        rec = []
        for e in compatible_many(f.equivalents or [f.entry], self.entries):
            if str(e.path) not in seen:
                seen.add(str(e.path)); rec.append(e)
        cur = next((x for x in self.entries if x.key == self.cb_new.currentData()), None)
        dlg = ModelPicker(self.entries, cur, self, recommended=rec, note="")
        dlg.setWindowTitle(t("panel.swapto"))
        if dlg.exec() == QDialog.Accepted and dlg.chosen():
            i = self.cb_new.findData(dlg.chosen())
            if i >= 0:
                self.cb_new.setCurrentIndex(i)

    def _swap_preview(self):
        e = next((x for x in self.entries if x.key == self.cb_new.currentData()), None)
        self.btn_pick.setText(("▾  " + pretty(e)) if e is not None else "▾")
        try:
            show_preview(self.swap_view, e)
        except Exception:  # noqa: BLE001
            pass

    def copy_model(self):
        """Usa o modelo deste scanbody em outro(s): sem procurar na lista de novo."""
        if self.scan is None or self._busy or not (0 <= self.current < len(self.found)):
            return
        src = self.found[self.current]
        dlg = TargetPicker([(f.index, f"{t('sb.n', n=f.index + 1)}  ·  {pretty(f.entry)}") for f in self.found if f is not src], self)
        if dlg.exec() != QDialog.Accepted or not dlg.chosen():
            return
        targets = [f for f in self.found if f.index in dlg.chosen()]
        self._busy = True
        self._loading(t("loading.copy", n=len(targets)), pretty(src.entry), busy=True)
        self._update_buttons()
        start_task(self, _refit_many, self.scan, targets, src.entry, self.entries,
                   on_done=self._copy_done, on_fail=self._fail)

    def _copy_done(self, r):
        self._busy = False
        self.stack.setCurrentIndex(PAGE_VIEW)
        reset = False
        for old, nf in r["pairs"]:
            row = next((i for i, x in enumerate(self.found) if x is old), None)
            if row is None or nf is None:
                continue
            reset |= self.swaps.pop(old.index, None) is not None
            self.found[row] = nf
        self._refill_list(self.current)
        if reset:
            self.lb_check.setText(f"<span style='color:{theme.WARN}'>{t('model.swapreset')}</span>")
        self.render_scene()
        self._update_buttons()

    def _refit_done(self, r):
        self._busy = False
        self.stack.setCurrentIndex(PAGE_VIEW)
        nf = r["found"]
        row = self._refit_row
        if nf is None or not (0 <= row < len(self.found)):
            QMessageBox.information(self, t("btn.model"), t("model.fail"))
            self._update_buttons()
            return
        had_swap = self.found[row].index in self.swaps
        self.swaps.pop(self.found[row].index, None)
        self.found[row] = nf
        self._refill_list(row)
        if had_swap:
            self.lb_check.setText(f"<span style='color:{theme.WARN}'>{t('model.swapreset')}</span>")
        self.render_scene()
        self._update_buttons()

    # ---------- troca ----------
    def do_swap(self):
        if not (0 <= self.current < len(self.found)):
            return
        new = next((e for e in self.entries if e.key == self.cb_new.currentData()), None)
        if new is None:
            return
        sw = None
        for f in self._selected():
            s_ = make_swap(self.scan, f, new)
            self.swaps[f.index] = s_
            item = self.lst.item(f.index)
            item.setText(self._item_text(f)); item.setIcon(self._make_item(f).icon())
            if f.index == self.current:
                sw = s_
        self._show_check(sw or s_)
        self._update_buttons()
        self.render_scene()

    def undo_swap(self):
        f = self.found[self.current] if 0 <= self.current < len(self.found) else None
        if f is None or f.index not in self.swaps:
            return
        del self.swaps[f.index]
        self.lst.item(f.index).setText(self._item_text(f))
        self.lst.item(f.index).setIcon(self._make_item(f).icon())
        self._show_check(None)
        self._update_buttons()
        self.render_scene()

    def _show_check(self, sw: Swap | None):
        if sw is None:
            self.lb_check.setText("")
            return
        c = check_swap(sw.found, sw)
        if c.ok:  # tudo certo: não precisa avisar
            self.lb_check.setText("")
            return
        self.lb_check.setText(f"<span style='color:{theme.DANGER}'><b>{t('check.bad.title')}</b></span><br>"
                              f"{t('check.bad.body', d=_n(c.platform_shift, 3))}")

    # ---------- salvar ----------
    def export(self):
        if self.scan is None or not self.swaps:
            return
        src = Path(self.scan_path)
        ext = src.suffix.lower() if src.suffix.lower() in (".stl", ".ply") else ".stl"
        path, _ = QFileDialog.getSaveFileName(self, t("save.title"), str(src.with_name(src.stem + " - " + t("save.suffix") + ext)),
                                              "STL (*.stl);;PLY (*.ply)")
        if not path:
            return
        if Path(path).suffix.lower() not in (".stl", ".ply"):
            path += ext
        self._busy = True
        self._loading(t("loading.saving"), Path(path).name, busy=True)
        try:
            out = apply_swaps(self.scan, list(self.swaps.values()))
            out.export(path)
            chk = verify_export(self.scan, list(self.swaps.values()), path)
        except Exception as exc:  # noqa: BLE001
            self._busy = False
            self.stack.setCurrentIndex(PAGE_VIEW)
            QMessageBox.critical(self, t("save.title"), t("save.fail", e=exc))
            return
        self._busy = False
        self.stack.setCurrentIndex(PAGE_VIEW)
        self.status.setText(Path(path).name)
        ok_pos = chk["deslocamento_arcada"] < 0.001
        ok_dep = chk["deslocamento_plataforma"] < 0.01
        QMessageBox.information(
            self, t("saved.title"),
            f"{Path(path).name}\n\n"
            f"{'✔' if ok_pos else '✖'} {t('saved.pos', d=_n(chk['deslocamento_arcada'], 4), n=chk['pontos_arcada'])}\n"
            f"{'✔' if ok_dep else '✖'} {t('saved.depth', d=_n(chk['deslocamento_plataforma'], 3))}")

    # ---------- cena ----------
    def render_scene(self, *_args, reset: bool = False):
        pl = self.plotter
        if self.scan is None:
            return
        keep_cam = None if reset else pl.camera_position
        pl.clear()
        pl.enable_lightkit()  # clear() remove as luzes
        faces = np.asarray(self.scan.faces)
        drop = np.zeros(len(faces), bool)
        # o lugar do scanbody original sai da malha opaca e aparece meio transparente (já detectado ou trocado)
        for f in self.found:
            if getattr(f, "removed", None) is not None:
                drop |= f.removed
        for sw in self.swaps.values():
            drop |= sw.removed
        base = faces[~drop]
        if len(base):
            mesh = pv.PolyData.from_regular_faces(np.asarray(self.scan.vertices), base)
            mesh = mesh.compute_normals(split_vertices=False, consistent_normals=False, auto_orient_normals=False)
            mesh.point_data["rgb"] = np.tile(SCAN_COLOR, (mesh.n_points, 1))
            a = pl.add_mesh(mesh, scalars="rgb", rgb=True, name="scan", **LOOK)
            a.prop.interpolation = "phong"
        if self.ck_ghost.isChecked() and drop.any():  # fantasma: o que foi retirado da malha original
            gm = pv.PolyData.from_regular_faces(np.asarray(self.scan.vertices), faces[drop])
            pl.add_mesh(gm, color="#d9d4c8", opacity=0.35, name="ghost", smooth_shading=True)
        sel = {self.lst.row(i) for i in self.lst.selectedItems()} | {self.current}
        if self.gum is not None and self.ck_gum.isChecked():  # escaneamento da gengiva: referência, não vai no arquivo
            pl.add_mesh(pv.PolyData.from_regular_faces(np.asarray(self.gum.vertices, float), np.asarray(self.gum.faces)), color="#e7a9a4", opacity=0.55, name="gum", smooth_shading=True)
        for f in self.found:
            sw = self.swaps.get(f.index)
            if sw is not None:
                m = sw.new.mesh.copy(); m.apply_transform(sw.matrix)
                col = _tint(NEW_COLOR) if f.index in sel else NEW_COLOR
                a = pl.add_mesh(_poly(m, col), scalars="rgb", rgb=True, name=f"new{f.index}", **LOOK)
                a.prop.interpolation = "phong"
                if f.index == self.current:
                    old = sw.found.entry.mesh.copy(); old.apply_transform(sw.found.matrix)
                    pl.add_mesh(pv.wrap(old), color=OLD_COLOR, opacity=0.38, name=f"old{f.index}", smooth_shading=True)
            elif f.heat_mesh is not None:
                col = fit_colors(f.distances, HEAT_MAX) if self.ck_heat.isChecked() else NEW_COLOR
                if f.index in sel:
                    col = _tint(col)
                a = pl.add_mesh(_poly(f.heat_mesh, col), scalars="rgb", rgb=True, name=f"heat{f.index}", **LOOK)
                a.prop.interpolation = "phong"
        if keep_cam is not None:
            pl.camera_position = keep_cam
        else:
            pl.reset_camera()
        pl.render()

    def _recolor(self):
        """Seleção mudou: troca só a cor dos scanbodies (a arcada não é redesenhada → sem travar)."""
        if self.scan is None:
            return
        pl = self.plotter
        sel = {self.lst.row(i) for i in self.lst.selectedItems()} | {self.current}
        for f in self.found:
            sw = self.swaps.get(f.index)
            if sw is not None:
                name, base = f"new{f.index}", NEW_COLOR
            elif f.heat_mesh is not None:
                name = f"heat{f.index}"
                base = fit_colors(f.distances, HEAT_MAX) if self.ck_heat.isChecked() else NEW_COLOR
            else:
                continue
            actor = pl.actors.get(name)
            if actor is None:
                continue
            mesh = actor.mapper.dataset
            col = np.asarray(_tint(base) if f.index in sel else base)
            if col.ndim == 1:
                col = np.tile(col, (mesh.n_points, 1))
            if len(col) == mesh.n_points:
                mesh.point_data["rgb"] = col.astype(np.uint8) if col.max() > 1.0 else (col * 255).astype(np.uint8)
        # o antigo em âmbar aparece só no scanbody atual já trocado
        for name in [n for n in pl.actors if str(n).startswith("old")]:
            pl.remove_actor(name, render=False)
        sw = self.swaps.get(self.current)
        if sw is not None:
            old = sw.found.entry.mesh.copy(); old.apply_transform(sw.found.matrix)
            pl.add_mesh(pv.wrap(old), color=OLD_COLOR, opacity=0.38, name=f"old{self.current}", smooth_shading=True,
                        render=False)
        pl.render()

    def _update_buttons(self):
        has = 0 <= self.current < len(self.found)
        f = self.found[self.current] if has else None
        can_new = has and self.cb_new.count() > 0 and self.cb_new.currentData() is not None
        done = bool(has and f.index in self.swaps)
        self.btn_swap.setEnabled(bool(can_new) and not self._busy)
        nsel = len(self.lst.selectedItems())
        self.btn_swap.setText("  " + (t("btn.swap.n", n=nsel) if nsel > 1 else t("btn.swap.again") if done else t("btn.swap")))
        self.panel.setVisible(self.scan is not None and self.stack.currentIndex() == PAGE_VIEW)
        self.btn_undo.setVisible(done)
        self.cb_new.setEnabled(has and not self._busy)
        self.btn_add.setEnabled(self.scan is not None and not self._busy)
        self.btn_rm.setEnabled(has and not self._busy)
        self.btn_model.setEnabled(has and not self._busy and bool(self.entries))
        self.btn_copy.setEnabled(has and not self._busy and len(self.found) > 1)
        self.btn_export.setEnabled(bool(self.swaps) and not self._busy)
        self.legend.setVisible(self.scan is not None and self.ck_heat.isChecked())
        self.btn_new.setVisible(self.scan is not None and not self._busy)

    def shutdown(self):
        if getattr(self, "_thread", None) is not None and self._thread.isRunning():
            self._thread.quit(); self._thread.wait(3000)
        self.plotter.close()
        self.swap_view.close()

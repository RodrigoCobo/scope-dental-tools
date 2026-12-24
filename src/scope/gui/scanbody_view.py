"""Trocar scanbody: arrasta a arcada, o programa identifica cada scanbody pela biblioteca e troca por outro
compatível, na profundidade da plataforma do implante. A arcada nunca é movida: a posição global do arquivo
original (a oclusão do scanner) é a mesma no arquivo exportado."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6.QtCore import QEvent, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSizePolicy, QStackedWidget, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)
from pyvistaqt import QtInteractor

from ..colors import fit_colors, fit_gradient_css
from ..meshes import SUPPORTED_MESH_EXTENSIONS, load_mesh
from ..scanbody.detect import Found, estimate_up, find_at, find_in_area, identify, refit
from ..scanbody.library import ScanbodyEntry, compatible_many, default_root, scan_library, usable
from ..scanbody.swap import Swap, check_swap, export_result, make_swap, removal_mask
from ..i18n import num, t
from . import theme
from .area_paint import AreaPaint
from .icons import brand_logo, icon
from .widgets import DropZone, LoadingRing, disposable, round_button, start_task

SCAN_COLOR = np.array([226, 220, 208], np.uint8)
NEW_COLOR = np.array([42, 165, 149], np.uint8)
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


def _open_scan(path):
    """Lê a arcada; triângulos com coordenada inválida (arquivo com defeito) ficam de fora."""
    scan = load_mesh(path)
    bad = ~np.isfinite(scan.vertices).all(1)
    if bad.any():
        scan.update_faces(~bad[scan.faces].any(1))
        scan.remove_unreferenced_vertices()
    scan.vertex_normals  # noqa: B018  (guardadas na malha: a tela não para para calcular)
    return scan


def _with_removed(scan, f):
    if f is not None:
        f.removed = removal_mask(scan, f.entry, f.matrix)  # triângulos do scanbody antigo (para esconder/retirar)
    return f


@disposable
def _work(path, root, progress):
    """Lê a arcada e a biblioteca e identifica os scanbodies."""
    progress("loading.arch")
    scan = _open_scan(path)
    progress("loading.lib")
    entries, _warns = usable(scan_library(root))
    found = identify(scan, entries, progress) if entries else []
    return {"scan": scan, "entries": entries, "found": [_with_removed(scan, f) for f in found]}


def _save_work(scan, swaps, path, progress):
    """Monta a arcada com as trocas, grava e confere o arquivo gravado."""
    return {"path": path, "check": export_result(scan, swaps, path)}


@disposable
def _search_work(find, scan, entries, where, known, index, progress):
    """Procura um scanbody em volta do ponto clicado ou na área pintada (`find`)."""
    return _with_removed(scan, find(scan, entries, where, None, known, index))


@disposable
def _refit_work(scan, founds, entry, entries, progress):
    """O mesmo modelo em um ou vários scanbodies (cada um continua no seu lugar)."""
    pairs = []
    for f in founds:
        try:
            nf = _with_removed(scan, refit(scan, f, entry, entries))
            nf.confirmed = True  # o modelo foi escolhido pelo usuário: não há mais o que conferir
        except ValueError:
            nf = None
        pairs.append((f, nf))
    return pairs


_PREVIEWS: dict = {}


def preview_pixmap(e: ScanbodyEntry, w: int = 176, h: int = 208) -> QPixmap:
    """Imagem 3D do formato do scanbody (a plataforma embaixo, o topo em cima), guardada para não renderizar de novo."""
    key = (e.key, w, h)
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


def _tint(col):
    """Clareia de leve e puxa para a cor de destaque: marca o scanbody selecionado sem esconder o mapa de calor."""
    c = np.asarray(col, float)
    acc = np.array([int(theme.ACCENT_HOVER[i:i + 2], 16) for i in (1, 3, 5)], float)
    if c.max() <= 1.0:
        acc = acc / 255.0
        return np.clip(c * 0.62 + acc * 0.38 + 0.06, 0, 1)
    return np.clip(c * 0.62 + acc * 0.38 + 15, 0, 255).astype(c.dtype)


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
        self.tree = QTreeWidget(); self.tree.setHeaderHidden(True); self.tree.setIndentation(16); self.tree.setIconSize(QSize(28, 28))
        self.tree.setStyleSheet(TREE_QSS); self.tree.setAnimated(True); self.tree.setUniformRowHeights(False)
        left.addWidget(self.tree, 1)
        note_lb = QLabel(t("model.note") if note is None else note); note_lb.setObjectName("muted"); note_lb.setWordWrap(True)
        left.addWidget(note_lb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText(t("btn.apply")); bb.button(QDialogButtonBox.Ok).setObjectName("accent")
        bb.button(QDialogButtonBox.Cancel).setText(t("btn.cancel"))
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
        if recommended:  # a mesma peça em várias pastas aparece uma vez
            once: dict = {}
            for e in recommended:
                k = (pretty(e), round(e.height, 2), round(e.radius, 2), round(e.platform_z, 2))
                if k not in once or (current is not None and e.key == current.key):
                    once[k] = e
            recommended = list(once.values())
            ri = QTreeWidgetItem([f"★  {t('swap.rec')}   ·   {len(recommended)}"])
            ri.setData(0, Qt.UserRole, None)
            fr = ri.font(0); fr.setBold(True); fr.setPointSizeF(11.0); ri.setFont(0, fr)
            ri.setForeground(0, QColor(theme.OK)); ri.setFlags(ri.flags() & ~Qt.ItemIsSelectable)
            self.tree.addTopLevelItem(ri)
            for e in recommended:
                li = QTreeWidgetItem([f"{pretty(e)}   ·   {_n(e.height, 1)} mm"])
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
            logo = next((e.logo for v in fams.values() for e in v if getattr(e, "logo", None)), None)
            bi.setIcon(0, QIcon(brand_logo(logo, brand, 28)))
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
        self.btn_use = bb.button(QDialogButtonBox.Ok); self.btn_use.setEnabled(False)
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
        self.btn_use.setEnabled(e is not None)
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


def unsure(f: Found) -> bool:
    return f.uncertain and not getattr(f, "confirmed", False)


def _quality(f: Found) -> tuple[str, str]:
    st = f.stats()
    if unsure(f):
        return t("q.length" if f.depth_ambiguous else "q.unsure"), theme.WARN
    if st["dentro_100"] >= 0.9 and st["rms"] < 0.08:
        return t("q.excellent"), theme.OK
    if st["dentro_100"] >= 0.75:
        return t("q.good"), theme.OK
    return t("q.partial"), theme.WARN


def lengths(f: Found) -> list[ScanbodyEntry]:
    """Um modelo por comprimento, entre os que são iguais na parte à vista. O comprimento muda a profundidade do
    implante e o escaneamento não o mostra: quem sabe qual foi usado é o usuário."""
    if not f.depth_ambiguous:
        return []
    out = [f.entry]
    for e in sorted(f.equivalents, key=lambda e: (e.height, e.manufacturer.lower(), e.name.lower())):
        if all(abs(e.height - o.height) > 0.1 for o in out):
            out.append(e)
    return sorted(out, key=lambda e: e.height)


class _Card(QPushButton):
    """Cartão clicável: imagem, título e uma linha de detalhe."""

    def __init__(self, height: int, pic: int):
        super().__init__()
        self.setObjectName("sbcard"); self.setFixedHeight(height); self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(
            "QPushButton#sbcard { background: rgba(255,255,255,0.045); border: 1px solid rgba(255,255,255,0.09);"
            " border-radius: 12px; } QPushButton#sbcard:hover { background: rgba(255,255,255,0.09); }")
        lay = QHBoxLayout(self); lay.setContentsMargins(12, 0, 12, 0); lay.setSpacing(12)
        self.pic = QLabel(); self.pic.setFixedWidth(pic); self.pic.setAlignment(Qt.AlignCenter)
        col = QVBoxLayout(); col.setSpacing(1)
        self.name = QLabel(""); self.name.setStyleSheet("font-weight: 600; background: transparent;")
        self.name.setWordWrap(height > 70)
        self.sub = QLabel(""); self.sub.setObjectName("muted"); self.sub.setStyleSheet("font-size: 8.5pt;")
        col.addStretch(); col.addWidget(self.name); col.addWidget(self.sub); col.addStretch()
        lay.addWidget(self.pic); lay.addLayout(col, 1)
        self._room = 320 - 28 - 24 - 12 - pic - 6
        for w in (self.pic, self.name, self.sub):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)

    def show_text(self, name: str, sub: str, tip: str = ""):
        fm = self.name.fontMetrics()
        self.name.setText(name if self.name.wordWrap() else fm.elidedText(name, Qt.ElideMiddle, self._room))
        self.sub.setText(self.sub.fontMetrics().elidedText(sub, Qt.ElideMiddle, self._room))
        self.setToolTip(tip or name)


class _List(QListWidget):
    """Lista que pede a altura de todas as linhas (e aceita menos: aí rola)."""

    def sizeHint(self):
        return QSize(260, self.maximumHeight())


class ScanbodyView(QWidget):
    """Tela do módulo. `back` volta ao início."""
    scan_color = SCAN_COLOR
    back = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.setAcceptDrops(True)
        self.settings = QSettings("Scope", "Scope")
        self.root = Path(self.settings.value("scanbody/root", "") or default_root())
        self.scan = self.gum = None
        self.scan_path = ""
        self.entries: list[ScanbodyEntry] = []
        self.found: list[Found] = []
        self.swaps: dict[int, Swap] = {}
        self.current = -1
        self.new_entry: ScanbodyEntry | None = None  # o modelo que entra no lugar
        self._parts: dict[int, pv.PolyData] = {}  # a peça de cada scanbody na tela
        self._compat: dict[int, set] = {}  # Found → modelos que servem no mesmo implante
        self._adding = self._busy = self._dirty = self._before = False
        self._low = False
        self._painted = self._press_xy = self._drop_key = None
        self._task = self._thread = None

        body = QHBoxLayout(self); body.setContentsMargins(12, 12, 12, 12); body.setSpacing(12)
        self.stack = QStackedWidget()
        self.drop = DropZone(title=t("drop.title"), subtitle=t("drop.sub"))
        self.drop.filesDropped.connect(self.open_files)
        self.drop.clicked.connect(self.browse)
        self.stack.addWidget(self.drop)
        self.stack.addWidget(self._loading_page())
        self.stack.addWidget(self._view_page())
        body.addWidget(self._panel())
        body.addWidget(self.stack, 1)
        self._refresh_lib_label()
        self._update()

    # ---------- montagem da tela ----------
    def _loading_page(self) -> QWidget:
        page = QWidget(); ll = QVBoxLayout(page); ll.setAlignment(Qt.AlignCenter); ll.setSpacing(14)
        self.bar = LoadingRing()
        self.lb_load = QLabel(""); self.lb_load.setObjectName("h2"); self.lb_load.setAlignment(Qt.AlignCenter)
        self.lb_load_sub = QLabel(""); self.lb_load_sub.setObjectName("muted"); self.lb_load_sub.setAlignment(Qt.AlignCenter)
        ll.addWidget(self.bar, 0, Qt.AlignCenter); ll.addSpacing(10); ll.addWidget(self.lb_load); ll.addWidget(self.lb_load_sub)
        return page

    def _tool(self, text, ic, tip="", check=False) -> QPushButton:
        b = QPushButton("  " + text); b.setIcon(icon(ic, theme.TEXT)); b.setMinimumHeight(34)
        b.setCursor(Qt.PointingHandCursor); b.setCheckable(check)
        if tip:
            b.setToolTip(tip)
        return b

    def _link(self, text, ic, tip="") -> QPushButton:
        """Botão discreto, sem moldura."""
        b = self._tool(text, ic, tip); b.setIcon(icon(ic, theme.MUTED)); b.setMinimumHeight(28)
        b.setStyleSheet(f"QPushButton {{ background: transparent; border: none; color: {theme.MUTED}; padding: 4px 6px; }}"
                        f" QPushButton:hover {{ color: {theme.TEXT}; }}"
                        f" QPushButton:checked {{ color: {theme.ACCENT_HOVER}; }}"
                        f" QPushButton:disabled {{ color: {theme.SUBTLE}; }}")
        return b

    def _view_page(self) -> QWidget:
        page = QWidget(); vl = QVBoxLayout(page); vl.setContentsMargins(0, 0, 0, 0); vl.setSpacing(8)
        bar = QHBoxLayout(); bar.setSpacing(6)
        self.btn_top = self._tool(t("view.occlusal"), "eye"); self.btn_top.clicked.connect(self._look_top)
        self.btn_close = self._tool(t("view.close"), "target", t("view.close.tip")); self.btn_close.clicked.connect(self._look_close)
        bar.addWidget(self.btn_top); bar.addWidget(self.btn_close); bar.addStretch(1)
        self.btn_before = self._tool(t("view.before"), "undo", t("view.before.tip"))
        self.btn_before.pressed.connect(lambda: self._hold(True)); self.btn_before.released.connect(lambda: self._hold(False))
        self.btn_gum = self._tool(t("view.gum"), "layers", t("btn.gum"), check=True); self.btn_gum.clicked.connect(self._gum_clicked)
        self.btn_ghost = self._tool(t("view.ghost"), "cube", t("ck.ghost"), check=True)
        self.btn_ghost.toggled.connect(lambda _c: self._visibility())
        self.btn_heat = self._tool(t("view.heat"), "palette", t("ck.heat"), check=True); self.btn_heat.setChecked(True)
        self.btn_heat.toggled.connect(lambda _c: (self._bodies(), self._update()))
        for b in (self.btn_before, self.btn_gum, self.btn_ghost, self.btn_heat):
            bar.addWidget(b)
        vl.addLayout(bar)
        self.plotter = QtInteractor(page)
        self.plotter.set_background(theme.VIEW_BOTTOM, top=theme.VIEW_TOP)
        self.plotter.enable_anti_aliasing("fxaa")
        self.plotter.interactor.installEventFilter(self)
        vl.addWidget(self.plotter.interactor, 1)
        # clique = selecionar, só se o mouse não andou (arrastar para girar não seleciona nem trava)
        iren = self.plotter.iren
        iren.add_observer("LeftButtonPressEvent", self._on_press)
        iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        self.area = AreaPaint(self)  # barra do modo adicionar: clicar no scanbody ou pintar a área
        self.legend = QWidget(); lg = QHBoxLayout(self.legend); lg.setContentsMargins(0, 0, 0, 0); lg.setSpacing(6)
        lg.addStretch(1)
        ramp = QLabel(); ramp.setFixedSize(150, 8)
        ramp.setStyleSheet(f"background: {fit_gradient_css(HEAT_MAX)}; border-radius: 4px;")
        for w in (QLabel(t("legend.fits")), ramp, QLabel(t("legend.far", v=_n(HEAT_MAX)))):
            if w is not ramp:
                w.setStyleSheet("font-size: 8pt; color: #cdced1;")
            lg.addWidget(w)
        vl.addWidget(self.legend)
        return page

    def _panel(self) -> QFrame:
        pf = QFrame(); pf.setObjectName("panel"); pf.setFixedWidth(320); self.panel = pf
        pl = QVBoxLayout(pf); pl.setContentsMargins(14, 12, 14, 14); pl.setSpacing(8)
        head = QHBoxLayout(); head.setSpacing(10)
        b = round_button("back", white=False, size=36); b.setToolTip(t("nav.home")); b.clicked.connect(self.back)
        ttl = QLabel(t("swap.title")); ttl.setObjectName("h2")
        self.btn_new = QPushButton(); self.btn_new.setIcon(icon("plus", theme.TEXT)); self.btn_new.setFixedSize(34, 34)
        self.btn_new.setToolTip(t("btn.new")); self.btn_new.setCursor(Qt.PointingHandCursor)
        self.btn_new.setStyleSheet("padding: 0;"); self.btn_new.clicked.connect(self.new_swap)
        head.addWidget(b); head.addWidget(ttl, 1); head.addWidget(self.btn_new)
        pl.addLayout(head); pl.addSpacing(8)
        self.card = _Card(58, 24); self.card.clicked.connect(self.browse)
        pl.addWidget(self.card)

        # o que há na arcada
        self.box_found = QWidget(); fl = QVBoxLayout(self.box_found); fl.setContentsMargins(0, 8, 0, 0); fl.setSpacing(4)
        self.lst = _List(); self.lst.setSelectionMode(QListWidget.ExtendedSelection)
        self.lst.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.lst.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); self.lst.setTextElideMode(Qt.ElideRight)
        self.lst.setIconSize(QSize(12, 12)); self.lst.setToolTip(t("sel.hint"))
        self.lst.setStyleSheet(f"""
            QListWidget {{ background: transparent; border: none; outline: 0; }}
            QListWidget::item {{ background: rgba(255,255,255,0.035); padding: 7px 10px; border-radius: 9px;
                                 margin: 2px 0; color: {theme.TEXT}; }}
            QListWidget::item:hover {{ background: rgba(255,255,255,0.08); }}
            QListWidget::item:selected {{ background: rgba(42,165,149,0.26); }}""")
        self.lst.currentRowChanged.connect(self._row_changed)
        self.lst.itemSelectionChanged.connect(self._selection_changed)
        self.lst.itemDoubleClicked.connect(lambda _i: self._look_close())
        fl.addWidget(self.lst, 1)
        row = QHBoxLayout(); row.setSpacing(0)
        self.btn_add = self._link(t("btn.add"), "plus"); self.btn_add.setCheckable(True)
        self.btn_add.clicked.connect(self.toggle_add_mode)
        self.btn_rm = self._link(t("btn.remove.sb"), "trash"); self.btn_rm.clicked.connect(self.remove_selected)
        row.addWidget(self.btn_add); row.addStretch(1); row.addWidget(self.btn_rm)
        fl.addLayout(row)
        pl.addWidget(self.box_found)

        # o scanbody selecionado: dá para confiar?
        self.lb_info = QLabel(""); self.lb_info.setWordWrap(True); self.lb_info.setTextFormat(Qt.RichText)
        pl.addWidget(self.lb_info)
        self.cb_length = QComboBox(); self.cb_length.setMinimumHeight(34); self.cb_length.activated.connect(self._length_chosen)
        pl.addWidget(self.cb_length)
        row = QHBoxLayout(); row.setSpacing(0)
        self.btn_ok = self._link(t("btn.right"), "check", t("btn.right.tip")); self.btn_ok.clicked.connect(self.confirm)
        self.btn_model = self._link(t("btn.model"), "pencil"); self.btn_model.clicked.connect(self.change_model)
        row.addWidget(self.btn_ok); row.addWidget(self.btn_model); row.addStretch(1)
        pl.addLayout(row)

        # o que entra no lugar
        self.box_new = QWidget(); nl = QVBoxLayout(self.box_new); nl.setContentsMargins(0, 8, 0, 0); nl.setSpacing(6)
        cap = QLabel(t("panel.swapto")); cap.setStyleSheet("font-weight: 600;"); nl.addWidget(cap)
        self.card_new = _Card(112, 74); self.card_new.clicked.connect(self.pick_swap_model); nl.addWidget(self.card_new)
        self.lb_hint = QLabel(""); self.lb_hint.setWordWrap(True); self.lb_hint.setTextFormat(Qt.RichText); nl.addWidget(self.lb_hint)
        pl.addWidget(self.box_new)
        self.space = QWidget(); self.space.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        pl.addWidget(self.space, 1)
        self.status = QLabel(""); self.status.setWordWrap(True); self.status.setTextFormat(Qt.RichText)
        pl.addWidget(self.status)
        row = QHBoxLayout(); row.setSpacing(6)
        self.btn_swap = QPushButton(); self.btn_swap.clicked.connect(self.do_swap)
        self.btn_undo = QPushButton(); self.btn_undo.setToolTip(t("btn.undo")); self.btn_undo.setFixedSize(44, 40)
        self.btn_undo.setIcon(icon("undo", theme.TEXT)); self.btn_undo.setStyleSheet("padding: 0;")
        self.btn_undo.setCursor(Qt.PointingHandCursor); self.btn_undo.clicked.connect(self.undo_swap)
        row.addWidget(self.btn_swap, 1); row.addWidget(self.btn_undo)
        pl.addLayout(row)
        self.btn_export = QPushButton("  " + t("btn.save")); self.btn_export.setIcon(icon("save", "white"))
        self.btn_export.setObjectName("accent"); self.btn_export.clicked.connect(self.export)
        pl.addWidget(self.btn_export)
        for b in (self.btn_swap, self.btn_export):
            b.setMinimumHeight(40); b.setCursor(Qt.PointingHandCursor)
        self.btn_lib = self._link("", "folder", t("lib.change")); self.btn_lib.clicked.connect(self.choose_root)
        pl.addWidget(self.btn_lib)
        return pf

    def _fit_list(self):
        """A lista cresce até caber todos os scanbodies e não passa disso."""
        n = self.lst.count()
        row = max(20, self.lst.sizeHintForRow(0)) if n else 0
        self.lst.setMaximumHeight(n * row + 4)
        self.lst.setMinimumHeight(min(n, 1) * row + 4)
        self.lst.updateGeometry()

    def _update(self):
        free, has = not self._busy, 0 <= self.current < len(self.found)
        f = self.found[self.current] if has else None
        sel = self._selected()
        name = Path(self.scan_path).name if self.scan_path else ""
        self.card.pic.setPixmap(icon("tooth" if name else "plus", theme.ACCENT_HOVER if name else theme.MUTED).pixmap(22, 22))
        self.card.show_text(t("arch.title"), name or t("arch.add"), name)
        self.card.setEnabled(free)
        self.btn_new.setVisible(self.scan is not None); self.btn_new.setEnabled(free)
        shown = self.scan is not None and not self._adding
        self.box_found.setVisible(self.scan is not None and (free or bool(self.found)))
        self.lst.setVisible(bool(self.found))
        self.btn_add.setEnabled(free and bool(self.entries)); self.btn_add.setChecked(self._adding)
        self.btn_rm.setVisible(has and shown); self.btn_rm.setEnabled(free)
        self.lb_info.setVisible(shown and bool(self.lb_info.text()))
        self.cb_length.setVisible(shown and self.cb_length.count() > 1); self.cb_length.setEnabled(free)
        self.btn_ok.setVisible(shown and has and unsure(f)); self.btn_ok.setEnabled(free)
        self.btn_model.setVisible(shown and has); self.btn_model.setEnabled(free)
        self.box_new.setVisible(shown and has); self.box_new.setEnabled(free)
        todo = [x for x in sel if not self._is_new(x)]
        self.btn_swap.setVisible(shown and has)
        self.btn_swap.setEnabled(free and self.new_entry is not None and bool(todo))
        self.btn_swap.setText("  " + (t("btn.swap.n", n=len(sel)) if len(sel) > 1 else t("btn.swap")))
        main = bool(todo) or not self.swaps  # um botão em destaque por vez: trocar e, depois, salvar
        self.btn_swap.setObjectName("accent" if main else "")
        self.btn_swap.setIcon(icon("compare", "white" if main else theme.TEXT))
        self.btn_swap.style().unpolish(self.btn_swap); self.btn_swap.style().polish(self.btn_swap)
        self.btn_undo.setVisible(shown and any(x.index in self.swaps for x in sel)); self.btn_undo.setEnabled(free)
        self.btn_export.setVisible(shown and bool(self.swaps)); self.btn_export.setEnabled(free)
        self.status.setVisible(bool(self.status.text()))
        self.btn_lib.setVisible(self.scan is None); self.btn_lib.setEnabled(free)
        self.legend.setVisible(self.btn_heat.isChecked() and any(x.index not in self.swaps for x in self.found))
        self.btn_close.setEnabled(has); self.btn_before.setEnabled(bool(self.found)); self.btn_heat.setEnabled(bool(self.found))
        self.btn_ghost.setEnabled(bool(self.found)); self.btn_gum.setChecked(self.gum is not None and self.btn_gum.isChecked())

    def _is_new(self, f) -> bool:
        """Este scanbody já está trocado pelo modelo escolhido."""
        sw = self.swaps.get(f.index)
        return sw is not None and self.new_entry is not None and sw.new.key == self.new_entry.key

    def _say(self, text: str, color: str = theme.MUTED):
        self.status.setText(f"<span style='color:{color}'>{text}</span>".replace("_", "_\u200b") if text else "")
        self.status.setVisible(bool(text))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        low = self.height() < 760  # notebook: o cartão do modelo novo encolhe para tudo caber no painel
        if low != self._low:
            self._low = low
            self.card.setFixedHeight(42 if low else 58)
            self.card_new.setFixedHeight(66 if low else 112)
            self.card_new.name.setWordWrap(not low)
            self._choose(self.new_entry)

    # ---------- biblioteca ----------
    def refresh_library(self):
        """Chamado depois de instalar/remover bibliotecas."""
        self.root = Path(self.settings.value("scanbody/root", "") or default_root())
        self._refresh_lib_label()

    def _refresh_lib_label(self):
        root = self.root
        if not root.is_dir():
            self.btn_lib.setText("  " + t("lib.missing"))
            return

        def show(n):
            if self.root == root:
                self.btn_lib.setText("  " + t("lib.label", name=root.name, n=n))

        # lê a biblioteca fora da tela (leva ~1 s com muitas): a janela não trava
        start_task(self, disposable(lambda progress: len(scan_library(root))), on_done=show, on_fail=lambda _tb: None)

    def choose_root(self):
        d = QFileDialog.getExistingDirectory(self, t("dlg.libfolder"), str(self.root))
        if d:
            self.root = Path(d)
            self.settings.setValue("scanbody/root", d)
            self._refresh_lib_label()

    # ---------- arquivo ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open_files([u.toLocalFile() for u in e.mimeData().urls()])

    def _filter(self) -> str:
        return f"{t('dlg.meshes')} ({' '.join(f'*{x}' for x in sorted(SUPPORTED_MESH_EXTENSIONS))})"

    def browse(self):
        start = str(Path(self.scan_path).parent) if self.scan_path else ""
        path, _ = QFileDialog.getOpenFileName(self, t("dlg.open"), start, self._filter())
        if path:
            self.open_files([path])

    def open_files(self, files):
        files = [f for f in files if Path(f).suffix.lower() in SUPPORTED_MESH_EXTENSIONS]
        if not files:
            QMessageBox.information(self, t("dlg.file"), t("dlg.badfile"))
            return
        if self._busy or not self._discard():
            return
        # vários de uma vez: o escaneado com os scanbodies costuma dizer isso no nome
        self.start(next((f for f in files if "scan" in Path(f).stem.lower() and "body" in Path(f).stem.lower()), files[0]))

    def _discard(self) -> bool:
        return not self.unsaved() or QMessageBox.question(
            self, t("dlg.discard.title"), t("dlg.discard")) == QMessageBox.Yes

    def new_swap(self):
        """Limpa a arcada atual e volta para a área de arrastar."""
        if not self._busy and self._discard():
            self._reset()
            self.stack.setCurrentIndex(PAGE_DROP)
            self._update()

    def _reset(self):
        self._stop_adding()
        self.scan = self.gum = self._drop_key = self._painted = None
        self.scan_path = ""
        self.found, self.current, self.new_entry = [], -1, None
        self.swaps.clear(); self._compat.clear()
        self._dirty = self._before = False
        self.btn_gum.setChecked(False)
        self._fill_list()
        self.lb_info.setText(""); self.cb_length.clear(); self._say("")
        self.plotter.clear()

    def start(self, path):
        self._reset()
        self.scan_path = str(path)
        self._loading(t("loading.title"), Path(path).name)
        start_task(self, _work, path, str(self.root), on_done=self._done, on_fail=self._open_fail,
                   on_progress=self._on_progress)

    def _loading(self, title, sub="", busy: bool = False):
        self._busy = True
        self.bar.setRange(0, 0 if busy else 100); self.bar.setValue(0)
        self.lb_load.setText(title); self.lb_load_sub.setText(sub)
        self.stack.setCurrentIndex(PAGE_LOADING)
        self._update()

    def _on_progress(self, m: str):
        self.lb_load_sub.setText(progress_text(m))
        key, *a = m.split("|")
        pct = {"loading.arch": 3, "loading.lib": 8, "loading.search": 10}.get(key)
        if key == "loading.compare" and len(a) == 3:
            pct = 10 + int(85 * (int(a[0]) - 1) / max(1, int(a[1])))
        if pct is not None:
            self.bar.setValue(max(self.bar.value(), pct))

    def _idle(self):
        self._busy = False
        self.stack.setCurrentIndex(PAGE_VIEW if self.scan is not None else PAGE_DROP)

    def _error(self, title: str, tb: str):
        last = (str(tb).strip().splitlines() or [""])[-1]
        box = QMessageBox(QMessageBox.Critical, title, re.sub(r"^[\w.]+(Error|Exception): ", "", last), QMessageBox.Ok, self)
        box.setDetailedText(str(tb)[-4000:])
        box.exec()

    def _open_fail(self, tb):
        self._reset(); self._idle(); self._update()
        self._error(t("dlg.error"), tb)

    def _fail(self, tb):
        self._idle(); self._update()
        self._error(t("dlg.error"), tb)

    def _done(self, r):
        self.scan, self.entries, self.found = r["scan"], r["entries"], r["found"]
        self._idle()
        self._scene(reset=True)
        if self.found:
            self._fill_list(0)
            self._select_like(self.found[0])
            return
        key, color = ("empty", theme.WARN) if not self.entries else ("nofound", theme.DANGER)
        self.lb_info.setText(self._phrase(t(key + ".title"), color, t(key + ".body", n=len(self.entries))
                                          if self.entries else t("empty.body")))
        self._update()

    # ---------- lista ----------
    @staticmethod
    def _phrase(title: str, color: str, sub: str = "") -> str:
        return f"<span style='color:{color}; font-size:12pt; font-weight:600'>{title}</span>" \
            + (f"<br><span style='color:{theme.MUTED}'>{sub}</span>" if sub else "")

    def _dress(self, item: QListWidgetItem, f: Found):
        sw = self.swaps.get(f.index)
        item.setText(f"{t('sb.n', n=f.index + 1)}\n" + (f"→ {pretty(sw.new)}" if sw else pretty(f.entry)))
        item.setToolTip(pretty(f.entry) + (f"\n→ {pretty(sw.new)}" if sw else ""))
        color = theme.WARN if unsure(f) else theme.ACCENT if sw else _quality(f)[1]
        pm = QPixmap(24, 24); pm.fill(Qt.transparent); pm.setDevicePixelRatio(2)
        p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing); p.setPen(Qt.NoPen); p.setBrush(QColor(color))
        p.drawEllipse(1, 1, 10, 10); p.end()
        ic = QIcon(pm); ic.addPixmap(pm, QIcon.Selected)
        item.setIcon(ic)

    def _fill_list(self, row: int = -1):
        self.lst.blockSignals(True)
        self.lst.clear()
        for f in self.found:
            item = QListWidgetItem(); self._dress(item, f); self.lst.addItem(item)
        self._fit_list()
        self.lst.setCurrentRow(min(row, len(self.found) - 1))
        self.lst.blockSignals(False)
        self.select(self.lst.currentRow())

    def _dress_all(self):
        for i, f in enumerate(self.found):
            self._dress(self.lst.item(i), f)

    def _selected(self) -> list:
        rows = sorted(self.lst.row(i) for i in self.lst.selectedItems())
        return [self.found[r] for r in rows if r < len(self.found)] or \
            ([self.found[self.current]] if 0 <= self.current < len(self.found) else [])

    def _select_like(self, f: Found):
        """Marca juntos os scanbodies que servem no mesmo implante que `f`: o caso comum é trocar todos de uma vez."""
        mine = self._fits(f)
        self.lst.blockSignals(True)
        for i, o in enumerate(self.found):
            both = self._fits(o)
            self.lst.item(i).setSelected(o is f or 2 * len(mine & both) > max(len(mine), len(both)))
        self.lst.blockSignals(False)
        self._selection_changed()

    def _fits(self, f: Found) -> set:
        """Chaves dos modelos que podem entrar no lugar deste (mesma conexão)."""
        if id(f) not in self._compat:
            self._compat[id(f)] = {e.key for e in compatible_many(f.equivalents or [f.entry], self.entries)}
        return self._compat[id(f)]

    def _row_changed(self, row: int):
        self.select(row)

    def _selection_changed(self):
        if self._busy:
            return
        self._hint()
        self._colors()
        self._update()

    def select(self, row: int):
        """Mostra o scanbody da linha `row`: o que é, se dá para confiar e o que entra no lugar."""
        self.current = row
        f = self.found[row] if 0 <= row < len(self.found) else None
        self.cb_length.clear()
        if f is None:
            self.lb_info.setText("")
            self._update()
            return
        text, color = _quality(f)
        names = list(dict.fromkeys(pretty(e) for e in (f.equivalents or [f.entry])))
        others = [n for n in names if n != pretty(f.entry)]
        sub = f"{pretty(f.entry)} · {family_name(f.entry)}"
        self.lb_info.setText(self._phrase(text, color, sub))
        self.lb_info.setToolTip(t("same.shape", names="; ".join(others[:12])) if others else "")
        if not getattr(f, "confirmed", False):
            for e in lengths(f):
                self.cb_length.addItem(f"{t('tip.height', h=_n(e.height, 1))} · {pretty(e)}", e.key)
            self.cb_length.setCurrentIndex(self.cb_length.findData(f.entry.key))
        sw = self.swaps.get(f.index)
        self._choose(sw.new if sw else self._suggest(f))
        self._bodies()

    def _suggest(self, f: Found) -> ScanbodyEntry | None:
        """O que entra no lugar: o que já estava escolhido, se serve; senão o último usado que serve. Sem nenhum, quem
        escolhe é o usuário: o programa não sugere uma marca por conta própria."""
        fits = self._fits(f)
        if self.new_entry is not None and self.new_entry.key in fits:
            return self.new_entry
        by_key = {e.key: e for e in self.entries if e.key in fits}
        recent = self.settings.value("scanbody/recent", []) or []
        for k in [recent] if isinstance(recent, str) else recent:
            if k in by_key:
                return by_key[k]
        return None

    def _choose(self, e: ScanbodyEntry | None):
        self.new_entry = e
        if e is None:
            self.card_new.pic.setPixmap(icon("plus", theme.MUTED).pixmap(22, 22))
            self.card_new.show_text(t("model.choose"), "")
        else:
            try:
                pm = preview_pixmap(e)
                pm = QPixmap(pm)
                pm.setDevicePixelRatio(3.7 if self._low else 2.2)
                self.card_new.pic.setPixmap(pm)
            except Exception:  # noqa: BLE001  (sem a imagem, o resto continua funcionando)
                self.card_new.pic.setPixmap(icon("cylinder", theme.MUTED).pixmap(28, 28))
            self.card_new.show_text(pretty(e), f"{family_name(e)} · {t('tip.height', h=_n(e.height, 1))}")
        self._hint()
        self._update()

    def _hint(self):
        """Avisa quando o modelo escolhido não é da mesma conexão de algum dos selecionados."""
        sel, text, color = self._selected(), "", theme.MUTED
        if sel and self.new_entry is None:
            text = "" if self._fits(sel[0]) else t("none.compat")
        elif sel:
            wrong = [f for f in sel if self.new_entry.key not in self._fits(f)]
            if wrong:
                text, color = t("swap.other", names=", ".join(t("sb.n", n=f.index + 1) for f in wrong)), theme.WARN
        self.lb_hint.setText(f"<span style='color:{color}'>{text}</span>" if text else "")
        self.lb_hint.setVisible(bool(text))

    def _renumber(self):
        """Numera da esquerda para a direita e leva as trocas já feitas junto."""
        if len(self.found) > 1:
            pos = np.array([f.matrix[:3, 3] for f in self.found])
            _, _, vt = np.linalg.svd(pos - pos.mean(0), full_matrices=False)
            self.found = [self.found[i] for i in np.argsort(pos @ vt[0])]
        for k, f in enumerate(self.found):
            f.index = k
        self.swaps = {sw.found.index: sw for sw in self.swaps.values() if any(sw.found is x for x in self.found)}

    # ---------- clique no 3D ----------
    def eventFilter(self, obj, ev):
        area = getattr(self, "area", None)
        if area is not None and area.on and obj is self.plotter.interactor:
            if ev.type() == QEvent.Resize:
                area.place()
            if area.event(ev):
                return True
        return super().eventFilter(obj, ev)

    def _event_xy(self):
        # o observador recebe o estilo de interação (giro), não o interactor: a posição vem do interactor
        return tuple(self.plotter.iren.interactor.GetEventPosition())

    def _on_press(self, _obj, _ev):
        self._press_xy = self._event_xy()

    def _on_release(self, _obj, _ev):
        p0, self._press_xy = self._press_xy, None
        if p0 is None or self._adding or self._busy or not self.found:
            return
        x, y = self._event_xy()
        if abs(x - p0[0]) + abs(y - p0[1]) > 4:  # foi um giro, não um clique
            return
        import vtk
        picker = vtk.vtkCellPicker(); picker.SetTolerance(0.0005)
        if picker.Pick(x, y, 0, self.plotter.renderer):
            self._clicked_3d(np.asarray(picker.GetPickPosition(), float))

    def _clicked_3d(self, pos):
        """Clique no 3D em cima de um scanbody = selecionar na lista (Ctrl soma à seleção)."""
        best, bd = None, 1.2
        for f in self.found:
            sw = self.swaps.get(f.index)
            m, e = (sw.matrix, sw.new) if sw else (f.matrix, f.entry)
            local = (pos - m[:3, 3]) @ m[:3, :3]
            d = float(np.linalg.norm(np.asarray(e.mesh.vertices) - local, axis=1).min())
            if d < bd:
                best, bd = f, d
        if best is None:
            return
        item = self.lst.item(best.index)
        if QApplication.keyboardModifiers() & Qt.ControlModifier:
            item.setSelected(not item.isSelected())
        else:
            self.lst.setCurrentItem(item)

    # ---------- adicionar, remover, corrigir o modelo ----------
    def toggle_add_mode(self, on: bool):
        if on and self.scan is not None and not self._busy:
            self._adding = True
            self._say("")
            self.area.start()
        else:
            self._stop_adding()
        self._update()

    def _stop_adding(self):
        if self._adding:
            self._adding = False
            self.area.stop()
            self.set_click_picking(False)

    def set_click_picking(self, on: bool):
        """Liga/desliga o clique que escolhe o ponto da arcada (na pintura ele fica desligado)."""
        try:
            self.plotter.disable_picking()
        except Exception:  # noqa: BLE001
            pass
        if on:
            self.plotter.enable_surface_point_picking(callback=self._picked, show_message=False, show_point=False,
                                                      left_clicking=True)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self._adding:
            self._stop_adding(); self._update()
        elif e.key() == Qt.Key_Delete and not self._adding and self.lst.hasFocus():
            self.remove_selected()
        else:
            super().keyPressEvent(e)

    def _picked(self, point):
        if point is not None and not self._busy and self.scan is not None:
            self._painted = None
            self._search(find_at, np.asarray(point, float))

    def search_area(self):
        """Botão da pintura: procura um scanbody só na área pintada."""
        if not self._busy and self.scan is not None and self.area.mask is not None and self.area.mask.any():
            self._painted = self.area.mask.copy()
            self._search(find_in_area, self._painted)

    def _search(self, find, where):
        self._stop_adding()
        self._loading(t("loading.add"), Path(self.scan_path).name, busy=True)
        start_task(self, _search_work, find, self.scan, self.entries, where, [f.entry for f in self.found],
                   len(self.found), on_done=self._add_done, on_fail=self._fail)

    def _add_done(self, f):
        self._idle()
        if f is None:
            self._update()
            QMessageBox.information(self, t("btn.add"), t("area.none" if self._painted is not None else "add.none"))
            self._adding = True  # a área volta pintada: dá para corrigir e tentar de novo
            self.area.start(self._painted)
        elif any(np.linalg.norm(f.matrix[:3, 3] - o.matrix[:3, 3]) < 3.0 for o in self.found):
            QMessageBox.information(self, t("btn.add"), t("add.already"))
        else:
            self.found.append(f)
            self._renumber()
            self._scene()
            self._fill_list(next(i for i, x in enumerate(self.found) if x is f))
        self._update()

    def remove_selected(self):
        """Tira da lista os selecionados (achados que não são scanbody): voltam a ser parte da arcada."""
        gone = self._selected()
        if self._busy or not gone:
            return
        row = self.current
        self.found = [f for f in self.found if all(f is not g for g in gone)]
        self._renumber()
        self._dirty = bool(self.swaps)
        self._scene()
        self._fill_list(min(row, len(self.found) - 1))

    def confirm(self):
        """O usuário conferiu: o modelo e o comprimento dos selecionados estão certos."""
        for f in self._selected():
            f.confirmed = True
        self._dress_all()
        self.select(self.current)

    def _length_chosen(self, _i):
        entry = next((e for e in self.entries if e.key == self.cb_length.currentData()), None)
        if entry is None or not (0 <= self.current < len(self.found)):
            return
        me = self.found[self.current]
        if entry.key == me.entry.key:
            self.confirm()
            return
        self._refit([f for f in self._selected() if any(e.key == entry.key for e in f.equivalents)] or [me], entry)

    def change_model(self):
        sel = self._selected()
        if self._busy or not sel:
            return
        dlg = ModelPicker(self.entries, self.found[self.current].entry, self)
        entry = next((e for e in self.entries if e.key == dlg.chosen()), None) if dlg.exec() == QDialog.Accepted else None
        dlg.deleteLater()
        if entry is not None:
            self._refit(sel, entry)

    def _refit(self, founds, entry):
        self._loading(t("loading.refit"), pretty(entry), busy=True)
        start_task(self, _refit_work, self.scan, founds, entry, self.entries, on_done=self._refit_done, on_fail=self._fail)

    def _refit_done(self, pairs):
        self._idle()
        reset = False
        for old, nf in pairs:
            row = next((i for i, x in enumerate(self.found) if x is old), None)
            if row is not None and nf is not None:
                reset |= self.swaps.pop(old.index, None) is not None
                self.found[row] = nf
        chosen = {id(nf) for _, nf in pairs}
        self._scene()
        self._fill_list(self.current)
        self.lst.blockSignals(True)
        for i, f in enumerate(self.found):
            if id(f) in chosen:
                self.lst.item(i).setSelected(True)
        self.lst.blockSignals(False)
        self._selection_changed()
        if reset:
            self._say(t("model.swapreset"), theme.WARN)
        if any(nf is None for _, nf in pairs):
            QMessageBox.information(self, t("btn.model"), t("model.fail"))

    # ---------- troca ----------
    def pick_swap_model(self):
        if not (0 <= self.current < len(self.found)):
            return
        fits = self._fits(self.found[self.current])
        rec = sorted((e for e in self.entries if e.key in fits), key=lambda e: (e.manufacturer.lower(), e.name.lower()))
        dlg = ModelPicker(self.entries, self.new_entry, self, recommended=rec, note="")
        dlg.setWindowTitle(t("panel.swapto"))
        if dlg.exec() == QDialog.Accepted:
            e = next((x for x in self.entries if x.key == dlg.chosen()), None)
            if e is not None:
                self._choose(e)
        dlg.deleteLater()

    def do_swap(self):
        new, sel = self.new_entry, self._selected()
        if new is None or self._busy or not sel:
            return
        for f in sel:
            self.swaps[f.index] = make_swap(self.scan, f, new)
        recent = self.settings.value("scanbody/recent", []) or []
        recent = [recent] if isinstance(recent, str) else list(recent)
        self.settings.setValue("scanbody/recent", [new.key] + [k for k in recent if k != new.key][:11])
        self._changed_swaps()
        moved = [c for c in (check_swap(f, self.swaps[f.index]) for f in sel) if not c.ok]
        if moved:
            self._say(t("check.bad.body", d=_n(max(c.platform_shift for c in moved), 3)), theme.DANGER)

    def undo_swap(self):
        for f in self._selected():
            self.swaps.pop(f.index, None)
        self._changed_swaps()

    def _changed_swaps(self):
        self._dirty = bool(self.swaps)
        self._say("")
        self._dress_all()
        self._bodies()
        self._update()

    # ---------- salvar ----------
    def export(self):
        if self.scan is None or not self.swaps or self._busy:
            return
        doubt = [t("sb.n", n=f.index + 1) for f in self.found if f.index in self.swaps and unsure(f)]
        if doubt and QMessageBox.question(self, t("save.title"), t("save.doubt", names=", ".join(doubt))) != QMessageBox.Yes:
            return
        src = Path(self.scan_path)
        ext = src.suffix.lower() if src.suffix.lower() in (".stl", ".ply") else ".stl"
        kinds = {".stl": "STL (*.stl)", ".ply": "PLY (*.ply)"}
        path, _ = QFileDialog.getSaveFileName(self, t("save.title"), str(src.with_name(f"{src.stem} - {t('save.suffix')}{ext}")),
                                              ";;".join(kinds.values()), kinds[ext])
        if not path:
            return
        if Path(path).suffix.lower() not in kinds:
            path += ext
        if Path(path).resolve() == src.resolve():  # o escaneamento original nunca é substituído
            QMessageBox.warning(self, t("save.title"), t("save.original"))
            return
        self._saved_doubt = doubt
        self._loading(t("loading.saving"), Path(path).name, busy=True)
        start_task(self, _save_work, self.scan, list(self.swaps.values()), path, on_done=self._saved, on_fail=self._save_fail)

    def _save_fail(self, tb):
        self._idle(); self._update()
        self._error(t("save.title"), tb)

    def _saved(self, res):
        self._idle()
        self._dirty = False
        head = f"✔ {t('saved.title')}: {Path(res['path']).name}<br>"
        if self._saved_doubt:  # sem o modelo confirmado, não dá para garantir a profundidade
            self._say(f"{head}{t('q.unsure')}: {', '.join(self._saved_doubt)}", theme.WARN)
        else:
            self._say(head + t("saved.ok"), theme.OK)
        self._update()

    # ---------- cena ----------
    def _scene(self, reset: bool = False):
        """A arcada sem os scanbodies. Só é refeita quando muda o que sai dela: selecionar e trocar mexem só nas peças."""
        pl = self.plotter
        if self.scan is None:
            return
        faces = np.asarray(self.scan.faces)
        drop = np.zeros(len(faces), bool)
        for f in self.found:
            drop |= f.removed
        key = np.packbits(drop).tobytes()
        if reset:
            pl.clear(); pl.enable_lightkit()  # clear() remove as luzes
        if reset or key != self._drop_key:
            self._drop_key = key
            v = np.asarray(self.scan.vertices)
            for name, part in (("scan", faces[~drop]), ("ghost", faces[drop])):
                pl.remove_actor(name, render=False)
                if not len(part):
                    continue
                mesh = pv.PolyData.from_regular_faces(v, part)
                mesh.point_data.active_normals = np.asarray(self.scan.vertex_normals, np.float32)
                if name == "scan":
                    mesh.point_data["rgb"] = np.tile(SCAN_COLOR, (mesh.n_points, 1))
                    a = pl.add_mesh(mesh, scalars="rgb", rgb=True, name=name, render=False, reset_camera=False, **LOOK)
                else:
                    a = pl.add_mesh(mesh, color="#d9d4c8", name=name, render=False, reset_camera=False, **LOOK)
                a.prop.interpolation = "phong"
        self._bodies(render=False)
        if reset:
            self._look_top()
        else:
            pl.render()

    def _bodies(self, render: bool = True):
        """As peças: a achada (com o mapa do encaixe) ou, se trocada, a nova."""
        pl = self.plotter
        if self.scan is None:
            return
        for n in [n for n in pl.actors if str(n).startswith("body")]:
            pl.remove_actor(n, render=False)
        opts = dict(render=False, reset_camera=False)
        self._parts = {}
        for f in self.found:
            sw = self.swaps.get(f.index)
            if sw is not None:
                m = sw.new.mesh.copy(); m.apply_transform(sw.matrix)
                self._parts[f.index] = _poly(m, NEW_COLOR)
            elif f.heat_mesh is not None:
                self._parts[f.index] = _poly(f.heat_mesh, NEW_COLOR)
        for i, mesh in self._parts.items():
            pl.add_mesh(mesh, scalars="rgb", rgb=True, name=f"body{i}", **opts, **LOOK)
        self._colors(render=False)
        self._visibility(render=render)

    def _colors(self, render: bool = True):
        """Seleção ou mapa mudou: troca só a cor das peças."""
        sel = {f.index for f in self._selected()}
        for f in self.found:
            sw = self.swaps.get(f.index)
            mesh = self._parts.get(f.index)
            if mesh is None:
                continue
            col = fit_colors(f.distances, HEAT_MAX) if sw is None and self.btn_heat.isChecked() else NEW_COLOR
            col = np.asarray(_tint(col) if f.index in sel else col)
            if col.max() <= 1.0:
                col = col * 255
            mesh.point_data["rgb"] = np.broadcast_to(col[..., :3], (mesh.n_points, 3)).astype(np.uint8)
        if render:
            self.plotter.render()

    def _visibility(self, render: bool = True):
        """Antes (o escaneamento como veio), a malha original por cima e o escaneamento da gengiva."""
        for name, a in self.plotter.actors.items():
            name = str(name)
            if name == "ghost":
                a.SetVisibility(self._before or self.btn_ghost.isChecked())
                a.prop.opacity = 1.0 if self._before else 0.35
            elif name.startswith("body"):
                a.SetVisibility(not self._before)
            elif name == "gum":
                a.SetVisibility(self.btn_gum.isChecked() and not self._before)
        if render:
            self.plotter.render()

    def _hold(self, on: bool):
        self._before = on
        self._visibility()

    def _look_top(self):
        """Vista oclusal, com a arcada inteira no quadro."""
        if self.scan is None:
            return
        up = estimate_up(self.scan)
        if self.found:  # os scanbodies dizem para que lado é "para cima"
            mean = np.mean([f.matrix[:3, 2] for f in self.found], axis=0)
            up = up if up @ mean >= 0 else -up
        cam = self.plotter.camera
        side = np.asarray(cam.up, float)
        side = side - up * float(side @ up)
        if np.linalg.norm(side) < 0.2:
            side = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1.0])
        ctr = np.asarray(self.scan.bounds).mean(0)
        self.plotter.camera_position = [tuple(ctr + up * 100.0), tuple(ctr), tuple(side / np.linalg.norm(side))]
        self.plotter.reset_camera(bounds=self.scan.bounds.T.ravel())
        self.plotter.camera.zoom(1.25)
        self.plotter.render()

    def _look_close(self):
        """De perto e de lado no scanbody selecionado, vendo pelo lado de fora da arcada."""
        if not (0 <= self.current < len(self.found)):
            return
        f = self.found[self.current]
        axis = f.matrix[:3, 2]
        top = f.matrix[:3, 3] + axis * (f.entry.platform_z + 0.6 * f.entry.height)
        out = top - np.asarray(self.scan.vertices).mean(0)
        out = out - axis * float(out @ axis)
        out = out / np.linalg.norm(out) if np.linalg.norm(out) > 1e-3 else f.matrix[:3, 0]
        look = out + 0.8 * axis
        self.plotter.camera_position = [tuple(top + look / np.linalg.norm(look) * 45.0), tuple(top), tuple(axis)]
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # ---------- escaneamento da gengiva (só para conferir) ----------
    def _gum_clicked(self, on: bool):
        if self.gum is not None:
            self._visibility()
            return
        self.btn_gum.setChecked(False)
        if on:
            self.load_gum()

    def load_gum(self):
        """Escaneamento só da gengiva (sem os scanbodies), no mesmo referencial do scanner: para conferir se o
        implante ficou no lugar. Só aparece na tela; não entra no arquivo salvo."""
        if self._busy or self.scan is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, t("btn.gum"), str(Path(self.scan_path).parent), self._filter())
        if not path:
            return
        self._loading(t("loading.arch"), Path(path).name, busy=True)
        start_task(self, disposable(lambda progress: _open_scan(path)), on_done=self._gum_done, on_fail=self._fail)

    def _gum_done(self, mesh):
        self._idle()
        self.gum = mesh
        pm = pv.PolyData.from_regular_faces(np.asarray(mesh.vertices), np.asarray(mesh.faces))
        pm.point_data.active_normals = np.asarray(mesh.vertex_normals, np.float32)
        self.plotter.add_mesh(pm, color="#e7a9a4", opacity=0.55, name="gum", render=False, reset_camera=False)
        self.btn_gum.setChecked(True)
        self._visibility()
        self._update()

    def unsaved(self) -> bool:
        """Há trocas feitas e ainda não exportadas (o Scope pergunta antes de refazer as telas)."""
        return self._dirty

    def shutdown(self):
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()  # sem esperar: a janela fecha na hora (ver widgets.finish_tasks)
        self.plotter.close()


def link_pages(views: dict) -> None:
    """Liga as telas do módulo (ver o "link" do manifesto): uma biblioteca nova já vale na troca."""
    if "libs" in views and "swap" in views:
        views["libs"].changed.connect(views["swap"].refresh_library)

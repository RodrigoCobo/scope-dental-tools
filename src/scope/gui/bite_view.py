"""Módulo de ajuste oclusal: as duas arcadas são soltas na tela e a oclusão sai sozinha (`bitefit.fit_bite`), em arcada
inteira, hemiarcada ou uma de cada. Scanbodies no escaneamento ficam fora do cálculo sem perguntar nada. A tela diz se
dá para confiar ou se há outra posição para comparar, deixa afinar a altura, exporta as arcadas encaixadas e gera o
relatório de antes e depois (`bite_report`)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLineEdit, QLabel, QMessageBox, QPushButton, QSlider,
    QStackedWidget, QVBoxLayout, QWidget,
)
from pyvistaqt import QtInteractor

from ..colors import BASE_LOWER, BASE_UPPER, proximity_colors
from ..i18n import num, t
from ..meshes import SUPPORTED_MESH_EXTENSIONS, load_mesh, save_mesh
from . import theme
from .art_dock import touch_marks
from .bite_art import BiteArt
from .bite_paint import BitePaint
from .icons import icon
from .widgets import DropZone, LoadingRing, disposable, round_button, start_task

PAGE_DROP, PAGE_LOADING, PAGE_VIEW, PAGE_PAINT = range(4)
PENETRATION = 0.05  # mm: profundidade dos contatos; a cor do mapa usa a mesma medida
PROXIMITY_RANGE = 0.2  # mm: até onde vai a cor do mapa de contato
HEIGHT = 30  # centésimos de mm: curso do ajuste de altura para cada lado
FLIGHT = 0.9  # s: a inferior indo do lugar do arquivo para o encaixe
JAWS = ("upper", "lower")
HEMI = np.radians(185)  # arco menor que isto é hemiarcada: não tem lado direito e esquerdo para comparar

# etapas do cálculo → % do anel
_STEPS = {"bite.step.open": 3, "bite.step.prepare": 15, "bite.step.search": 35,
          "bite.step.candidates": 55, "bite.step.final": 80, "bite.step.map": 90}
_SURE = {"yes": "#36bba9", "check": "#e0a53a"}


def _lift(matrix, axis, mm: float) -> np.ndarray:
    m = np.array(matrix, float)
    m[:3, 3] += np.asarray(axis) * mm
    return m


def _turn(matrix) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(matrix[:3, :3]) - 1) / 2, -1, 1))))


@disposable
def _load_work(todo, progress):
    out = {k: (p, load_mesh(p)) for k, p in todo.items()}
    for _p, mesh in out.values():
        mesh.vertex_normals  # noqa: B018  (guardadas na malha: a tela não para para calcular)
    return out


def _smooth(mesh):
    """Malha para a tela, já com as normais."""
    import pyvista as pv
    pm = pv.PolyData.from_regular_faces(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces))
    pm.point_data.active_normals = np.asarray(mesh.vertex_normals, np.float32)
    return pm


@disposable
def _fit_work(meshes, masks, guess, progress):
    """`_fit` com trocas curtas entre as tarefas: o anel animado e o cálculo dividem o Python sem segurar um ao outro."""
    usual = sys.getswitchinterval()
    sys.setswitchinterval(0.0005)
    try:
        return _fit(meshes, masks, guess, progress)
    finally:
        sys.setswitchinterval(usual)


def _fit(meshes, masks, guess, progress):
    """Encaixe completo. `guess`: o nome dos arquivos não disse qual é a superior; se a oclusão sair com a inferior por
    fora, as duas estão trocadas."""
    from ..bitefit import Contacts, fit_bite
    t0 = time.time()
    up, lo = meshes["upper"], meshes["lower"]
    fit = fit_bite(up, lo, masks, progress=progress)
    if guess and fit.outside > 0.05:
        return {"swap": True}
    contacts = Contacts(up, lo, fit)
    progress("bite.step.map")
    before = _measure(contacts, np.eye(4), up, lo)
    data = dict(upper=up, lower0=lo, fit=fit, contacts=contacts, before=before, seconds=time.time() - t0,
                mode="slide" if masks else "auto",
                hemi=min(a.bend for a in fit.arches.values()) < HEMI)
    data.update(_place_work(data, 0, 0.0))
    return data


def _measure(contacts, matrix, up, lower):
    """(relatório de contatos ou None, distâncias por vértice)."""
    from ..analysis import AnalysisSettings, analyze
    st = AnalysisSettings(target_penetration=PENETRATION)
    fields = contacts.fields(matrix)
    try:
        return analyze(up, lower, st, fields, contacts.frame(matrix))
    except Exception:  # noqa: BLE001  (arcada muito incompleta: sem eixo de simetria para dividir os lados)
        return None, fields


@disposable
def _place_work(data, option, height, progress=lambda msg: None):
    """A inferior na posição `option`, com a altura mudada em `height` mm, e o mapa de contato dela."""
    from types import SimpleNamespace
    fit = data["fit"]
    m = _lift(fit.options[option], fit.axis, height)
    lower = data["lower0"].copy()
    lower.apply_transform(m)
    c = np.asarray(data["lower0"].vertices, float).mean(0)
    res = SimpleNamespace(matrix=m, translation_mm=float(np.linalg.norm(m[:3, :3] @ c + m[:3, 3] - c)),
                          rotation_deg=_turn(m))
    return dict(lower=lower, result=res, option=option, height=height,
                after=_measure(data["contacts"], m, data["upper"], lower))


def _export_work(items, progress):
    for mesh, path in items:
        save_mesh(mesh, path)
    return [p for _m, p in items]


class _ArchCard(QPushButton):
    """Cartão de uma arcada: o nome e o arquivo. Clicar escolhe outro."""

    def __init__(self, title: str):
        super().__init__()
        self.setObjectName("archcard"); self.setFixedHeight(58); self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(
            "QPushButton#archcard { background: rgba(255,255,255,0.045); border: 1px solid rgba(255,255,255,0.09);"
            " border-radius: 12px; } QPushButton#archcard:hover { background: rgba(255,255,255,0.09); }")
        lay = QHBoxLayout(self); lay.setContentsMargins(14, 0, 12, 0); lay.setSpacing(12)
        self.pic = QLabel()
        col = QVBoxLayout(); col.setSpacing(1)
        self.name = QLabel(title); self.name.setStyleSheet("font-weight: 600; background: transparent;")
        self.file = QLabel(""); self.file.setObjectName("muted"); self.file.setStyleSheet("font-size: 8.5pt;")
        col.addStretch(); col.addWidget(self.name); col.addWidget(self.file); col.addStretch()
        lay.addWidget(self.pic); lay.addLayout(col, 1)
        for w in (self.pic, self.name, self.file):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)

    def show_file(self, path: str):
        self.pic.setPixmap(icon("tooth" if path else "plus", theme.ACCENT_HOVER if path else theme.MUTED).pixmap(22, 22))
        name = Path(path).name if path else t("bite.add")
        self.file.setText(self.file.fontMetrics().elidedText(name, Qt.ElideMiddle, 210))
        self.setToolTip(name if path else "")


class BiteView(QWidget):
    """Tela do módulo. `back` volta ao início."""
    back = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.setAcceptDrops(True)
        self.paths = dict.fromkeys(JAWS, "")
        self.data = None
        self._loaded = {}  # arquivo -> (caminho, malha)
        self._guess = False
        self._named = ("", frozenset())                     # (nome achado nos arquivos, arquivos de onde veio)
        self._ignored = []
        self._busy = False
        self._closing = False

        body = QHBoxLayout(self); body.setContentsMargins(12, 12, 12, 12); body.setSpacing(12)
        self.stack = QStackedWidget()
        self.drop = DropZone(title=t("bite.drop.title"), subtitle=t("bite.drop.sub"))
        self.drop.filesDropped.connect(self.open_files)
        self.drop.clicked.connect(self.browse_both)
        self.stack.addWidget(self.drop)
        self.stack.addWidget(self._loading_page())
        self.stack.addWidget(self._view_page())
        self.paint = BitePaint(self)
        self.stack.addWidget(self.paint)
        body.addWidget(self._panel())
        body.addWidget(self.stack, 1)

        self._show_before, self._show_colors = False, True
        self._opacity, self._only = dict.fromkeys(JAWS, 1.0), "bite"
        self._poly, self._actor = {}, {}
        self._mid = None
        self._pose = np.eye(4)
        self._fly = QTimer(self); self._fly.setTimerType(Qt.PreciseTimer); self._fly.setInterval(16)
        self._fly.timeout.connect(self._fly_step)
        self._later = QTimer(self); self._later.setSingleShot(True); self._later.setInterval(180)
        self._later.timeout.connect(self._height_done)
        self._update()

    # ---------- montagem da tela ----------
    def _loading_page(self) -> QWidget:
        page = QWidget(); ll = QVBoxLayout(page); ll.setAlignment(Qt.AlignCenter); ll.setSpacing(14)
        self.bar = LoadingRing()
        self.lb_load = QLabel(t("bite.working")); self.lb_load.setObjectName("h2"); self.lb_load.setAlignment(Qt.AlignCenter)
        self.lb_load_sub = QLabel(""); self.lb_load_sub.setObjectName("muted"); self.lb_load_sub.setAlignment(Qt.AlignCenter)
        ll.addWidget(self.bar, 0, Qt.AlignCenter); ll.addSpacing(10); ll.addWidget(self.lb_load); ll.addWidget(self.lb_load_sub)
        return page

    def _tool(self, text, ic, tip="", check=False) -> QPushButton:
        b = QPushButton("  " + text); b.setIcon(icon(ic, theme.TEXT)); b.setMinimumHeight(34)
        b.setCursor(Qt.PointingHandCursor); b.setCheckable(check)
        if tip:
            b.setToolTip(tip)
        return b

    def _view_page(self) -> QWidget:
        page = QWidget(); vl = QVBoxLayout(page); vl.setContentsMargins(0, 0, 0, 0); vl.setSpacing(8)
        bar = QHBoxLayout(); bar.setSpacing(6)
        # vista: a oclusão de frente ou só uma arcada, com os contatos virados para quem olha
        self.views, group = {}, QButtonGroup(self)
        for key, name, ic in (("bite", "bite.view.bite", "eye"), ("upper", "bite.upper", "tooth"), ("lower", "bite.lower", "tooth")):
            b = self.views[key] = self._tool(t(name), ic, check=True)
            group.addButton(b); bar.addWidget(b)
            b.clicked.connect(lambda _c=False, k=key: self._look(k))
        self.views["bite"].setChecked(True); self.views["bite"].setToolTip(t("bite.hint"))
        bar.addStretch(1)
        self.btn_art = self._tool(t("bite.art"), "articulator", t("bite.art.tip"), check=True)
        self.btn_art.toggled.connect(self._art_toggled); bar.addWidget(self.btn_art)
        self.btn_before = self._tool(t("bite.hold"), "undo", t("bite.hold.tip"))
        self.btn_before.pressed.connect(lambda: self._set_view(before=True))
        self.btn_before.released.connect(lambda: self._set_view(before=False))
        self.btn_colors = self._tool(t("bite.colors"), "palette", check=True); self.btn_colors.setChecked(True)
        self.btn_colors.toggled.connect(lambda on: self._set_view(colors=on))
        bar.addWidget(self.btn_before); bar.addWidget(self.btn_colors)
        vl.addLayout(bar)
        self.plotter = QtInteractor(page)
        self.plotter.set_background(theme.VIEW_BOTTOM, top=theme.VIEW_TOP)
        self.plotter.enable_anti_aliasing("fxaa")
        vl.addWidget(self.plotter.interactor, 1)
        self.art = BiteArt(self); vl.addWidget(self.art)
        iren = self.plotter.iren
        iren.add_observer("MiddleButtonPressEvent", self._mid_press)
        iren.add_observer("MiddleButtonReleaseEvent", self._mid_release)
        return page

    def _panel(self) -> QFrame:
        pf = QFrame(); pf.setObjectName("panel"); pf.setFixedWidth(320)
        pl = QVBoxLayout(pf); pl.setContentsMargins(14, 12, 14, 14); pl.setSpacing(8)
        head = QHBoxLayout(); head.setSpacing(10)
        b = round_button("back", white=False, size=36); b.setToolTip(t("nav.home")); b.clicked.connect(self.back)
        ttl = QLabel(t("bite.title")); ttl.setObjectName("h2"); ttl.ensurePolished()
        if ttl.sizeHint().width() > 196:                   # nome comprido (russo): letra menor em vez de cortar
            ttl.setStyleSheet(f"font-size: {max(9.5, 14 * 190 / ttl.sizeHint().width()):.1f}pt;")
        self.btn_new = QPushButton(); self.btn_new.setIcon(icon("plus", theme.TEXT)); self.btn_new.setFixedSize(34, 34)
        self.btn_new.setToolTip(t("bite.new")); self.btn_new.setCursor(Qt.PointingHandCursor)
        self.btn_new.setStyleSheet("padding: 0;")
        self.btn_new.clicked.connect(self.new)
        head.addWidget(b); head.addWidget(ttl, 1); head.addWidget(self.btn_new)
        pl.addLayout(head); pl.addSpacing(8)

        self.cards = {}
        for key in JAWS:
            c = self.cards[key] = _ArchCard(t(f"bite.{key}"))
            c.clicked.connect(lambda _c=False, k=key: self.browse(k))
            pl.addWidget(c)
        self.patient = QLineEdit(); self.patient.setPlaceholderText(t("bite.patient.ph")); self.patient.setMinimumHeight(34); self.patient.setToolTip(t("bite.patient.tip"))
        pl.insertWidget(pl.count() - len(JAWS), self.patient)
        self.btn_swap = self._link(t("bite.swap"), "rerun"); self.btn_swap.clicked.connect(self.swap)
        pl.addWidget(self.btn_swap)
        pl.addSpacing(8)

        # resultado: dá para confiar? outra posição e altura
        self.lb_sure = QLabel(""); self.lb_sure.setWordWrap(True); self.lb_sure.setTextFormat(Qt.RichText)
        pl.addWidget(self.lb_sure)
        self.btn_other = self._tool("", "compare", t("bite.other.tip")); self.btn_other.clicked.connect(self.other)
        pl.addWidget(self.btn_other)
        self.box_height = QWidget(); hl = QVBoxLayout(self.box_height); hl.setContentsMargins(0, 10, 0, 0); hl.setSpacing(4)
        row = QHBoxLayout(); a = QLabel(t("bite.height"))
        self.lb_height = QLabel(""); self.lb_height.setObjectName("muted"); self.lb_height.setAlignment(Qt.AlignRight)
        row.addWidget(a); row.addWidget(self.lb_height, 1); hl.addLayout(row)
        self.sl_height = QSlider(Qt.Horizontal); self.sl_height.setRange(-HEIGHT, HEIGHT)
        self.box_height.setToolTip(t("bite.height.tip"))
        self.sl_height.valueChanged.connect(self._height_moved)
        hl.addWidget(self.sl_height)
        pl.addWidget(self.box_height)
        pl.addStretch()
        self.status = QLabel(""); self.status.setObjectName("muted"); self.status.setWordWrap(True)
        pl.addWidget(self.status)
        self.btn_paint = self._link(t("bite.paint.again"), "paintbrush", t("bite.paint.tip"))
        self.btn_paint.clicked.connect(self.start_paint)
        pl.addWidget(self.btn_paint)
        self.btn_report = self._tool(t("bite.report"), "report"); self.btn_report.setMinimumHeight(38)
        self.btn_report.clicked.connect(self.report)
        pl.addWidget(self.btn_report)
        self.btn_save = QPushButton("  " + t("bite.export")); self.btn_save.setIcon(icon("save", "white"))
        self.btn_save.clicked.connect(self.save)
        # no lugar de exportar, enquanto não há resultado ou durante a pintura
        self.btn_run = QPushButton(t("bite.run")); self.btn_run.clicked.connect(self.run)
        for b in (self.btn_save, self.btn_run):
            b.setObjectName("accent"); b.setMinimumHeight(44); b.setCursor(Qt.PointingHandCursor)
            pl.addWidget(b)
        return pf

    def _link(self, text, ic, tip="") -> QPushButton:
        """Botão discreto, sem moldura."""
        b = self._tool(text, ic, tip); b.setIcon(icon(ic, theme.MUTED))
        b.setStyleSheet(f"QPushButton {{ background: transparent; border: none; color: {theme.MUTED}; }}"
                        f" QPushButton:hover {{ color: {theme.TEXT}; }}")
        return b

    # ---------- arquivos ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open_files([u.toLocalFile() for u in e.mimeData().urls()])

    def _filter(self) -> str:
        exts = " ".join(f"*{x}" for x in sorted(SUPPORTED_MESH_EXTENSIONS))
        return f"{t('dlg.meshes')} ({exts})"

    def browse_both(self):
        files, _ = QFileDialog.getOpenFileNames(self, t("dlg.open"), "", self._filter())
        if files:
            self.open_files(files)

    def browse(self, key: str):
        if self._busy:
            return
        start = next((str(Path(p).parent) for p in self.paths.values() if p), "")
        path, _ = QFileDialog.getOpenFileName(self, t(f"bite.{key}"), start, self._filter())
        if path:
            self.paths[key] = path
            self._guess = False
            self._changed()

    def open_files(self, files):
        """Um ou mais arquivos: o nome diz a arcada; sem pista, o primeiro entra
        como superior e o encaixe confere. Registro de oclusão (escaneamento de lado) não é usado."""
        if self._busy:
            return
        files = [f for f in files if Path(f).suffix.lower() in SUPPORTED_MESH_EXTENSIONS]
        self._ignored = [f for f in files if _is_bite(f)] if len(files) > 2 else []
        files = [f for f in files if f not in self._ignored]
        if not files:
            QMessageBox.information(self, t("dlg.file"), t("dlg.badfile"))
            return
        if len(files) >= 2:
            self.paths = dict.fromkeys(JAWS, "")
        self.paths, self._guess, extra = _assign(files, self.paths)
        self._ignored += extra
        self._changed()

    def swap(self):
        if self._busy:
            return
        p, had = self.paths, self._loaded
        cross = {"upper": "lower", "lower": "upper"}
        self.paths = {k: p[cross[k]] for k in JAWS}
        self._loaded = {k: had[cross[k]] for k in JAWS if cross[k] in had}
        self._guess = False
        self._changed()

    def _name_it(self):
        """Nome do paciente pelo nome dos arquivos. O que a pessoa corrigiu fica enquanto os arquivos forem do mesmo paciente."""
        from ..patient import patient_name
        files = frozenset(p for p in self.paths.values() if p); old, had = self._named; name = patient_name(sorted(files)) if files else ""
        mine = self.patient.text().strip() != old
        if not files or not mine or (had and not had & files and (name != old or not name)):
            self.patient.setText(name)
        self._named = name, files

    def new(self):
        if self._busy:
            return
        self.stop_paint()
        self.paint.mask, self.paint.auto_mask = {}, {}
        self.paths = dict.fromkeys(JAWS, "")
        self.data = None
        self._loaded = {}
        self._ignored = []
        self._clear()
        self.stack.setCurrentIndex(PAGE_DROP)
        self._update()

    def _changed(self):
        """Mudou algum arquivo: o resultado anterior não vale; abre o que falta e, com as duas arcadas, encaixa."""
        self.stop_paint()
        self.paint.mask, self.paint.auto_mask = {}, {}
        self.data = None
        want = {k: p for k, p in self.paths.items() if p}
        self._loaded = {k: v for k, v in self._loaded.items() if want.get(k) == v[0]}
        todo = {k: p for k, p in want.items() if k not in self._loaded}
        if not todo:
            self._ready()
            return
        self._start(t("bite.step.open"), ring=False)
        start_task(self, _load_work, todo, on_done=self._opened, on_fail=self._open_fail)

    def _opened(self, meshes):
        self._busy = False
        self._loaded.update(meshes)
        self._ready()

    def _open_fail(self, tb):
        self._busy = False
        self.paths = {k: (self._loaded[k][0] if k in self._loaded else "") for k in JAWS}
        self._ready()
        QMessageBox.critical(self, t("dlg.error"), tb[-2000:])

    def _ready(self):
        if not self._loaded:
            self._clear()
            self.stack.setCurrentIndex(PAGE_DROP)
            self._update()
            return
        self._scene()
        self.stack.setCurrentIndex(PAGE_VIEW)
        self._say(t("bite.need.other"))
        self._update()
        if all(j in self._loaded for j in JAWS):
            self.run()

    def _start(self, title: str, ring: bool = True):
        self._busy = True
        self.bar.setRange(0, 100 if ring else 0); self.bar.setValue(0)
        self.lb_load.setText(title); self.lb_load_sub.setText("")
        self.stack.setCurrentIndex(PAGE_LOADING)
        self._update()

    def _update(self):
        done, free = self.data is not None, not self._busy
        for key, card in self.cards.items():
            card.show_file(self.paths[key]); card.setEnabled(free)
        if frozenset(p for p in self.paths.values() if p) != self._named[1]:
            self._name_it()
        self.btn_new.setVisible(any(self.paths.values())); self.btn_new.setEnabled(free)
        self.status.setVisible(bool(self.status.text()))
        both = all(self.paths[j] for j in JAWS)
        painting = self.paint.on
        self.btn_swap.setVisible(both and not painting); self.btn_swap.setEnabled(free)
        self.btn_run.setVisible(painting or (both and not done and free))
        self.btn_run.setEnabled(both and free and (not painting or self.paint.ready()))
        for w in (self.btn_save, self.btn_report, self.box_height):
            w.setVisible(done and not painting); w.setEnabled(done and free)
        self.lb_sure.setVisible(done and not painting)
        self.btn_other.setVisible(done and not painting and len(self.data["fit"].options) > 1)
        self.btn_other.setEnabled(free)
        self.btn_paint.setVisible(done and not painting); self.btn_paint.setEnabled(free and len(self._poly) == 2)
        for b in (self.btn_before, self.btn_colors, self.btn_art, *self.views.values()):
            b.setEnabled(done and free)
        hemi = done and bool(self.data["hemi"])               # sem os dois lados não há como montar no articulador
        self.btn_art.setToolTip(t("bite.art.hemi" if hemi else "bite.art.tip")); self.btn_art.setEnabled(done and free and not hemi)
        if hemi or not done or painting:                           # outro arquivo, outro encaixe: o articulador recomeça
            self.btn_art.setChecked(False)
        self._save_text()

    def _save_text(self):
        self.btn_save.setText("  " + t("bite.art.export" if self.art.moved() else "bite.export"))

    def _art_toggled(self, on):
        self._stop_flight()
        if on and self._only != "bite":                    # antes de ligar: o articulador enquadra o aparelho inteiro
            self._look("bite")
        self.art.set_on(on)
        self.art_moved()

    def art_moved(self):
        """A mandíbula andou no articulador: a cena mostra a posição, e o botão de exportar diz que é ela que sai."""
        self._save_text(); self._stop_flight(); self._apply()

    # ---------- encaixe ----------
    def run(self):
        """Encaixa: sozinho ou, com a tela de pintura aberta, só pelas áreas pintadas."""
        if self._busy or not all(j in self._loaded for j in JAWS):
            return
        masks = None
        if self.paint.on:
            if not self.paint.ready():
                return
            masks = {j: m.copy() for j, m in self.paint.mask.items()}
            self.stop_paint()
        self._start(t("bite.working"))
        meshes = {k: v[1] for k, v in self._loaded.items()}
        start_task(self, _fit_work, meshes, masks, self._guess and masks is None,
                   on_done=self._done, on_fail=self._fail, on_progress=self._progress)

    def _progress(self, key: str):
        if key in _STEPS:
            self.lb_load_sub.setText(t(key))
            self.bar.setValue(max(self.bar.value(), _STEPS[key]))

    def _fail(self, tb):
        self._busy = False
        self._later.stop()
        self.stack.setCurrentIndex(PAGE_VIEW if self._loaded else PAGE_DROP)
        self._update()
        QMessageBox.critical(self, t("dlg.error"), tb[-2000:])

    def _done(self, r):
        self._busy = False
        if r.get("swap"):  # os nomes não diziam e a oclusão saiu ao contrário
            self.swap()
            return
        self._guess = False
        r["names"] = tuple(Path(self.paths[j]).name for j in JAWS)
        r["d_lo"], r["d_up"] = r["after"][1]["lower"].signed, r["after"][1]["upper"].signed
        self.data = r
        for j, a in r["fit"].arches.items():  # a pintura abre com a oclusal que o encaixe usou
            if r["mode"] == "auto":
                m = np.zeros(len(r["upper" if j == "upper" else "lower0"].vertices), bool)
                m[a.keep[a.mask]] = True
                self.paint.mask[j], self.paint.auto_mask[j] = m, m.copy()
        self._show_before = False
        self._only = "bite"; self.views["bite"].setChecked(True)
        self._reset_height()
        self._result_text()
        self.stack.setCurrentIndex(PAGE_VIEW)
        self._scene()
        self._buccal(r["upper"])
        self._update()
        self._land(np.eye(4))
        self.art._early.start(900)                         # depois da chegada, monta o articulador para o clique

    def _result_text(self):
        d = self.data
        fit = d["fit"]
        sure = fit.sure if d["option"] == 0 else "check"
        sub = "few" if sure == "check" and len(fit.options) == 1 else "sub"
        self.lb_sure.setText(f"<span style='color:{_SURE[sure]}; font-size:13pt; font-weight:600'>"
                             f"{t('bite.sure.' + sure)}</span><br>"
                             f"<span style='color:{theme.MUTED}'>{t(f'bite.sure.{sure}.{sub}')}</span>")
        self.btn_other.setText("  " + t("bite.other", i=d["option"] + 1, n=len(fit.options)))
        self._say(t("bite.ignored", f=", ".join(Path(f).name for f in self._ignored)) if self._ignored else "")

    def _say(self, text: str):
        self.status.setText(text.replace("_", "_\u200b"))  # nome comprido quebra a linha no "_"
        self.status.setVisible(bool(text))

    # ---------- outra posição e altura ----------
    def other(self):
        """A próxima das posições parecidas; depois da última, volta à escolhida."""
        if self.data is None or self._busy:
            return
        self._reset_height()
        self._place((self.data["option"] + 1) % len(self.data["fit"].options), 0.0, land=True)

    def _place(self, option: int, height: float, land: bool = False):
        self._busy = True
        self._update()
        start = np.array(self.data["result"].matrix)
        start_task(self, _place_work, self.data, option, height,
                   on_done=lambda r: self._placed(r, start if land else None), on_fail=self._fail)

    def _placed(self, r, start):
        self._busy = False
        if self.data is None:
            return
        self.data.update(r)
        self.data["d_lo"], self.data["d_up"] = r["after"][1]["lower"].signed, r["after"][1]["upper"].signed
        self._result_text()
        self._update()
        self.art.sync()                                    # a oclusão de partida mudou
        self.art._early.start(1200)                        # e o articulador já fica montado para o clique
        if start is not None and not self.art.moved():
            self._land(start)
        else:
            self._apply()
        if abs(self.sl_height.value() / 100.0 - r["height"]) > 1e-6:  # o controle andou durante a medida
            self._later.start()

    def _reset_height(self):
        self._later.stop()
        self.sl_height.blockSignals(True); self.sl_height.setValue(0); self.sl_height.blockSignals(False)
        self._height_text()

    def _height_text(self):
        v = self.sl_height.value() / 100.0
        self.lb_height.setText(("+" if v > 0 else "") + num(v, 2) + " mm")

    def _height_moved(self, _v):
        """Enquanto arrasta, a inferior anda e a cor é estimada; ao parar, o contato é medido de verdade."""
        self._height_text()
        if self.data is None:
            return
        self._stop_flight()
        shift = self._height() - self.data["height"]
        self._pose = self.art.matrix() @ _lift(self.data["result"].matrix, self.data["fit"].axis, shift)
        self._set_pose(self._pose)
        if self._show_colors and not self.art.moved():
            for jaw in JAWS:
                self._paint_colors(jaw, self.data["after"][1][jaw].signed - shift)
        self.plotter.render()
        self._later.start()

    def _height(self) -> float:
        return -self.sl_height.value() / 100.0  # para a direita, a oclusão abre (a inferior se afasta)

    def _height_done(self):
        if self.data is None:
            return
        if self._busy or self.sl_height.isSliderDown():
            self._later.start()
            return
        if abs(self._height() - self.data["height"]) > 1e-6:
            self._place(self.data["option"], self._height())

    # ---------- cena 3D ----------
    def _clear(self):
        self._stop_flight()
        self.plotter.clear()
        self._poly, self._actor = {}, {}

    def _scene(self):
        """Monta as arcadas uma vez. A inferior fica nos pontos do arquivo e anda pela matriz do ator: antes, depois,
        altura e outra posição não recalculam nenhum ponto."""
        self._clear()
        pl = self.plotter
        pl.enable_lightkit()
        self._opacity = dict.fromkeys(JAWS, 1.0)
        for jaw in JAWS:
            if jaw not in self._loaded:
                continue
            mesh = self._loaded[jaw][1]
            pm = _smooth(mesh)
            pm["rgb"] = np.tile(self._base(jaw), (len(mesh.vertices), 1))
            self._poly[jaw] = pm
            self._actor[jaw] = pl.add_mesh(pm, scalars="rgb", rgb=True, name=jaw, render=False)
            self._actor[jaw].prop.interpolation = "gouraud"
        self._pose = np.eye(4)
        pl.view_vector((0, -1, 0.35))
        pl.reset_camera()
        pl.render()

    def _base(self, jaw: str) -> np.ndarray:
        return np.asarray(BASE_UPPER if jaw == "upper" else BASE_LOWER, np.uint8)

    def _paint_colors(self, jaw: str, signed):
        pm = self._poly[jaw]
        base = self._base(jaw)
        moved = self.art.moved() and not self._show_before
        pm["rgb"] = np.tile(base, (pm.n_points, 1)) if signed is None else touch_marks(pm.points, signed, base) if moved else \
            proximity_colors(signed, scale_penetration=PENETRATION, proximity_range=PROXIMITY_RANGE, base=base)
        pm.Modified()

    def _apply(self):
        """Pose, cores, transparência e qual escaneamento aparece, conforme os botões."""
        if self.data is None or len(self._poly) != 2:
            return
        src = self.data["before" if self._show_before else "after"][1]
        moved = self.art.moved() and not self._show_before
        if moved:                                          # andando, sem cor; parada, o contato medido ali
            src = self.art.fields
        self._pose = np.eye(4) if self._show_before else self.art.matrix() @ np.asarray(self.data["result"].matrix)
        self._set_pose(self._pose)
        for jaw in JAWS:
            self._paint_colors(jaw, src[jaw].signed if self._show_colors and src is not None else None)
            shown = self._only in ("bite", jaw)
            self._actor[jaw].SetVisibility(shown)
            self._actor[jaw].prop.opacity = self._opacity[jaw]
        self.plotter.render()

    def _look(self, what: str):
        """Oclusão de frente, ou só a superior / a inferior vista pela oclusal."""
        if self.data is None:
            return
        self._stop_flight()
        self._only = what
        self.views[what].setChecked(True)
        self._apply()
        if what == "bite":
            self._buccal(self.data["upper"])
            return
        a = self.data["fit"].arches[what]
        turn = self._pose[:3, :3] if what == "lower" else np.eye(3)
        up = turn @ a.up
        out = turn @ (a.out.mean(0))
        c = a.mid @ turn.T + (self._pose[:3, 3] if what == "lower" else 0.0)
        cam = self.plotter.camera
        cam.focal_point = tuple(c)
        cam.position = tuple(c + up * 150.0)
        # como o dentista vê: na superior os incisivos ficam em cima; na inferior, embaixo
        cam.up = tuple(out if what == "upper" else -out)
        self.plotter.reset_camera()
        self.plotter.camera.zoom(1.25)
        self.plotter.render()

    def _set_view(self, before=None, colors=None):
        if before is not None:
            self._show_before = before
        if colors is not None:
            self._show_colors = colors
        self._stop_flight()
        self._apply()

    # botão do meio (a rodinha) clicado numa arcada: 50% transparente; de novo, volta ao normal. Arrastar com o
    # botão do meio continua movendo a vista: só conta como clique se o mouse quase não andou.
    def _mid_press(self, *_a):
        self._mid = self.plotter.iren.get_event_position()

    def _mid_release(self, *_a):
        start, self._mid = self._mid, None
        if start is None or not self._actor:
            return
        x, y = self.plotter.iren.get_event_position()
        if abs(x - start[0]) + abs(y - start[1]) > 4:
            return
        from vtkmodules.vtkRenderingCore import vtkCellPicker
        picker = vtkCellPicker()  # pela geometria (o vtkPropPicker depende do buffer da janela)
        picker.SetTolerance(0.0005)
        if not picker.Pick(x, y, 0, self.plotter.renderer):
            return
        hit = picker.GetActor()
        for jaw in self._actor:
            if hit is self._actor[jaw]:
                self._opacity[jaw] = 0.5 if self._opacity[jaw] > 0.75 else 1.0
                self._apply()
                break

    # ---------- a inferior indo para o lugar ----------
    def _land(self, start: np.ndarray):
        """Leva a inferior de `start` até a posição do resultado, suave; as cores entram na chegada."""
        self._from = np.array(start, float)
        if self._only != "bite":  # de perto numa arcada só: não há o que ver chegando
            self._apply()
            self._look(self._only)
            return
        self._middle = np.asarray(self._loaded["lower"][1].vertices, float).mean(0)
        self._show_colors = self.btn_colors.isChecked()
        for jaw in JAWS:
            self._paint_colors(jaw, None)
        self._set_pose(self._from)
        self.plotter.render()
        self._clock = time.perf_counter()
        self._fly.start()

    def _stop_flight(self):
        if self._fly.isActive():
            self._fly.stop()

    def _fly_step(self):
        from scipy.spatial.transform import Rotation, Slerp
        if self.data is None or "lower" not in self._actor:
            self._fly.stop()
            return
        k = min(1.0, (time.perf_counter() - self._clock) / FLIGHT)
        if k >= 1.0:
            self._fly.stop()
            self._apply()
            return
        k = k * k * (3.0 - 2.0 * k)
        goal = np.asarray(self.data["result"].matrix)
        # o caminho é o do meio da arcada (girar em volta da origem do arquivo faria uma curva enorme)
        c = self._middle
        a, b = self._from, goal
        r = Slerp([0, 1], Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]])))(k).as_matrix()
        pa, pb = a[:3, :3] @ c + a[:3, 3], b[:3, :3] @ c + b[:3, 3]
        m = np.eye(4)
        m[:3, :3] = r
        m[:3, 3] = pa + k * (pb - pa) - r @ c
        self._set_pose(m)
        self.plotter.render()

    # ---------- pintar as oclusais ----------
    def start_paint(self):
        if self._busy or len(self._poly) != 2:
            return
        self._stop_flight()
        self.paint.start({j: self._loaded[j][1] for j in JAWS})
        self.stack.setCurrentIndex(PAGE_PAINT)
        self._say("")
        self._update()

    def stop_paint(self):
        if self.paint.on:
            self.paint.stop()
            self.stack.setCurrentIndex(PAGE_VIEW)
            self._update()

    def _set_pose(self, m):
        import vtk
        mat = vtk.vtkMatrix4x4()
        for i in range(4):
            for j in range(4):
                mat.SetElement(i, j, float(m[i, j]))
        if "lower" in self._actor:
            self._actor["lower"].SetUserMatrix(mat)

    def _buccal(self, upper):
        """Câmera de frente para os dentes (vestibular), com a superior em cima. O lado de fora do arco é para onde o
        meio da curva dos dentes se afasta da reta entre as pontas: na arcada inteira, os incisivos; na hemiarcada, a
        face vestibular dos dentes que existem."""
        from ..occlusion import occlusal_axis, occlusal_mask
        v = np.asarray(upper.vertices, float)
        c, occ = occlusal_axis(upper)
        up = -occ  # a superior fica em cima
        t = v[occlusal_mask(upper, (c, occ))]
        if len(t) < 50:
            t = v
        flat = t - np.outer((t - c) @ up, up)
        mean = flat.mean(0)
        _, _, vt = np.linalg.svd((flat - mean)[:: max(1, len(flat) // 20000)], full_matrices=False)
        a = (flat - mean) @ vt[0]
        lo, hi = np.quantile(a, [0.05, 0.95])
        chord = (flat[a <= lo].mean(0) + flat[a >= hi].mean(0)) / 2
        mid = flat[np.abs(a - (lo + hi) / 2) < 0.15 * (hi - lo)]
        out = (mid.mean(0) if len(mid) else mean) - chord
        out -= (out @ up) * up
        front = out / np.linalg.norm(out) if np.linalg.norm(out) > 1e-6 else vt[1]
        a = self.art.art if self.art.on else None
        if a is not None:                                  # com o articulador, a vista é a do aparelho
            up, front = a.h_up, a.h_front
        center = t.mean(0)
        r = float(np.linalg.norm(v.max(0) - v.min(0)))
        cam = self.plotter.camera
        cam.focal_point = tuple(center)
        cam.position = tuple(center + front * 1.4 * r)
        cam.up = tuple(up)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # ---------- exportar e relatório ----------
    def _out_name(self, jaw: str, ext: str | None = None) -> str:
        src = Path(self.paths[jaw])
        ext = ext or (src.suffix.lower() if src.suffix.lower() in (".stl", ".ply") else ".stl")
        return src.stem + " - " + (self.art.suffix() if self.art.moved() and ext != ".pdf" else t("bite.suffix")) + ext

    def save(self):
        """Exporta as duas arcadas na posição da tela: em oclusão ou, com o articulador, aberta ou deslizada. A superior fica
        onde estava."""
        if self.data is None or self._busy:
            return
        self.art._start_play(None)                         # sai a posição em que a mandíbula parou
        folder = QFileDialog.getExistingDirectory(self, t("bite.export"), str(Path(self.paths["lower"]).parent))
        if not folder:
            return
        taken = set()

        def where(key):  # arquivos de pastas diferentes podem ter o mesmo nome: um não pode apagar o outro
            name = self._out_name(key)
            if name.lower() in taken:
                p = Path(name)
                name = f"{p.stem} ({t('bite.' + key)}){p.suffix}"
            taken.add(name.lower())
            return str(Path(folder) / name)
        lower = self.data["lower"]
        if self.art.moved():
            lower = lower.copy(); lower.apply_transform(self.art.matrix())
        items = [(m, where(jaw)) for jaw, m in (("upper", self.data["upper"]), ("lower", lower))]
        exist = [Path(p).name for _m, p in items if Path(p).exists()]
        if exist and QMessageBox.question(self, t("bite.export"), t("bite.overwrite", f=", ".join(exist))) != QMessageBox.Yes:
            return
        self._busy = True
        self._update()
        start_task(self, _export_work, items, on_done=self._saved, on_fail=self._fail)

    def _saved(self, paths):
        self._busy = False
        self._update()
        self._say(t("bite.exported", f="  ·  ".join(Path(p).name for p in paths)))

    def report(self):
        if self.data is None or self._busy:
            return
        src = Path(self.paths["lower"])
        path, _ = QFileDialog.getSaveFileName(self, t("bite.report"), str(src.with_name(self._out_name("lower", ".pdf"))),
                                              "PDF (*.pdf)")
        if not path:
            return
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
        from PySide6.QtGui import QDesktopServices, QGuiApplication
        from PySide6.QtCore import QUrl
        from ..analysis import AnalysisSettings
        from ..bite_report import build
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            build(path, dict(self.data, patient=self.patient.text().strip()),
                  AnalysisSettings(target_penetration=PENETRATION))  # renderiza fora da tela: precisa da thread da interface (alguns segundos)
        except Exception as exc:  # noqa: BLE001
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.critical(self, t("dlg.error"), str(exc)[-2000:])
            return
        QGuiApplication.restoreOverrideCursor()
        self._say(t("bite.report.saved", f=Path(path).name))
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))


_LOWER = ("lower", "inferior", "mandib", "mand ", "unterkiefer")
_UPPER = ("upper", "superior", "maxil", "oberkiefer")
_SCANBODY = ("scanbody", "scan body", "scan-body", "scan_body", "scanbodies", "abutment", "implant")


def _side(path: str) -> str:
    """"upper", "lower" ou "" pelo nome do arquivo."""
    n = Path(path).stem.lower()
    lo, up = any(k in n for k in _LOWER), any(k in n for k in _UPPER)
    return "" if lo == up else "lower" if lo else "upper"


def _with_scanbodies(path: str) -> bool:
    return any(k in Path(path).stem.lower() for k in _SCANBODY)


def _is_bite(path: str) -> bool:
    n = Path(path).stem.lower()
    return any(k in n for k in ("bite", "mordida", "registro")) and not _side(path)


def _assign(files, paths) -> tuple[dict, bool, list]:
    """Cada arquivo na sua arcada. Devolve também se a arcada foi chutada (nome sem pista) e os que sobraram (a mesma
    arcada mais de uma vez: fica a escaneada sem scanbodies, que tem mais dente para encaixar)."""
    paths, guess, extra = dict(paths), False, []
    alone = len(files) == 1
    for f in sorted(files, key=lambda f: (not _side(f), _with_scanbodies(f))):
        side = _side(f)
        if not side:
            guess = guess or not any(_side(p) for p in (*files, *paths.values()) if p)  # um nome claro decide pelos dois
            side = "upper" if not paths["upper"] else "lower"
        if paths[side] and not alone:
            extra.append(f)
            continue
        paths[side] = f
    return paths, guess, extra

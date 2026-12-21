"""Módulo de encaixe da mordida: abre a arcada superior e a inferior, encaixa a inferior na superior
(`occlusion.close_bite`), exporta as duas arcadas na posição encaixada e gera o relatório em PDF de antes e depois
(`bite_report`). Scanbody, artefato ou malha remontada que
atravesse a outra arcada não segura o encaixe (ver `occlusion`)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QStackedWidget, QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from ..colors import BASE_LOWER, BASE_UPPER, proximity_colors
from ..i18n import num, t
from ..meshes import SUPPORTED_MESH_EXTENSIONS, load_mesh, save_mesh
from . import theme
from .icons import icon
from .widgets import LoadingRing
from .widgets import DropZone, round_button, section_title, start_task

PAGE_DROP, PAGE_LOADING, PAGE_VIEW = range(3)
FIT_PENETRATION = 0.10  # mm: penetração usada para encaixar (a mesma de scope.pipeline; o módulo não depende dele)
JAWS = ("upper", "lower")

# mensagens de `close_bite` → (chave do texto, % do anel)
_STEPS = (("Procurando", "bite.step.search", 5), ("Refinando", "bite.step.search", 30),
          ("Assentando os finalistas", "bite.step.candidates", 55), ("Assentando a mordida", "bite.step.settle", 70),
          ("Ajustando", "bite.step.final", 88))


LOW_SUPPORT = 5.0  # mm²: sem os scanbodies, menos que isso de dente encostando não segura a mordida


def _work(upper_path, lower_path, mode, progress):
    from ..occlusion import AlignmentSettings, close_bite, suggest_mode
    progress("bite.step.open")
    up, lo = load_mesh(upper_path), load_mesh(lower_path)
    if mode == "auto":
        mode = suggest_mode(up, lo)
    t0 = time.time()
    res = close_bite(up, lo, AlignmentSettings(mode=mode, target_penetration=FIT_PENETRATION,
                                               final_penetration=0.10), progress=progress)
    moved = lo.copy()
    moved.apply_transform(res.matrix)
    seconds = time.time() - t0
    progress("bite.step.map")
    from ..analysis import AnalysisSettings, analyze
    st = AnalysisSettings(target_penetration=FIT_PENETRATION)
    after = analyze(up, moved, st)
    try:
        before = analyze(up, lo, st)
    except Exception:  # noqa: BLE001  (arcadas muito longe antes do encaixe: sem contato para medir)
        from ..analysis import signed_fields
        before = (None, signed_fields(up, lo))
    return dict(upper=up, lower0=lo, lower=moved, result=res, mode=mode, seconds=seconds, before=before,
                after=after, d_lo=after[1]["lower"].signed, d_up=after[1]["upper"].signed,
                names=(Path(upper_path).name, Path(lower_path).name))


def _load_work(todo, progress):
    return {j: (p, load_mesh(p)) for j, p in todo.items()}


def _export_work(items, progress):
    for mesh, path in items:
        save_mesh(mesh, path)
    return [p for _m, p in items]


class BiteView(QWidget):
    """Tela do módulo. `back` volta ao início."""
    back = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.setAcceptDrops(True)
        self.paths = {"upper": "", "lower": ""}
        self.data = None
        self._loaded = {}  # jaw -> (caminho, malha): prévia antes do encaixe
        self._busy = False
        self._task = self._thread = None

        lay = QVBoxLayout(self); lay.setContentsMargins(16, 10, 16, 12); lay.setSpacing(8)
        head = QHBoxLayout()
        b = round_button("back"); b.setToolTip(t("nav.home")); b.clicked.connect(self.back)
        head.addWidget(b)
        col = QVBoxLayout(); col.setSpacing(0)
        ttl = QLabel(t("bite.title")); ttl.setObjectName("h2")
        sub = QLabel(t("bite.sub")); sub.setObjectName("muted")
        col.addWidget(ttl); col.addWidget(sub)
        head.addSpacing(10); head.addLayout(col, 1)
        self.btn_new = QPushButton("  " + t("bite.new")); self.btn_new.setIcon(icon("plus", theme.TEXT))
        self.btn_new.setMinimumHeight(38); self.btn_new.setCursor(Qt.PointingHandCursor)
        self.btn_new.clicked.connect(self.new)
        head.addWidget(self.btn_new)
        lay.addLayout(head)

        body = QHBoxLayout(); body.setSpacing(12)
        self.stack = QStackedWidget()
        self.drop = DropZone(title=t("bite.drop.title"), subtitle=t("bite.drop.sub"))
        self.drop.filesDropped.connect(self.open_files)
        self.drop.clicked.connect(self.browse_both)
        self.stack.addWidget(self.drop)
        load = QWidget(); ll = QVBoxLayout(load); ll.setAlignment(Qt.AlignCenter); ll.setSpacing(14)
        self.bar = LoadingRing()
        self.lb_load = QLabel(t("bite.working")); self.lb_load.setObjectName("h2"); self.lb_load.setAlignment(Qt.AlignCenter)
        self.lb_load_sub = QLabel(""); self.lb_load_sub.setObjectName("muted"); self.lb_load_sub.setAlignment(Qt.AlignCenter)
        ll.addWidget(self.bar, 0, Qt.AlignCenter); ll.addSpacing(10); ll.addWidget(self.lb_load); ll.addWidget(self.lb_load_sub)
        self.stack.addWidget(load)
        view = QWidget(); vl = QVBoxLayout(view); vl.setContentsMargins(0, 0, 0, 0); vl.setSpacing(6)
        self.plotter = QtInteractor(view)
        self.plotter.set_background(theme.VIEW_BOTTOM, top=theme.VIEW_TOP)
        self.plotter.enable_anti_aliasing("fxaa")
        vl.addWidget(self.plotter.interactor, 1)
        bar = QHBoxLayout(); bar.setSpacing(8)
        self.btn_before = QPushButton("  " + t("bite.hold")); self.btn_before.setMinimumHeight(34)
        self.btn_before.setIcon(icon("undo", theme.TEXT)); self.btn_before.setCursor(Qt.PointingHandCursor)
        self.btn_before.setToolTip(t("bite.hold.tip"))
        self.btn_before.pressed.connect(lambda: self._set_view(before=True))
        self.btn_before.released.connect(lambda: self._set_view(before=False))
        self.btn_colors = QPushButton("  " + t("bite.colors")); self.btn_colors.setCheckable(True)
        self.btn_colors.setIcon(icon("palette", theme.TEXT))
        self.btn_colors.setChecked(True); self.btn_colors.setMinimumHeight(34); self.btn_colors.setCursor(Qt.PointingHandCursor)
        self.btn_colors.toggled.connect(lambda on: self._set_view(colors=on))
        bar.addWidget(self.btn_before); bar.addWidget(self.btn_colors)
        hint = QLabel(t("bite.hint")); hint.setObjectName("muted"); hint.setStyleSheet("font-size: 8.5pt;")
        bar.addSpacing(8); bar.addWidget(hint); bar.addStretch()
        vl.addLayout(bar)
        self.status = QLabel(""); self.status.setObjectName("muted")
        vl.addWidget(self.status)
        self._show_before, self._show_colors = False, True
        self._opacity = {"upper": 1.0, "lower": 1.0}
        self._poly, self._actor = {}, {}
        self._mid = None
        iren = self.plotter.iren
        iren.add_observer("MiddleButtonPressEvent", self._mid_press)
        iren.add_observer("MiddleButtonReleaseEvent", self._mid_release)
        self.stack.addWidget(view)
        body.addWidget(self.stack, 1)

        pf = QFrame(); pf.setObjectName("panel"); pf.setFixedWidth(330)
        pl = QVBoxLayout(pf); pl.setContentsMargins(16, 12, 16, 12); pl.setSpacing(6)
        pl.addWidget(section_title(t("bite.patient")))
        self.ed_patient = QLineEdit(); self.ed_patient.setPlaceholderText(t("bite.patient.ph"))
        self.ed_patient.setMinimumHeight(30)
        pl.addWidget(self.ed_patient)
        pl.addSpacing(6)
        pl.addWidget(section_title(t("bite.files")))
        self.lb_file = {}
        for jaw in JAWS:
            row = QHBoxLayout()
            lb = QLabel(t(f"bite.{jaw}.none")); lb.setWordWrap(True); lb.setObjectName("muted")
            bt = QPushButton(t(f"bite.{jaw}")); bt.setMinimumHeight(30)
            bt.clicked.connect(lambda _c=False, j=jaw: self.browse(j))
            row.addWidget(bt); row.addWidget(lb, 1)
            pl.addLayout(row)
            self.lb_file[jaw] = lb
        pl.addSpacing(6)
        pl.addWidget(section_title(t("bite.mode")))
        self.cb_mode = QComboBox(); self.cb_mode.setMinimumHeight(30)
        for key in ("auto", "local", "global"):
            self.cb_mode.addItem(t(f"bite.mode.{key}"), key)
        pl.addWidget(self.cb_mode)
        self.lb_mode = QLabel(t("bite.mode.help")); self.lb_mode.setObjectName("muted"); self.lb_mode.setWordWrap(True)
        self.lb_mode.setStyleSheet("font-size: 8.5pt;")
        pl.addWidget(self.lb_mode)
        pl.addSpacing(6)
        self.lb_result = QLabel(""); self.lb_result.setWordWrap(True); self.lb_result.setTextFormat(Qt.RichText)
        pl.addWidget(self.lb_result)
        pl.addStretch()
        self.btn_report = QPushButton("  " + t("bite.report")); self.btn_report.setMinimumHeight(38)
        self.btn_report.setIcon(icon("report", theme.TEXT)); self.btn_report.clicked.connect(self.report)
        pl.addWidget(self.btn_report)
        self.btn_save = QPushButton("  " + t("bite.export")); self.btn_save.setObjectName("primary")
        self.btn_save.setMinimumHeight(38); self.btn_save.setIcon(icon("save", "white"))
        self.btn_save.clicked.connect(self.save)
        pl.addWidget(self.btn_save)
        # embaixo: o botão de encaixar (verde) até o encaixe ficar pronto; depois, relatório e exportar no lugar dele
        self.btn_run = QPushButton(t("bite.run")); self.btn_run.setMinimumHeight(42); self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.setStyleSheet("QPushButton { background: #2e9d57; color: white; border: none; border-radius: 9px;"
                                   " font-weight: 700; font-size: 11pt; } QPushButton:hover { background: #36b364; }"
                                   " QPushButton:disabled { background: #2a3a33; color: #8a9a92; }")
        self.btn_run.clicked.connect(self.run)
        pl.addWidget(self.btn_run)
        body.addWidget(pf)
        lay.addLayout(body, 1)
        self._update()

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

    def browse(self, jaw: str):
        if self._busy:
            return
        start = str(Path(self.paths["upper"] or self.paths["lower"]).parent) if any(self.paths.values()) else ""
        path, _ = QFileDialog.getOpenFileName(self, t(f"bite.{jaw}"), start, self._filter())
        if path:
            self.paths[jaw] = path
            self.data = None
            self._update()
            self._preview()

    def open_files(self, files):
        """Dois arquivos: o nome diz qual é qual (upper/superior/maxila...); sem pista, o primeiro é a superior.
        Um arquivo só: entra no lugar vazio."""
        if self._busy:
            return
        files = [f for f in files if Path(f).suffix.lower() in SUPPORTED_MESH_EXTENSIONS]
        if not files:
            QMessageBox.information(self, t("dlg.file"), t("dlg.badfile"))
            return
        if len(files) >= 2:
            a, b = files[:2]
            self.paths["upper"], self.paths["lower"] = (b, a) if _looks_lower(a) or _looks_upper(b) else (a, b)
        else:
            jaw = "lower" if _looks_lower(files[0]) or (self.paths["upper"] and not self.paths["lower"]) else "upper"
            self.paths[jaw] = files[0]
        self.data = None
        self._update()
        self._preview()

    def new(self):
        if self._busy:
            return
        self.paths = {"upper": "", "lower": ""}
        self.data = None
        self._loaded = {}
        self.plotter.clear()
        self.stack.setCurrentIndex(PAGE_DROP)
        self._update()

    def _update(self):
        for jaw in JAWS:
            p = self.paths[jaw]
            self.lb_file[jaw].setText(Path(p).name if p else t(f"bite.{jaw}.none"))
        ready = all(self.paths.values())
        self.btn_run.setEnabled(ready and not self._busy)
        done = self.data is not None
        self.btn_save.setVisible(done); self.btn_report.setVisible(done)
        self.btn_run.setVisible(not done)
        self.btn_save.setEnabled(done and not self._busy)
        self.btn_report.setEnabled(done and not self._busy)
        for b in (self.btn_before, self.btn_colors):
            b.setEnabled(self.data is not None and not self._busy)
        if self.data is None:
            self.lb_result.setText("")
            if self.stack.currentIndex() != PAGE_LOADING:
                self.stack.setCurrentIndex(PAGE_VIEW if getattr(self, "_loaded", None) else PAGE_DROP)

    # ---------- prévia: as arcadas aparecem assim que os arquivos chegam ----------
    def _preview(self):
        """Abre os arquivos escolhidos (em segundo plano) e mostra na vista 3D, na posição em que vieram."""
        if self._busy:
            return
        want = {j: p for j, p in self.paths.items() if p}
        loaded = getattr(self, "_loaded", {})
        todo = {j: p for j, p in want.items() if loaded.get(j, (None,))[0] != p}
        self._loaded = {j: v for j, v in loaded.items() if want.get(j) == v[0]}
        if not todo:
            self._show_preview()
            return
        self._busy = True
        self.bar.setRange(0, 0)
        self.lb_load.setText(t("bite.step.open"))  # só abrindo: ainda não é o encaixe
        self.lb_load_sub.setText("")
        self.stack.setCurrentIndex(PAGE_LOADING)
        self._update()
        start_task(self, _load_work, todo, on_done=self._preview_ready, on_fail=self._preview_fail)

    def _preview_ready(self, meshes):
        self._busy = False
        for j, (path, mesh) in meshes.items():
            self._loaded[j] = (path, mesh)
        self.stack.setCurrentIndex(PAGE_VIEW)
        self._update()
        self._show_preview()

    def _preview_fail(self, tb):
        self._busy = False
        self._loaded = {}
        self.stack.setCurrentIndex(PAGE_DROP)
        self._update()
        QMessageBox.critical(self, t("dlg.error"), tb[-2000:])

    def _show_preview(self):
        import pyvista as pv
        if self.data is not None or not self._loaded:
            return
        pl = self.plotter
        pl.clear()
        pl.enable_lightkit()
        self._poly, self._actor = {}, {}
        for jaw, (_p, mesh) in self._loaded.items():
            pm = pv.wrap(mesh)
            pm["rgb"] = np.tile(np.asarray(BASE_UPPER if jaw == "upper" else BASE_LOWER, np.uint8), (len(mesh.vertices), 1))
            pl.add_mesh(pm, scalars="rgb", rgb=True, smooth_shading=True, name=jaw)
        pl.view_vector((0, -1, 0.35))
        pl.reset_camera()
        pl.render()
        self.status.setText(t("bite.ready", b=t("bite.run")) if all(self.paths.values()) else t("bite.need.other"))

    # ---------- encaixe ----------
    def run(self):
        if self._busy or not all(self.paths.values()):
            return
        self._busy = True
        self.bar.setRange(0, 100); self.bar.setValue(0)
        self.lb_load.setText(t("bite.working"))
        self.lb_load_sub.setText("")
        self.stack.setCurrentIndex(PAGE_LOADING)
        self._update()
        start_task(self, _work, self.paths["upper"], self.paths["lower"], self.cb_mode.currentData(),
                   on_done=self._done, on_fail=self._fail, on_progress=self._progress)

    def _progress(self, msg: str):
        if msg.startswith("bite."):
            key, pct = msg, {"bite.step.open": 2, "bite.step.map": 96}.get(msg, 0)
        else:
            key, pct = None, None
            for prefix, k, p in _STEPS:
                if msg.startswith(prefix):
                    key, pct = k, p
                    break
        if key:
            self.lb_load_sub.setText(t(key))
        if pct:
            self.bar.setValue(max(self.bar.value(), pct))

    def _fail(self, tb):
        self._busy = False
        self.stack.setCurrentIndex(PAGE_VIEW if self.data is not None else PAGE_DROP)
        self._update()
        QMessageBox.critical(self, t("dlg.error"), tb[-2000:])

    def _done(self, r):
        self._busy = False
        self.data = r
        res = r["result"]
        mode = t(f"bite.mode.{r['mode']}")
        self.lb_result.setText(
            f"<b>{t('bite.done')}</b><br>"
            f"{t('bite.res.mode', m=mode)}<br>"
            f"{t('bite.res.move', d=num(res.translation_mm, 2), a=num(res.rotation_deg, 1))}<br>"
            f"{t('bite.res.time', s=num(r['seconds'], 0))}"
            + (f"<br><br><span style='color:#e0a030'>{t('bite.res.nosupport', n=res.scanbodies)}</span>"
               if res.support_area is not None and res.support_area < LOW_SUPPORT else ""))
        self.status.setText(f"{Path(self.paths['upper']).name}  +  {Path(self.paths['lower']).name}")
        self.stack.setCurrentIndex(PAGE_VIEW)
        self.render_scene(reset=True)
        self._update()

    def render_scene(self, reset: bool = False):
        """Monta as duas arcadas uma vez; antes/depois, cores e transparência só mudam pontos, cores e opacidade."""
        import pyvista as pv
        if self.data is None:
            return
        pl = self.plotter
        pl.clear()
        pl.enable_lightkit()
        self._show_before = False
        self._opacity = {"upper": 1.0, "lower": 1.0}
        self._poly, self._actor = {}, {}
        for jaw in JAWS:
            pm = pv.wrap(self.data[jaw].copy())
            pm["rgb"] = self._colors(jaw)
            self._poly[jaw] = pm
            self._actor[jaw] = pl.add_mesh(pm, scalars="rgb", rgb=True, smooth_shading=True, name=jaw)
        self._apply()
        pl.view_vector((0, -1, 0.35))
        pl.reset_camera()
        pl.render()

    def _colors(self, jaw: str) -> np.ndarray:
        base = BASE_UPPER if jaw == "upper" else BASE_LOWER
        n = len(self.data[jaw].vertices)
        if not self._show_colors:
            return np.tile(np.asarray(base, np.uint8), (n, 1))
        d = (self.data["before"] if self._show_before else self.data["after"])[1][jaw].signed
        return proximity_colors(d, scale_penetration=0.10, proximity_range=0.5, base=base)

    def _apply(self):
        for jaw in JAWS:
            pm = self._poly.get(jaw)
            if pm is None:
                continue
            if jaw == "lower":
                src = self.data["lower0" if self._show_before else "lower"]
                pm.points = np.asarray(src.vertices, dtype=pm.points.dtype)
            pm["rgb"] = self._colors(jaw)
            pm.Modified()
            self._actor[jaw].prop.opacity = self._opacity[jaw]
        self.plotter.render()

    def _set_view(self, before=None, colors=None):
        if before is not None:
            self._show_before = before
        if colors is not None:
            self._show_colors = colors
        if self.data is not None and self._poly:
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
        for jaw, actor in self._actor.items():
            if actor is hit:
                self._opacity[jaw] = 0.5 if self._opacity[jaw] > 0.75 else 1.0
                self._apply()
                break

    # ---------- exportar e relatório ----------
    def _out_name(self, jaw: str, ext: str | None = None) -> str:
        src = Path(self.paths[jaw])
        ext = ext or (src.suffix.lower() if src.suffix.lower() in (".stl", ".ply") else ".stl")
        return src.stem + " - " + t("bite.suffix") + ext

    def save(self):
        """Exporta as duas arcadas na posição encaixada (a superior fica onde estava; a inferior, encaixada)."""
        if self.data is None or self._busy:
            return
        folder = QFileDialog.getExistingDirectory(self, t("bite.export"), str(Path(self.paths["lower"]).parent))
        if not folder:
            return
        items = [(self.data[jaw], str(Path(folder) / self._out_name(jaw))) for jaw in JAWS]
        exist = [Path(p).name for _m, p in items if Path(p).exists()]
        if exist and QMessageBox.question(self, t("bite.export"), t("bite.overwrite", f=", ".join(exist))) != QMessageBox.Yes:
            return
        self._busy = True
        self._update()
        start_task(self, _export_work, items, on_done=self._saved, on_fail=self._fail)

    def _saved(self, paths):
        self._busy = False
        self._update()
        self.status.setText(t("bite.exported", f="  ·  ".join(Path(p).name for p in paths)))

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
        from ..bite_report import build
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            build(path, dict(self.data, patient=self.ed_patient.text().strip()))  # renderiza fora da tela: precisa da thread da interface (alguns segundos)
        except Exception as exc:  # noqa: BLE001
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.critical(self, t("dlg.error"), str(exc)[-2000:])
            return
        QGuiApplication.restoreOverrideCursor()
        self.status.setText(t("bite.report.saved", f=Path(path).name))
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))


_LOWER = ("lower", "inferior", "mandib", "mand ", "lowerjaw")
_UPPER = ("upper", "superior", "maxil", "upperjaw")


def _looks_lower(path: str) -> bool:
    n = Path(path).stem.lower()
    return any(k in n for k in _LOWER) and not any(k in n for k in _UPPER)


def _looks_upper(path: str) -> bool:
    n = Path(path).stem.lower()
    return any(k in n for k in _UPPER) and not any(k in n for k in _LOWER)

"""Bibliotecas: instalar (pasta, ZIP ou RAR arrastados ou escolhidos) e gerenciar as já instaladas."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QSettings, QSize, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QPushButton,
    QButtonGroup, QGridLayout, QScrollArea, QStackedWidget, QVBoxLayout, QWidget,
)

from PySide6.QtCore import Qt

from ..i18n import t
from ..scanbody.library import library_logo
from .icons import brand_logo
from ..scanbody.install import ARCHIVE_EXTENSIONS, InstallError, NoExtractor, install, installed_libraries, remove_library
from ..scanbody import catalog
from ..scanbody.library import default_root, scan_library
from . import theme
from .widgets import DropZone, section_title, start_task


def _install_task(source, root, replace=None, progress=None):
    try:
        res = install(source, root, replace_names=set(replace) if replace else None)
        return {"ok": res, "source": str(source)}
    except FileExistsError as exc:
        return {"clash": list(exc.args[0]), "source": str(source)}
    except NoExtractor:
        return {"error": t("libs.norar")}
    except InstallError as exc:
        msg = str(exc)
        return {"error": t("libs.nothing") if "no scanbody" in msg else t("libs.fail", e=msg)}


def _download_task(root, brand, progress=None):
    try:
        res = catalog.download_and_install(root, brand)
        return {"ok": res, "source": brand.name}
    except Exception as exc:  # noqa: BLE001
        return {"error": t("libs.fail", e=str(exc))}


def _check_task(root, brands, progress=None):
    return {"updates": {b.name: catalog.check_update(root, b) for b in brands}}


class _LogoLoader(QObject):
    """Busca as logos em segundo plano e avisa quando cada uma chega."""
    ready = Signal(str, str)

    def load(self, brands):
        import threading

        def run():
            for b in brands:
                f = catalog.fetch_logo(b)
                if f is not None:
                    self.ready.emit(b.name, str(f))
        threading.Thread(target=run, daemon=True).start()


def _badge(name: str, size: int = 52) -> QPixmap:
    """Logo de reserva: círculo com as iniciais da marca."""
    pm = QPixmap(size, size); pm.fill(Qt.transparent)
    p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing)
    hue = sum(map(ord, name)) * 37 % 360
    p.setBrush(QColor.fromHsl(hue, 120, 90)); p.setPen(Qt.NoPen); p.drawRoundedRect(0, 0, size, size, 12, 12)
    f = QFont(); f.setBold(True); f.setPointSizeF(size / 3.4); p.setFont(f); p.setPen(QColor("white"))
    ini = "".join(w[0] for w in name.replace(".", "").split()[:2]).upper()
    p.drawText(pm.rect(), Qt.AlignCenter, ini); p.end()
    return pm


class BrandCard(QFrame):
    def __init__(self, brand, view):
        super().__init__()
        self.brand, self.view = brand, view
        self.setObjectName("panel")
        self.setStyleSheet("QFrame#panel { border-radius: 12px; }")
        lay = QHBoxLayout(self); lay.setContentsMargins(14, 12, 14, 12); lay.setSpacing(12)
        self.logo = QLabel(); self.logo.setFixedSize(64, 64); self.logo.setPixmap(_badge(brand.name, 64))
        self.logo.setStyleSheet("background: white; border-radius: 14px; padding: 6px;")
        self.logo.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.logo)
        col = QVBoxLayout(); col.setSpacing(2)
        nm = QLabel(brand.name); nm.setStyleSheet("font-size: 12pt; font-weight: 600;")
        self.status = QLabel(); self.status.setObjectName("muted")
        col.addWidget(nm); col.addWidget(self.status)
        lay.addLayout(col, 1)
        self.btn_get = QPushButton(); self.btn_get.setMinimumHeight(34); self.btn_get.setObjectName("primary")
        self.btn_get.clicked.connect(lambda: view.get_brand(brand))
        self.btn_del = QPushButton(t("on.delete")); self.btn_del.setMinimumHeight(34)
        self.btn_del.clicked.connect(lambda: view.delete_brand(brand))
        lay.addWidget(self.btn_get); lay.addWidget(self.btn_del)

    def set_logo(self, path: str):
        pm = QPixmap(path)
        if not pm.isNull():
            self.logo.setPixmap(pm.scaled(52, 52, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def update_state(self, folders, update=None):
        n = sum(c for _, c in folders)
        txt = t("on.installed", n=n) if folders else t("on.notinst")
        if update is True:
            txt += f"  ·  <span style='color:{theme.WARN}'>{t('on.newer')}</span>"
        elif update is False:
            txt += f"  ·  <span style='color:{theme.OK}'>{t('on.uptodate')}</span>"
        self.status.setText(txt)
        direct = bool(self.brand.url)
        self.btn_get.setText(("⬇  " + t("on.download")) if direct else ("↗  " + t("on.site")))
        self.btn_get.setVisible(direct and (not folders or update is True) or not direct)
        self.btn_del.setVisible(bool(folders))


class LibraryView(QWidget):
    changed = Signal()  # algo foi instalado ou removido

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.setAcceptDrops(True)  # pasta, .zip, .rar ou .7z em qualquer ponto da tela, também na aba online
        self.settings = QSettings("Scope", "Scope")
        self._task = self._thread = None
        self._busy = False
        lay = QVBoxLayout(self); lay.setContentsMargins(28, 18, 28, 18); lay.setSpacing(10)
        title = QLabel(t("libs.title")); title.setObjectName("h2")
        sub = QLabel(t("libs.sub")); sub.setObjectName("muted"); sub.setWordWrap(True)
        lay.addWidget(title); lay.addWidget(sub)

        tabs = QHBoxLayout(); tabs.setSpacing(6)
        self.tab_group = QButtonGroup(self)
        for i, key in enumerate(("libs.tab.local", "libs.tab.online")):
            b = QPushButton(t(key)); b.setCheckable(True); b.setMinimumHeight(34); b.setMinimumWidth(150)
            b.setStyleSheet(f"QPushButton:checked {{ background: {theme.ACCENT}; color: white; }}")
            self.tab_group.addButton(b, i); tabs.addWidget(b)
        tabs.addStretch(1)
        self.tab_group.button(0).setChecked(True)
        lay.addLayout(tabs)
        self.pages = QStackedWidget()
        local = QWidget()
        body = QHBoxLayout(local); body.setContentsMargins(0, 0, 0, 0); body.setSpacing(16)
        left = QVBoxLayout(); left.setSpacing(10)
        self.stack = QStackedWidget()
        self.drop = DropZone(title=t("libs.drop.title"), subtitle=t("libs.drop.sub"))
        self.drop.filesDropped.connect(self.install_paths)
        self.drop.clicked.connect(self.choose_folder)
        self.stack.addWidget(self.drop)
        left.addWidget(self.stack, 1)
        # andamento da instalação: uma linha fixa abaixo da área (a tela não troca nem muda de tamanho)
        self.busy = QWidget(); bl = QHBoxLayout(self.busy); bl.setContentsMargins(2, 0, 2, 0); bl.setSpacing(10)
        lb = QLabel(t("libs.installing")); lb.setObjectName("muted")
        bar = QProgressBar(); bar.setRange(0, 0); bar.setFixedHeight(6); bar.setTextVisible(False)
        bl.addWidget(lb); bl.addWidget(bar, 1)
        self.busy.setFixedHeight(18)
        pol = self.busy.sizePolicy(); pol.setRetainSizeWhenHidden(True); self.busy.setSizePolicy(pol)
        self.busy.hide()
        left.addWidget(self.busy)
        row = QHBoxLayout()
        b1 = QPushButton(t("libs.choose.folder")); b1.setMinimumHeight(38); b1.clicked.connect(self.choose_folder)
        b2 = QPushButton(t("libs.choose.file")); b2.setMinimumHeight(38); b2.clicked.connect(self.choose_file)
        self._pick_buttons = (b1, b2)
        row.addWidget(b1); row.addWidget(b2)
        left.addLayout(row)
        self.msg = QLabel(""); self.msg.setWordWrap(True); self.msg.setTextFormat(Qt.RichText)
        left.addWidget(self.msg)
        body.addLayout(left, 1)

        side = QFrame(); side.setObjectName("panel"); side.setFixedWidth(360)
        sl = QVBoxLayout(side); sl.setContentsMargins(16, 14, 16, 14); sl.setSpacing(8)
        sl.addWidget(section_title(t("libs.installed")))
        self.lst = QListWidget(); self.lst.setIconSize(QSize(40, 40)); self.lst.setSpacing(3)
        sl.addWidget(self.lst, 1)
        row = QHBoxLayout()
        self.btn_rm = QPushButton(t("libs.remove")); self.btn_rm.clicked.connect(self.remove_selected)
        self.btn_open = QPushButton(t("libs.open")); self.btn_open.clicked.connect(self.open_folder)
        row.addWidget(self.btn_rm); row.addWidget(self.btn_open)
        sl.addLayout(row)
        self.lb_path = QLabel(); self.lb_path.setObjectName("muted"); self.lb_path.setWordWrap(True)
        self.lb_path.setStyleSheet("font-size: 8pt;")
        sl.addWidget(self.lb_path)
        body.addWidget(side)
        self.pages.addWidget(local)
        self.pages.addWidget(self._build_online())
        lay.addWidget(self.pages, 1)
        self.tab_group.idClicked.connect(self._tab)
        self.refresh()

    # ---------- online ----------
    def _build_online(self) -> QWidget:
        w = QWidget(); v = QVBoxLayout(w); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(10)
        top = QHBoxLayout()
        sub = QLabel(t("on.sub")); sub.setObjectName("muted"); sub.setWordWrap(True)
        top.addWidget(sub, 1)
        v.addLayout(top)
        self.on_msg = QLabel(""); self.on_msg.setWordWrap(True); self.on_msg.setTextFormat(Qt.RichText)
        v.addWidget(self.on_msg)
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setFrameShape(QFrame.NoFrame)
        inner = QWidget(); grid = QGridLayout(inner); grid.setSpacing(10); grid.setContentsMargins(0, 0, 6, 0)
        self.cards = {}
        for i, b in enumerate(catalog.brands(self.root)):
            c = BrandCard(b, self); self.cards[b.name] = c
            grid.addWidget(c, i // 2, i % 2)
        grid.setRowStretch(len(self.cards) // 2 + 1, 1)
        sc.setWidget(inner)
        v.addWidget(sc, 1)
        self._updates = {}
        self._logos = _LogoLoader(self)
        self._logos.ready.connect(lambda name, f: self.cards[name].set_logo(f) if name in self.cards else None)
        self._logos_started = False
        return w

    def _tab(self, i):
        self.pages.setCurrentIndex(i)
        if i == 1:
            self._refresh_cards()
            if not self._logos_started:
                self._logos_started = True
                self._logos.load([c.brand for c in self.cards.values()])

    def _lib_info(self):
        return self._read_info(self.root)

    @staticmethod
    def _read_info(root):
        out = []
        for name, n in installed_libraries(root):
            makers = {(e.manufacturer or "").lower() for e in scan_library(root / name)}
            out.append((name, n, makers))
        return out

    def _refresh_cards(self):
        """Estado de cada marca. Ler as bibliotecas leva segundos num computador lento: fora da tela."""
        root = self.root
        self._cards_rid = rid = getattr(self, "_cards_rid", 0) + 1

        def show(info):
            if rid != self._cards_rid:  # já há uma leitura mais nova
                return
            for c in self.cards.values():
                c.update_state(catalog.installed_folders(root, c.brand, info), self._updates.get(c.brand.name))

        def read(progress=None):
            return self._read_info(root)
        read.disposable = True  # ao fechar o programa pode ser interrompida

        start_task(self, read, on_done=show, on_fail=lambda _tb: None)

    def get_brand(self, brand):
        if not brand.url:
            QDesktopServices.openUrl(QUrl(brand.page))
            return
        if self._busy:
            return
        self._busy = True
        self.on_msg.setText(t("on.downloading", name=brand.name))
        start_task(self, _download_task, str(self.root), brand, on_done=self._dl_done, on_fail=self._fail)

    def _dl_done(self, r):
        self._busy = False
        if "error" in r:
            self.on_msg.setText(f"<span style='color:{theme.DANGER}'>{r['error']}</span>")
        else:
            ok = r["ok"]
            self._updates.pop(r["source"], None)
            self.on_msg.setText(f"<span style='color:{theme.OK}'><b>✔ {t('libs.done', name=', '.join(ok.names), n=ok.added)}</b></span>")
            self.refresh(); self.changed.emit()
        self._refresh_cards()

    def delete_brand(self, brand):
        folders = catalog.installed_folders(self.root, brand, self._lib_info())
        if not folders:
            return
        names = ", ".join(n for n, _ in folders)
        if QMessageBox.question(self, t("on.delete"), t("libs.remove.confirm", name=names)) != QMessageBox.Yes:
            return
        for n, _ in folders:
            remove_library(self.root, n)
        catalog.forget(self.root, brand)
        self.refresh(); self.changed.emit(); self._refresh_cards()

    def check_updates(self):
        if self._busy:
            return
        self._busy = True
        self.btn_check.setEnabled(False)
        start_task(self, _check_task, str(self.root), [c.brand for c in self.cards.values()],
                   on_done=self._check_done, on_fail=self._fail)

    def _check_done(self, r):
        self._busy = False
        self.btn_check.setEnabled(True)
        self._updates = {k: v for k, v in r["updates"].items() if v is not None}
        n = sum(1 for c in self.cards.values() if c.brand.url)
        self.on_msg.setText(t("on.nocheck", n=n))
        self._refresh_cards()

    @property
    def root(self) -> Path:
        return Path(self.settings.value("scanbody/root", "") or default_root())

    def refresh(self):
        """Relê as bibliotecas em segundo plano (leva ~1 s com muitas) e troca a lista de uma vez, sem piscar."""
        self.lb_path.setText(t("libs.folder", path=str(self.root)))
        root = self.root
        self._refresh_id = getattr(self, "_refresh_id", 0) + 1
        rid = self._refresh_id

        def read(progress=None):
            return [(name, n, library_logo(root / name)) for name, n in installed_libraries(root)]

        start_task(self, read, on_done=lambda libs: self._fill(libs, rid), on_fail=lambda _tb: None)

    def _fill(self, libs, rid):
        if rid != getattr(self, "_refresh_id", 0):
            return  # uma leitura mais nova já foi pedida
        keep = self.lst.currentItem().data(Qt.UserRole) if self.lst.currentItem() else None
        self.lst.setUpdatesEnabled(False)
        self.lst.clear()
        for name, n, logo in libs:
            it = QListWidgetItem(f"{name}\n{t('libs.count', n=n)}")
            it.setIcon(QIcon(brand_logo(logo, name, 40)))
            it.setData(Qt.UserRole, name)
            self.lst.addItem(it)
            if name == keep:
                self.lst.setCurrentItem(it)
        if not libs:
            it = QListWidgetItem(t("libs.none")); it.setFlags(Qt.NoItemFlags); self.lst.addItem(it)
        self.lst.setUpdatesEnabled(True)
        if getattr(self, "cards", None) and self.pages.currentIndex() == 1:
            self._refresh_cards()

    # ---------- instalar ----------
    def choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, t("libs.pick"), "")
        if d:
            self.install_paths([d])

    def choose_file(self):
        exts = " ".join(f"*{e}" for e in sorted(ARCHIVE_EXTENSIONS))
        f, _ = QFileDialog.getOpenFileName(self, t("libs.pickfile"), "", f"{t('libs.pickfile')} ({exts})")
        if f:
            self.install_paths([f])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and not self._busy:
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.install_paths([u.toLocalFile() for u in e.mimeData().urls()])

    def install_paths(self, paths, replace=None):
        paths = [p for p in paths if p]
        if not paths or self._busy:
            return
        self._queue = paths[1:]
        self._busy = True
        self._set_busy(True)
        start_task(self, _install_task, paths[0], str(self.root), replace, on_done=self._done, on_fail=self._fail)

    def _set_busy(self, on: bool):
        self.busy.setVisible(on)
        self.drop.setEnabled(not on)
        for b in self._pick_buttons:
            b.setEnabled(not on)

    def _next(self):
        self._busy = False
        self._set_busy(False)
        if self._queue:
            self.install_paths(self._queue)

    def _fail(self, tb):
        self._busy = False
        self._set_busy(False)
        self.msg.setText(f"<span style='color:{theme.DANGER}'>{t('libs.fail', e=tb[-300:])}</span>")

    def _done(self, r):
        self._busy = False
        if not (self._queue and "clash" not in r):
            self._set_busy(False)
        if "clash" in r:
            names = ", ".join(r["clash"])
            if QMessageBox.question(self, t("libs.title"), t("libs.replace", name=names)) == QMessageBox.Yes:
                self.install_paths([r["source"]] + self._queue, replace=r["clash"])
            else:
                self._queue = []
            return
        if "error" in r:
            self.msg.setText(f"<span style='color:{theme.DANGER}'>{r['error']}</span>")
        else:
            ok = r["ok"]
            self.msg.setText(f"<span style='color:{theme.OK}'><b>✔ {t('libs.done', name=', '.join(ok.names), n=ok.added)}</b></span>")
            self.refresh()
            self.changed.emit()
        if self._queue:
            self.install_paths(self._queue)

    # ---------- gerenciar ----------
    def remove_selected(self):
        it = self.lst.currentItem()
        name = it.data(Qt.UserRole) if it else None
        if not name:
            return
        if QMessageBox.question(self, t("libs.remove"), t("libs.remove.confirm", name=name)) != QMessageBox.Yes:
            return
        remove_library(self.root, name)
        self.refresh()
        self.changed.emit()

    def open_folder(self):
        self.root.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.root)))

    def shutdown(self):
        if getattr(self, "_thread", None) is not None and self._thread.isRunning():
            self._thread.quit()  # sem esperar: a janela fecha na hora (ver widgets.finish_tasks)

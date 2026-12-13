"""Scope Scanbody: o programa só com o módulo de troca de scanbody (início, troca e bibliotecas) e idiomas."""

from __future__ import annotations

import sys

from PySide6.QtCore import QObject, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox, QPushButton, QStackedWidget, QVBoxLayout,
    QWidget,
)

from .. import i18n
from ..i18n import LANGUAGES, t
from . import theme
from .flags import flag_icon
from .icons import icon, logo_pixmap, pixmap
from .library_view import LibraryView
from .scanbody_view import ScanbodyView

HOME, SWAP, LIBS = range(3)
LINKEDIN = "https://www.linkedin.com/in/rodrigo-pereira-cobo-ba6123266/"
GITHUB = "https://github.com/RodrigoCobo"


class _Tile(QPushButton):
    def __init__(self, icon_name, title, text):
        super().__init__()
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(150)
        self.setStyleSheet(f"""
            QPushButton {{ {theme.GLASS} text-align: left; padding: 0; }}
            QPushButton:hover {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 rgba(255,255,255,0.12),
                stop:1 rgba(255,255,255,0.05)); border-color: rgba(54,187,169,0.55); }}""")
        lay = QHBoxLayout(self); lay.setContentsMargins(22, 18, 22, 18); lay.setSpacing(18)
        box = QLabel(); box.setFixedSize(64, 64); box.setAlignment(Qt.AlignCenter)
        box.setPixmap(pixmap(icon_name, 36, theme.ACCENT_HOVER, style="duotone"))
        box.setStyleSheet("background: rgba(42,165,149,0.14); border: 1px solid rgba(54,187,169,0.35); border-radius: 14px;")
        lay.addWidget(box, 0, Qt.AlignTop)
        col = QVBoxLayout(); col.setSpacing(4)
        ttl = QLabel(title); ttl.setStyleSheet(f"font-family: {theme.FONT_DISPLAY}; font-size: 16pt; font-weight: 700; background: transparent;")
        d = QLabel(text); d.setWordWrap(True); d.setStyleSheet(f"color: {theme.MUTED}; font-size: 10.5pt; background: transparent;")
        col.addWidget(ttl); col.addWidget(d); col.addStretch()
        lay.addLayout(col, 1)
        for w in self.findChildren(QLabel):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)


class MainWindow(QMainWindow):
    def __init__(self, files: list[str] | None = None):
        super().__init__()
        self.settings = QSettings("Scope", "Scope")
        self._files = files
        if QApplication.windowIcon().isNull():
            ico = QIcon()
            for s in (16, 24, 32, 48, 64, 128, 256):
                ico.addPixmap(logo_pixmap(s))
            QApplication.setWindowIcon(ico)
        self.setWindowIcon(QApplication.windowIcon())
        self.setWindowTitle("Scope")
        avail = QApplication.primaryScreen().availableGeometry() if QApplication.primaryScreen() else None
        self.resize(min(1500, avail.width()), min(920, avail.height())) if avail else self.resize(1500, 920)
        self._update = None
        self._update_hidden = False
        self._build(HOME)
        QTimer.singleShot(1500, self._check_update)  # procura atualização logo depois de abrir
        if files:
            self.go(SWAP)
            self.swap.open_files(files)

    # ---------- construção (refeita ao trocar de idioma) ----------
    def _build(self, page: int):
        root = QWidget(); root.setObjectName("bg")
        lay = QVBoxLayout(root); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        top = QWidget(); top.setObjectName("topbar"); top.setFixedHeight(54)
        tl = QHBoxLayout(top); tl.setContentsMargins(16, 0, 16, 0); tl.setSpacing(10)
        logo = QLabel(); logo.setPixmap(logo_pixmap(28)); tl.addWidget(logo)
        name = QLabel("Scope"); name.setStyleSheet(f"font-weight: 700; color: {theme.ACCENT}; font-size: 11pt;")
        tl.addWidget(name); tl.addSpacing(14)
        self.nav = {}
        for key, label in ((HOME, t("nav.home")), (SWAP, t("nav.swap")), (LIBS, t("nav.libs"))):
            b = QPushButton(label); b.setCheckable(True); b.setCursor(Qt.PointingHandCursor); b.setMinimumHeight(34)
            b.setStyleSheet(f"QPushButton {{ background: transparent; border: none; border-radius: 8px; padding: 4px 14px; color: {theme.MUTED}; font-weight: 600; }}"
                            f"QPushButton:hover {{ background: rgba(255,255,255,0.06); color: {theme.TEXT}; }}"
                            f"QPushButton:checked {{ background: rgba(42,165,149,0.20); color: {theme.ACCENT_HOVER}; }}")
            b.clicked.connect(lambda _c=False, k=key: self.go(k))
            tl.addWidget(b); self.nav[key] = b
        tl.addStretch()
        tl.addWidget(self._language_button())
        lay.addWidget(top)
        self.update_bar = self._update_bar()
        lay.addWidget(self.update_bar)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._home())
        self.swap = ScanbodyView(); self.swap.back.connect(lambda: self.go(HOME))
        self.libs = LibraryView(); self.libs.changed.connect(self.swap.refresh_library)
        self.pages.addWidget(self.swap); self.pages.addWidget(self.libs)
        lay.addWidget(self.pages, 1)
        old = self.centralWidget()
        self.setCentralWidget(root)
        if old is not None:
            old.deleteLater()
        self.go(page)

    # ---------- atualização ----------
    def _update_bar(self) -> QWidget:
        bar = QWidget(); bar.setObjectName("updatebar")
        bar.setStyleSheet(f"#updatebar {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(42,165,149,0.30),"
                          f" stop:1 rgba(42,165,149,0.10)); border-bottom: 1px solid rgba(42,165,149,0.45); }}")
        hl = QHBoxLayout(bar); hl.setContentsMargins(18, 8, 18, 8); hl.setSpacing(10)
        ic = QLabel("⬆"); ic.setStyleSheet(f"color: {theme.ACCENT_HOVER}; font-size: 14pt; font-weight: 700;")
        self.upd_text = QLabel(""); self.upd_text.setStyleSheet("font-weight: 600;")
        self.upd_notes = QPushButton(t("upd.notes")); self.upd_notes.setFlat(True); self.upd_notes.setCursor(Qt.PointingHandCursor)
        self.upd_notes.setStyleSheet(f"color: {theme.ACCENT_HOVER}; border: none; text-decoration: underline;")
        self.upd_notes.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self._update.page)) if self._update else None)
        self.upd_now = QPushButton(t("upd.now")); self.upd_now.setObjectName("primary"); self.upd_now.setMinimumHeight(30)
        self.upd_now.setStyleSheet(f"QPushButton {{ background: {theme.ACCENT}; color: white; border: none; border-radius: 8px; padding: 4px 16px; font-weight: 700; }}"
                                   f"QPushButton:hover {{ background: {theme.ACCENT_HOVER}; }} QPushButton:disabled {{ background: #3a4a48; }}")
        self.upd_now.clicked.connect(self._do_update)
        self.upd_later = QPushButton(t("upd.later")); self.upd_later.setMinimumHeight(30)
        self.upd_later.clicked.connect(self._later)
        hl.addWidget(ic); hl.addWidget(self.upd_text); hl.addWidget(self.upd_notes); hl.addStretch()
        hl.addWidget(self.upd_later); hl.addWidget(self.upd_now)
        bar.setVisible(self._update is not None and not self._update_hidden)
        if self._update is not None:
            self.upd_text.setText(t("upd.msg", v=self._update.version))
        return bar

    def _check_update(self):
        import threading

        from .. import updater

        class _Sig(QObject):
            found = Signal(object)
        self._upd_sig = _Sig(self)
        self._upd_sig.found.connect(self._show_update)
        threading.Thread(target=lambda: self._upd_sig.found.emit(updater.check()), daemon=True).start()

    def _show_update(self, up):
        if up is None:
            return
        self._update = up
        self.upd_text.setText(t("upd.msg", v=up.version))
        self.update_bar.setVisible(not self._update_hidden)

    def _later(self):
        self._update_hidden = True
        self.update_bar.hide()

    def _do_update(self):
        import threading

        from .. import updater
        up = self._update
        if up is None:
            return
        if not updater.frozen():
            self.upd_text.setText(t("upd.dev"))
            QDesktopServices.openUrl(QUrl(up.page))
            return
        self.upd_now.setEnabled(False); self.upd_later.setEnabled(False)

        class _Sig(QObject):
            prog = Signal(float)
            done = Signal(object)
        sig = _Sig(self); self._dl_sig = sig
        sig.prog.connect(lambda f: self.upd_text.setText(t("upd.downloading", p=int(f * 100))))
        sig.done.connect(self._downloaded)

        def work():
            try:
                sig.done.emit(updater.download(up, progress=sig.prog.emit))
            except Exception as exc:  # noqa: BLE001
                sig.done.emit(exc)
        threading.Thread(target=work, daemon=True).start()

    def _downloaded(self, res):
        from .. import updater
        if isinstance(res, Exception):
            self.upd_text.setText(t("upd.fail", e=str(res)))
            self.upd_now.setEnabled(True); self.upd_later.setEnabled(True)
            return
        try:
            updater.install_and_restart(res)
        except Exception as exc:  # noqa: BLE001
            self.upd_text.setText(t("upd.fail", e=str(exc)))
            self.upd_now.setEnabled(True); self.upd_later.setEnabled(True)
            return
        self.upd_text.setText(t("upd.restart"))
        QTimer.singleShot(800, QApplication.instance().quit)

    def _home(self) -> QWidget:
        w = QWidget(); w.setObjectName("page")
        lay = QVBoxLayout(w); lay.setContentsMargins(70, 56, 70, 40); lay.setSpacing(14)
        lay.addStretch(1)
        eb = QLabel("SCOPE"); eb.setStyleSheet(f"color: {theme.ACCENT_HOVER}; font-size: 9pt; font-weight: 600; letter-spacing: 2px;")
        h = QLabel(t("home.title")); h.setStyleSheet(f"font-family: {theme.FONT_DISPLAY}; font-size: 28pt; font-weight: 700;")
        s = QLabel(t("home.sub")); s.setWordWrap(True); s.setStyleSheet(f"color: {theme.MUTED}; font-size: 11pt;")
        lay.addWidget(eb); lay.addWidget(h); lay.addWidget(s); lay.addSpacing(14)
        row = QHBoxLayout(); row.setSpacing(16)
        a = _Tile("crosshair-simple", t("home.swap.title"), t("home.swap.desc")); a.clicked.connect(lambda: self.go(SWAP))
        b = _Tile("folder-open", t("home.libs.title"), t("home.libs.desc")); b.clicked.connect(lambda: self.go(LIBS))
        row.addWidget(a); row.addWidget(b)
        lay.addLayout(row)
        lay.addStretch(2)
        # créditos
        link = f"color: {theme.ACCENT_HOVER}; text-decoration: none;"
        cr = QLabel(f"<span style='color:{theme.MUTED}'>{t('credits.by')}</span> <b>Rodrigo Pereira Cobo</b>"
                    f" &nbsp;·&nbsp; <a style='{link}' href='{LINKEDIN}'>LinkedIn</a>"
                    f" &nbsp;·&nbsp; <a style='{link}' href='{GITHUB}'>GitHub</a>")
        cr.setTextFormat(Qt.RichText); cr.setOpenExternalLinks(True); cr.setAlignment(Qt.AlignCenter)
        cr.setStyleSheet("font-size: 9.5pt;")
        lay.addWidget(cr)
        return w

    def _language_button(self) -> QPushButton:
        code = i18n.language()
        b = QPushButton("  " + f"{t('lang.label')}: {LANGUAGES[code][0]}")
        b.setIcon(flag_icon(code)); b.setIconSize(QSize(30, 20)); b.setMinimumHeight(36); b.setCursor(Qt.PointingHandCursor)
        b.setToolTip(t("lang.label"))
        menu = QMenu(b)
        for c, (native, _sep) in LANGUAGES.items():
            act = menu.addAction(flag_icon(c), native)
            act.setCheckable(True); act.setChecked(c == code)
            act.triggered.connect(lambda _c=False, cc=c: self.set_language(cc))
        b.setMenu(menu)
        return b

    def set_language(self, code: str):
        if code == i18n.language():
            return
        if getattr(self, "swap", None) is not None and self.swap.swaps:
            if QMessageBox.question(self, t("dlg.discard.title"), t("dlg.discard")) != QMessageBox.Yes:
                return
        page = self.pages.currentIndex()
        self.settings.setValue("language", code)
        i18n.set_language(code)
        self.swap.shutdown(); self.libs.shutdown()
        self._build(page)

    def go(self, page: int):
        self.pages.setCurrentIndex(page)
        for k, b in self.nav.items():
            b.setChecked(k == page)

    def closeEvent(self, e):
        self.swap.shutdown(); self.libs.shutdown()
        super().closeEvent(e)


def run(files: list[str] | None = None, auto_close_ms: int | None = None, screenshot: str | None = None) -> int:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Scope.Scanbody")
        except Exception:  # noqa: BLE001
            pass
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    # ícone do programa (barra de tarefas): o .ico com todos os tamanhos; sem ele, o logo desenhado
    from pathlib import Path
    ico_file = Path(__file__).with_name("assets") / "scope.ico"
    if ico_file.exists():
        app.setWindowIcon(QIcon(str(ico_file)))
    else:
        ico = QIcon()
        for s_ in (16, 24, 32, 48, 64, 128, 256):
            ico.addPixmap(logo_pixmap(s_))
        app.setWindowIcon(ico)
    theme.load_fonts()
    app.setStyleSheet(theme.QSS)
    saved = QSettings("Scope", "Scope").value("language", "")
    i18n.set_language(saved if saved in LANGUAGES else i18n.detect_system_language())
    w = MainWindow(files)
    w.showMaximized()
    if auto_close_ms:
        from PySide6.QtCore import QTimer

        def finish():
            if screenshot:
                w.grab().save(screenshot)
            w.close()
        QTimer.singleShot(auto_close_ms, finish)
    return app.exec()

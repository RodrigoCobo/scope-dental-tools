"""Scope: o hub. Só o início, os idiomas, a atualização e a página de módulos; cada ferramenta (troca de scanbody e
bibliotecas, encaixe da mordida...) é um módulo baixado à parte (ver `scope.modules`)."""

from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QObject, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication, QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox, QPushButton,
    QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from .. import i18n, modules
from ..i18n import LANGUAGES, t
from . import admin_drop, theme
from .flags import flag_icon
from .icons import icon, logo_pixmap, pixmap

HOME = 0
FIRST = 1  # a partir daqui, uma página por tela de cada módulo instalado (ver `modules`)
LINKEDIN = "https://www.linkedin.com/in/rodrigo-pereira-cobo-ba6123266/"
GITHUB = "https://github.com/RodrigoCobo"


def _tile_pixmap(name: str, size: int = 36, color=None):
    """Ícone do cartão: duotone se houver, senão o comum; um módulo com ícone desconhecido fica com o cubo."""
    color = color or theme.ACCENT_HOVER
    for n, style in ((name, "duotone"), (name, "regular"), ("cube", "duotone")):
        try:
            return pixmap(n, size, color, style=style)
        except (KeyError, OSError):
            continue
    return pixmap("cube", size, color, style="duotone")


class _Tile(QFrame):
    """Cartão de uma ferramenta no início. Instalada: o cartão todo abre a tela. Não instalada: fica apagada, com
    o botão de baixar. `action`: botão pequeno no canto (baixar, atualizar); `menu`: ações extras (remover)."""
    clicked = Signal()

    def __init__(self, icon_name, title, text, enabled=True):
        super().__init__()
        self.setObjectName("tile")
        self._enabled = enabled
        self.setCursor(Qt.PointingHandCursor if enabled else Qt.ArrowCursor)
        self.setMinimumSize(300, 168)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        hover = ("#tile:hover { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 rgba(255,255,255,0.12),"
                 " stop:1 rgba(255,255,255,0.05)); border-color: rgba(54,187,169,0.55); }") if enabled else ""
        self.setStyleSheet(f"#tile {{ {theme.GLASS} }} {hover}"
                           + ("" if enabled else " #tile { background: rgba(255,255,255,0.025); border-color: rgba(255,255,255,0.07); }"))
        lay = QVBoxLayout(self); lay.setContentsMargins(22, 20, 18, 16); lay.setSpacing(10)
        top = QHBoxLayout(); top.setSpacing(14)
        box = QLabel(); box.setFixedSize(52, 52); box.setAlignment(Qt.AlignCenter)
        box.setPixmap(_tile_pixmap(icon_name, 30, None if enabled else theme.MUTED))
        box.setStyleSheet("background: rgba(42,165,149,0.14); border: 1px solid rgba(54,187,169,0.35); border-radius: 12px;"
                          if enabled else "background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px;")
        top.addWidget(box, 0, Qt.AlignTop)
        ttl = QLabel(title); ttl.setWordWrap(True)
        ttl.setStyleSheet(f"font-family: {theme.FONT_DISPLAY}; font-size: 14.5pt; font-weight: 700; background: transparent;"
                          + ("" if enabled else f" color: {theme.MUTED};"))
        top.addWidget(ttl, 1, Qt.AlignVCenter)
        self.actions = QHBoxLayout(); self.actions.setSpacing(6)
        top.addLayout(self.actions)
        lay.addLayout(top)
        d = QLabel(text); d.setWordWrap(True); d.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        d.setStyleSheet(f"color: {theme.MUTED}; font-size: 10pt; background: transparent;"
                        + ("" if enabled else " color: rgba(200,210,208,0.45);"))
        lay.addWidget(d, 1)
        self.note = QLabel(""); self.note.setWordWrap(True); self.note.hide()
        self.note.setStyleSheet(f"color: {theme.ACCENT_HOVER}; font-size: 9pt; font-weight: 600; background: transparent;")
        self.badge = QLabel("BETA"); self.badge.hide()
        self.badge.setStyleSheet("color: #f2b84b; background: rgba(242,184,75,0.14); border: 1px solid rgba(242,184,75,0.40);"
                                 " border-radius: 8px; padding: 2px 9px; font-size: 8pt; font-weight: 700;")
        low = QHBoxLayout(); low.addWidget(self.note, 1); low.addStretch(0)
        low.addWidget(self.badge, 0, Qt.AlignRight | Qt.AlignBottom)
        lay.addLayout(low)
        for w in (box, ttl, d, self.note, self.badge):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)

    def add_button(self, text, icon_name, primary=False, tip=""):
        b = QPushButton(("  " + text) if text else "")
        b.setIcon(icon(icon_name, "white" if primary else theme.TEXT)); b.setCursor(Qt.PointingHandCursor)
        b.setMinimumHeight(32)
        if tip:
            b.setToolTip(tip)
        if primary:
            b.setStyleSheet(f"QPushButton {{ background: {theme.ACCENT}; color: white; border: none; border-radius: 8px;"
                            f" padding: 4px 14px; font-weight: 700; }} QPushButton:hover {{ background: {theme.ACCENT_HOVER}; }}"
                            " QPushButton:disabled { background: #3a4a48; color: #cfd8d6; }")
        else:
            b.setFixedWidth(32) if not text else None
        self.actions.addWidget(b, 0, Qt.AlignTop)
        return b

    def set_note(self, text):
        self.note.setText(text); self.note.setVisible(bool(text))

    def mouseReleaseEvent(self, e):
        if self._enabled and e.button() == Qt.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(e)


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
        # nunca menor que o tamanho para o qual as telas foram desenhadas: abaixo disso os itens se sobrepõem
        # (numa tela pequena, run() já reduziu a interface inteira para caber)
        if avail:
            self.setMinimumSize(min(DESIGN_W, avail.width()), min(DESIGN_H, avail.height() - 32))
        self._update = None
        self._update_hidden = False
        self._views = None  # True quando o código das telas dos módulos já foi carregado (depois que a janela aparece)
        self.views = {}  # chave da tela -> tela
        self._catalog = None  # módulos do catálogo (GitHub); None enquanto não chegou
        self._downloading = None
        self._staged: set[str] = set()  # atualizações baixadas que entram na próxima abertura
        self._lost = modules.repair(admin_drop.is_admin())  # módulos que este usuário não consegue ler: baixam de novo
        modules.apply_pending()  # antes de carregar qualquer módulo
        # As vistas 3D usam QOpenGLWidget. O primeiro que entra numa janela já aberta obriga o Qt a destruir a
        # janela e criar outra (ela some e reaparece). Com um QOpenGLWidget escondido desde o início, a janela já
        # nasce pronta para OpenGL e nada pisca quando as vistas 3D chegam.
        from PySide6.QtOpenGLWidgets import QOpenGLWidget
        self._gl_ready = QOpenGLWidget(self); self._gl_ready.setFixedSize(1, 1); self._gl_ready.hide()
        self._build(HOME)
        QTimer.singleShot(1500, self._check_update)  # procura atualização logo depois de abrir
        QTimer.singleShot(300, self._check_modules)  # módulos para baixar e versões novas
        QTimer.singleShot(0, self._load_views)

    # ---------- carregamento em segundo plano ----------
    # trimesh, pyvista e VTK levam vários segundos para carregar: a janela abre na hora com o início e as telas
    # dos módulos entram assim que o código delas estiver carregado.
    def _load_views(self):
        import threading

        class _Sig(QObject):
            ready = Signal()
        self._load_sig = _Sig(self)
        self._load_sig.ready.connect(self._views_ready)

        def work():
            try:
                for m, pg in self._module_pages():
                    try:
                        modules.view_class(m, pg)  # só importa (a tela nasce na thread da interface)
                    except Exception:  # noqa: BLE001  (um módulo com defeito não impede o Scope de abrir)
                        pass
            finally:
                try:
                    self._load_sig.ready.emit()
                except RuntimeError:  # a janela fechou (ou foi refeita) enquanto o código carregava
                    pass
        threading.Thread(target=work, daemon=True).start()

    def _views_ready(self):
        self._views = True
        self._build(self.pages.currentIndex())
        if self._files:  # arquivos abertos pelo Windows: vão para a tela que o manifesto marca com "files"
            pages = self._module_pages()
            for i, (key, v) in enumerate(self.views.items()):
                if pages[i][1].files and hasattr(v, "open_files"):
                    self.go(FIRST + i)
                    v.open_files(self._files)
                    break
            self._files = None

    @staticmethod
    def _module_pages():
        """(módulo, tela) de todos os módulos instalados e, no modo de desenvolvimento, os do projeto."""
        return [(m, pg) for m in modules.available() for pg in m.page_list()]

    def _shutdown_views(self):
        """Antes de refazer as telas (idioma, módulo novo) ou fechar. Uma tela com tarefa ainda rodando (ex.: lendo
        as bibliotecas) fica guardada até a tarefa acabar: se o Python a descartasse, a QThread dela seria destruída
        em execução, e isso derruba o programa."""
        retired = getattr(self, "_retired", [])
        for v in self.views.values():
            if v is None:
                continue
            if hasattr(v, "shutdown"):
                v.shutdown()
            if v.__dict__.get("_running_tasks"):
                retired.append(v)
        self._retired = [v for v in retired if v.__dict__.get("_running_tasks")]

    def _broken_page(self, m, exc) -> QWidget:
        w = QWidget(); w.setObjectName("page")
        lay = QVBoxLayout(w); lay.addStretch()
        lb = QLabel(t("mods.broken", m=m.label(i18n.language()), e=str(exc)[:300])); lb.setWordWrap(True)
        lb.setAlignment(Qt.AlignCenter); lb.setStyleSheet(f"color: {theme.MUTED}; font-size: 11pt;")
        lay.addWidget(lb); lay.addStretch()
        return w

    def _loading_page(self) -> QWidget:
        w = QWidget(); w.setObjectName("page")
        lay = QVBoxLayout(w); lay.addStretch()
        base = t("app.loading")  # guardado: a troca de idioma refaz a página, mas a antiga ainda pisca um instante
        lb = QLabel(base); lb.setAlignment(Qt.AlignCenter)
        lb.setStyleSheet(f"color: {theme.MUTED}; font-size: 12pt; font-weight: 600;")
        lay.addWidget(lb); lay.addStretch()
        more, step = QLabel(t("app.loading.first")), [0]
        more.setAlignment(Qt.AlignCenter); more.setStyleSheet(f"color: {theme.MUTED};"); more.setWordWrap(True)
        q = more.sizePolicy(); q.setRetainSizeWhenHidden(True); more.setSizePolicy(q); more.hide()
        lay.insertWidget(2, more)

        def tick():
            step[0] += 1
            lb.setText(base + "." * (step[0] % 4))
            if step[0] == 15:  # demorou 6 s: diz por quê
                more.show()
        tm = QTimer(w); tm.timeout.connect(tick)
        tm.start(400)
        return w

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
        lang = i18n.language()
        pages = self._module_pages()
        for m in {m.key: m for m, _ in pages}.values():
            modules.activate(m)  # os textos do módulo entram antes de montar as abas
        tabs = [(HOME, t("nav.home"))]
        tabs += [(FIRST + i, pg.tab(lang)) for i, (_m, pg) in enumerate(pages)]
        for key, label in tabs:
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
        self.scale_bar = self._scale_bar()
        lay.addWidget(self.scale_bar)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._home(pages))
        self.views = {}
        by_module: dict[str, dict] = {}
        for m, pg in pages:
            view = None
            if self._views:
                try:
                    view = modules.view_class(m, pg)()
                    if hasattr(view, "back"):
                        view.back.connect(lambda: self.go(HOME))
                    by_module.setdefault(m.key, {})[pg.key] = view
                except Exception as exc:  # noqa: BLE001
                    view = self._broken_page(m, exc)
            self.views[pg.key] = view
            self.pages.addWidget(view if view is not None else self._loading_page())
        for m in {m.key: m for m, _ in pages}.values():
            if m.key in by_module:
                try:
                    modules.link(m, by_module[m.key])
                except Exception:  # noqa: BLE001
                    pass
        lay.addWidget(self.pages, 1)
        old = self.centralWidget()
        self.setCentralWidget(root)
        if old is not None:
            old.deleteLater()
        self.go(page)

    # ---------- atualização ----------
    # ---------- tamanho da tela ----------
    def _scale_bar(self) -> QWidget:
        """Aviso de que a tela mudou de tamanho (a escala da interface só é escolhida ao abrir o programa)."""
        bar = QWidget(); bar.setObjectName("scalebar")
        bar.setStyleSheet("#scalebar { background: rgba(255,255,255,0.05); border-bottom: 1px solid rgba(255,255,255,0.10); }")
        hl = QHBoxLayout(bar); hl.setContentsMargins(18, 6, 18, 6); hl.setSpacing(10)
        txt = QLabel(t("scale.msg")); txt.setStyleSheet("font-weight: 600;")
        go = QPushButton(t("scale.reopen")); go.setMinimumHeight(28); go.setCursor(Qt.PointingHandCursor)
        go.setStyleSheet(f"QPushButton {{ background: {theme.ACCENT}; color: white; border: none; border-radius: 8px; padding: 3px 16px; font-weight: 700; }}"
                         f"QPushButton:hover {{ background: {theme.ACCENT_HOVER}; }}")
        go.clicked.connect(self._reopen)
        no = QPushButton("✕"); no.setFlat(True); no.setFixedSize(28, 28); no.setCursor(Qt.PointingHandCursor)
        no.clicked.connect(lambda: (setattr(self, "_scale_dismissed", self._scale_want), bar.hide()))
        hl.addWidget(txt); hl.addStretch(); hl.addWidget(go); hl.addWidget(no)
        bar.setVisible(bool(getattr(self, "_scale_on", False)))
        return bar

    def _watch_screen(self):
        """Acompanha a tela da janela: se ela mudar de tamanho (outro monitor, resolução, área de trabalho remota)
        a ponto de pedir outra escala, avisa e oferece reabrir já ajustado."""
        h = self.windowHandle()
        if h is None or getattr(self, "_screen_watch", None) is not None:
            return
        self._screen_watch = h
        h.screenChanged.connect(lambda _s: self._check_scale())
        app = QApplication.instance()
        app.screenAdded.connect(lambda _s: self._check_scale())
        app.screenRemoved.connect(lambda _s: self._check_scale())
        for sc in app.screens():
            sc.availableGeometryChanged.connect(lambda _g: self._check_scale())
            sc.logicalDotsPerInchChanged.connect(lambda _d: self._check_scale())

    def _check_scale(self):
        h = self.windowHandle()
        sc = h.screen() if h is not None else QApplication.primaryScreen()
        if sc is None:
            return
        g = sc.availableGeometry()
        win_dpr = sc.devicePixelRatio() / SCALE  # o DPI do Windows, sem o nosso fator
        want = _needed_scale(g.width() * SCALE, g.height() * SCALE - 32, win_dpr)
        self._scale_want = want
        on = abs(want - SCALE) > 0.04 and getattr(self, "_scale_dismissed", None) != want
        self._scale_on = on
        self.scale_bar.setVisible(on)
        # no mínimo o que a tela atual comporta (a janela não pode passar da tela)
        self.setMinimumSize(min(DESIGN_W, g.width()), min(DESIGN_H, g.height() - 32))

    def _reopen(self):
        """Abre o programa de novo (com a escala certa para a tela atual) e fecha este."""
        import os

        from PySide6.QtCore import QProcess
        os.environ.pop("QT_SCALE_FACTOR", None)  # a nova cópia escolhe a escala sozinha
        if getattr(sys, "frozen", False):
            ok = QProcess.startDetached(sys.executable, sys.argv[1:])
        else:
            ok = QProcess.startDetached(sys.executable, ["-c", "from scope.gui.scanbody_app import run; run()"])
        ok = ok[0] if isinstance(ok, tuple) else ok
        if ok:
            self.close()

    def showEvent(self, e):
        super().showEvent(e)
        QTimer.singleShot(0, self._watch_screen)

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

    # ---------- módulos: catálogo, baixar, atualizar ----------
    def _check_modules(self):
        """Busca o catálogo no GitHub (em segundo plano): módulos para baixar e versões novas dos instalados."""
        import threading

        class _Sig(QObject):
            got = Signal(object)
        self._cat_sig = _Sig(self)
        self._cat_sig.got.connect(self._got_catalog)

        def work():
            try:
                cat = modules.catalog()
            except Exception:  # noqa: BLE001
                cat = []
            try:
                self._cat_sig.got.emit(cat)
            except RuntimeError:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _got_catalog(self, cat):
        self._catalog = cat
        self._refresh_home()
        self._mend()

    def _mend(self):
        """Baixa de novo, sem perguntar, o que estava instalado e se perdeu (ver `modules.repair`)."""
        import threading
        cat = self._catalog or []
        if modules.dev_mode() or self._downloading:
            return
        todo = [m for m in cat if m.kind == "module" and m.key in self._lost]
        todo += [m for m in modules.broken(cat) if m not in todo]
        self._lost = []
        if not todo:
            return
        self._downloading = todo[0].key

        class _Sig(QObject):
            done = Signal()
        sig = _Sig(self); self._mend_sig = sig

        def done():
            self._downloading = None
            self._rebuild_with_modules()
        sig.done.connect(done)

        def work():
            for m in todo:
                try:
                    modules.install(m, cat=cat)
                except Exception:  # noqa: BLE001  (sem rede: o cartão continua oferecendo baixar)
                    pass
            try:
                sig.done.emit()
            except RuntimeError:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _refresh_home(self):
        """Refaz só o início (as telas abertas dos módulos continuam como estão)."""
        cur = self.pages.currentIndex()
        old = self.pages.widget(HOME)
        self.pages.insertWidget(HOME, self._home(self._module_pages()))
        self.pages.removeWidget(old); old.deleteLater()
        self.pages.setCurrentIndex(cur)

    def _download(self, m, tile, update=False):
        import threading
        if self._downloading:
            return
        self._downloading = m.key
        btn = tile.download_button
        btn.setEnabled(False); btn.setText("  " + t("mods.installing.short", p=0))
        active = update and m.key in {x.key for x, _ in self._module_pages()}

        class _Sig(QObject):
            prog = Signal(float)
            done = Signal(object)
        sig = _Sig(self); self._dl_mod_sig = sig

        def prog(f):
            try:
                btn.setText("  " + t("mods.installing.short", p=int(f * 100)))
            except RuntimeError:
                pass
        sig.prog.connect(prog)
        sig.done.connect(lambda res: self._downloaded_module(m, res, active))

        def work():
            try:
                res = modules.install(m, progress=sig.prog.emit, staged=active, cat=self._catalog or [])
            except Exception as exc:  # noqa: BLE001
                res = exc
            try:
                sig.done.emit(res)
            except RuntimeError:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _downloaded_module(self, m, res, staged):
        self._downloading = None
        name = m.label(i18n.language())
        if isinstance(res, Exception):
            QMessageBox.warning(self, name, t("mods.fail", e=str(res)))
            self._refresh_home()
            return
        if staged:  # atualização de um módulo aberto: entra quando o Scope reabrir
            self._staged.add(m.key)
            self._refresh_home()
            if QMessageBox.question(self, name, t("mods.updated", m=name, v=m.version)) == QMessageBox.Yes:
                self._reopen()
            return
        self._rebuild_with_modules()

    def _rebuild_with_modules(self):
        if any(v is not None and getattr(v, "unsaved", lambda: False)() for v in self.views.values()):
            if QMessageBox.question(self, t("dlg.discard.title"), t("dlg.discard")) != QMessageBox.Yes:
                self._refresh_home()
                return
        self._shutdown_views()
        self._views = None
        self._build(HOME)
        self._load_views()  # o código do módulo novo carrega em segundo plano, como na abertura

    def _remove_module(self, m):
        name = m.label(i18n.language())
        if QMessageBox.question(self, name, t("mods.remove.confirm", m=name)) != QMessageBox.Yes:
            return
        self._shutdown_views()
        for v in self.views.values():
            if v is not None:
                v.setParent(None)
        try:
            modules.uninstall(m.key)
        except OSError as exc:
            QMessageBox.warning(self, name, t("mods.fail", e=str(exc)))
        self._build(HOME)

    def _home(self, pages) -> QWidget:
        from datetime import datetime
        w = QWidget(); w.setObjectName("page")
        lay = QVBoxLayout(w); lay.setContentsMargins(64, 44, 64, 28); lay.setSpacing(6)
        eb = QLabel("SCOPE"); eb.setStyleSheet(f"color: {theme.ACCENT_HOVER}; font-size: 9pt; font-weight: 600; letter-spacing: 2px;")
        h = datetime.now().hour
        greet = t("home.morning") if 5 <= h < 12 else (t("home.afternoon") if 12 <= h < 18 else t("home.evening"))
        g = QLabel(greet); g.setStyleSheet(f"font-family: {theme.FONT_DISPLAY}; font-size: 30pt; font-weight: 700;")
        s = QLabel(t("home.title")); s.setStyleSheet(f"color: {theme.MUTED}; font-size: 12pt;")
        lay.addWidget(eb); lay.addWidget(g); lay.addWidget(s); lay.addSpacing(26)

        lang = i18n.language()
        grid = QGridLayout(); grid.setHorizontalSpacing(20); grid.setVerticalSpacing(20)
        cat = {m.key: m for m in (self._catalog or []) if m.kind == "module"}
        ups = modules.updates(self._catalog or []) if self._catalog else {}
        tiles = []
        for i, (m, pg) in enumerate(pages):
            c = _Tile(pg.icon, pg.title(lang), pg.desc(lang))
            c.badge.setVisible(m.beta)
            c.clicked.connect(lambda k=FIRST + i: self.go(k))
            if not m.dev:
                first = pg.key == m.page_list()[0].key
                if first and m.key in ups:
                    nb = ups[m.key]
                    c.download_button = c.add_button(t("mods.update"), "rerun", primary=True)
                    c.download_button.clicked.connect(lambda _c=False, mm=nb, cc=c: self._download(mm, cc, update=True))
                    c.set_note(t("mods.newer", v=nb.version))
                elif first and m.key in self._staged:
                    c.set_note(t("mods.next"))
                if first:
                    more = c.add_button("", "more", tip=t("mods.more"))
                    menu = QMenu(more)
                    menu.addAction(icon("trash", theme.TEXT), t("mods.remove")).triggered.connect(
                        lambda _c=False, mm=m: self._remove_module(mm))
                    more.clicked.connect(lambda _c=False, b=more, mn=menu: mn.exec(b.mapToGlobal(b.rect().bottomLeft())))
            tiles.append(c)
        have = {m.key for m, _ in pages}
        for m in cat.values():  # o que dá para baixar: apagado, com o botão
            if m.key in have:
                continue
            c = _Tile(m.icon, m.label(lang), m.text(lang), enabled=False)
            c.badge.setVisible(m.beta)
            c.download_button = c.add_button(t("mods.install"), "load", primary=True)
            c.download_button.clicked.connect(lambda _c=False, mm=m, cc=c: self._download(mm, cc))
            # o tamanho do módulo e, à parte, o das bibliotecas comuns, que só são baixadas uma vez
            mb, base = max(m.size / 1e6, 0.1), (modules.download_size(m, self._catalog or []) - m.size) / 1e6
            c.set_note(t("mods.size.base", mb=i18n.num(mb, 1), base=i18n.num(base, 0)) if base > 0.5 else
                       t("mods.size", mb=i18n.num(mb, 1)))
            tiles.append(c)
        cols = 3 if len(tiles) > 4 or len(tiles) == 3 else 2
        for i, c in enumerate(tiles):
            grid.addWidget(c, i // cols, i % cols)
        for k in range(cols):
            grid.setColumnStretch(k, 1)
        if not tiles:
            empty = QLabel(t("mods.offline") if self._catalog is not None else t("mods.loading"))
            empty.setStyleSheet(f"color: {theme.MUTED}; font-size: 11pt;")
            grid.addWidget(empty, 0, 0)
        box = QWidget(); box.setMaximumWidth(1180); box.setLayout(grid)
        lay.addWidget(box)
        lay.addStretch(1)
        # créditos
        link = f"color: {theme.ACCENT_HOVER}; text-decoration: none;"
        cr = QLabel(f"<span style='color:{theme.MUTED}'>{t('credits.by')}</span> <b>Rodrigo Pereira Cobo</b>"
                    f" &nbsp;·&nbsp; <a style='{link}' href='{LINKEDIN}'>LinkedIn</a>"
                    f" &nbsp;·&nbsp; <a style='{link}' href='{GITHUB}'>GitHub</a>")
        cr.setTextFormat(Qt.RichText); cr.setOpenExternalLinks(True); cr.setAlignment(Qt.AlignCenter)
        cr.setStyleSheet("font-size: 9.5pt;")
        foot = QHBoxLayout(); foot.setSpacing(18); foot.addStretch(1); foot.addWidget(cr)
        cup = QPushButton(icon("coffee", theme.ACCENT_HOVER), "  " + t("donate.button")); cup.setMinimumHeight(34)
        cup.setCursor(Qt.PointingHandCursor); cup.clicked.connect(self._donate)
        foot.addWidget(cup); foot.addStretch(1)
        lay.addLayout(foot)
        return w

    def _donate(self):
        from .donate import DonateDialog
        DonateDialog(self).exec()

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
        if any(v is not None and getattr(v, "unsaved", lambda: False)() for v in self.views.values()):
            if QMessageBox.question(self, t("dlg.discard.title"), t("dlg.discard")) != QMessageBox.Yes:
                return
        page = self.pages.currentIndex()
        self.settings.setValue("language", code)
        i18n.set_language(code)
        self._shutdown_views()
        self._build(page)

    def go(self, page: int):
        self.pages.setCurrentIndex(page)
        for k, b in self.nav.items():
            b.setChecked(k == page)

    def closeEvent(self, e):
        self._shutdown_views()
        super().closeEvent(e)


# Tamanho para o qual as telas foram desenhadas (área útil da janela, em pixels lógicos). Numa tela menor que
# isso (notebook, escala do Windows em 125–150%), tudo é reduzido na mesma proporção em vez de espremido.
DESIGN_W, DESIGN_H = 1180, 780


SCALE = 1.0  # fator aplicado nesta sessão (QT_SCALE_FACTOR)


def _needed_scale(w: float, h: float, dpr: float) -> float:
    """Fator para a área útil `w`×`h` (pixels lógicos, já sem a barra de título) caber no tamanho de referência.
    Arredondado para que o fator final de pixels (DPI do Windows × este) caia em múltiplos de 1/8: frações
    quebradas deixam bordas e textos dos botões tortos."""
    need = min(1.0, w / DESIGN_W, h / DESIGN_H)
    if need >= 0.98:
        return 1.0
    eff = max(0.5, int(need * dpr * 8) / 8)  # para baixo: tem de caber
    return max(0.6, eff / dpr)


def _work_area() -> tuple[float, float, float] | None:
    """Área de trabalho da tela principal em pixels lógicos e o fator de DPI do Windows (antes do Qt)."""
    import ctypes
    from ctypes import wintypes
    u = ctypes.windll.user32
    r = wintypes.RECT()
    u.SystemParametersInfoW(0x0030, 0, ctypes.byref(r), 0)  # SPI_GETWORKAREA
    w, h = r.right - r.left, r.bottom - r.top
    try:
        mon = u.MonitorFromPoint(wintypes.POINT(r.left + 1, r.top + 1), 1)
        x, y = ctypes.c_uint(), ctypes.c_uint()
        ctypes.windll.shcore.GetDpiForMonitor(mon, 0, ctypes.byref(x), ctypes.byref(y))
        dpr = (x.value or 96) / 96
    except Exception:  # noqa: BLE001
        dpr = 1.0
    if not u.IsProcessDPIAware():
        # sem DPI declarado (rodando pelo Python) o Windows diz 96 dpi; a razão entre a resolução física e a
        # lógica dá o fator verdadeiro (125%, 150%...)
        try:
            dc = u.GetDC(0)
            g = ctypes.windll.gdi32
            phys, logi = g.GetDeviceCaps(dc, 118), g.GetDeviceCaps(dc, 8)  # DESKTOPHORZRES, HORZRES
            u.ReleaseDC(0, dc)
            if logi > 0 and phys > logi:
                dpr = max(dpr, phys / logi)
        except Exception:  # noqa: BLE001
            pass
    if u.IsProcessDPIAware():  # executável com manifesto de DPI: a área vem em pixels físicos
        w, h = w / dpr, h / dpr
    return w, h - 32, dpr  # menos a barra de título


def _fit_scale() -> None:
    """Escolhe o fator de escala da interface pela tela em que o programa abre (antes de criar o QApplication).
    Em tela grande fica 1 (nada muda); em tela pequena tudo diminui na mesma proporção, sem espremer."""
    import os
    global SCALE
    if os.environ.get("QT_SCALE_FACTOR") or sys.platform != "win32":
        return
    try:
        area = _work_area()
    except Exception:  # noqa: BLE001
        return
    if not area or area[0] <= 0 or area[1] <= 0:
        return
    f = _needed_scale(*area)
    if f < 1.0:
        SCALE = f
        os.environ["QT_SCALE_FACTOR"] = f"{f:.4f}"


class _FullRepaint(QObject):
    """Com a interface em escala fracionária, o Qt redesenha ao passar o mouse só um retângulo arredondado da
    parte que mudou (a aba, o botão) e corta pedaços: metade do realce aparece, a outra fica. Aqui o controle
    inteiro, com 2 px de folga em volta, é redesenhado a cada entrada, saída e movimento do mouse."""

    _EVENTS = {QEvent.Enter, QEvent.Leave, QEvent.HoverEnter, QEvent.HoverLeave, QEvent.HoverMove,
               QEvent.MouseButtonPress, QEvent.MouseButtonRelease}

    def eventFilter(self, obj, ev):
        if ev.type() in self._EVENTS and isinstance(obj, QWidget) and obj.isVisible():
            parent = obj.parentWidget()
            if parent is not None:
                parent.update(obj.geometry().adjusted(-2, -2, 2, 2))
            obj.update()
        return False


def _crisp_text(app) -> None:
    """Texto sem "hinting" (o encaixe de cada letra na grade de pixels): com a interface reduzida as letras ficam
    pequenas e o encaixe arredonda o avanço de cada uma, juntando palavras ("Instalarbibliotecas") e separando
    letras. Sem ele as posições são fracionárias e o espaçamento sai certo."""
    from PySide6.QtGui import QFont
    f = app.font()
    f.setHintingPreference(QFont.PreferNoHinting)
    app.setFont(f)


def run(files: list[str] | None = None, auto_close_ms: int | None = None, screenshot: str | None = None) -> int:
    if not QApplication.instance():
        _fit_scale()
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
    _crisp_text(app)
    dpr = app.primaryScreen().devicePixelRatio()  # já com o nosso fator (QT_SCALE_FACTOR)
    if abs(dpr - round(dpr)) > 1e-3:
        app._full_repaint = _FullRepaint(app)
        app.installEventFilter(app._full_repaint)
    app.setStyleSheet(theme.QSS)
    saved = QSettings("Scope", "Scope").value("language", "")
    i18n.set_language(saved if saved in LANGUAGES else i18n.detect_system_language())
    if admin_drop.is_admin():
        app._admin_drop = admin_drop.AdminDrop(app)
    w = MainWindow(files)
    w.showMaximized()
    if auto_close_ms:
        from PySide6.QtCore import QTimer

        def finish():
            if screenshot:
                w.grab().save(screenshot)
            w.close()
        QTimer.singleShot(auto_close_ms, finish)
    code = app.exec()
    from .widgets import end_process, finish_tasks
    if not finish_tasks():  # uma busca em andamento: encerra sem destruir a tarefa em execução (o Qt abortaria)
        QSettings("Scope", "Scope").sync()
        end_process(code)
    return code

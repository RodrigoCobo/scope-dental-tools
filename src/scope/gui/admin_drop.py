"""Arrastar e soltar com o programa aberto como administrador.

O Windows não deixa um programa comum (o Explorer) falar com um de administrador: o arrastar mostra o sinal de proibido.
O caminho antigo de soltar arquivos (WM_DROPFILES) pode ser liberado janela por janela; aqui ele chega e vira o mesmo
evento de soltar que as telas já tratam. Sem administrador nada disto é ligado."""

from __future__ import annotations

import sys

from PySide6.QtCore import QAbstractNativeEventFilter, QEvent, QMimeData, QObject, QPointF, Qt, QTimer, QUrl
from PySide6.QtGui import QCursor, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QApplication, QWidget

WM_DROPFILES = 0x0233


def is_admin() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001
        return False


def deliver(paths: list[str], w: QWidget | None, at: QPointF) -> bool:
    """Entrega os arquivos à primeira tela, de `w` para cima, que os aceite."""
    mime = QMimeData(); mime.setUrls([QUrl.fromLocalFile(p) for p in paths])
    while w is not None:
        if w.acceptDrops() and w.isEnabled():
            pos = QPointF(w.mapFromGlobal(at))
            enter = QDragEnterEvent(pos.toPoint(), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
            enter.setAccepted(False)
            QApplication.sendEvent(w, enter)
            if enter.isAccepted():
                QApplication.sendEvent(w, QDropEvent(pos, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
                return True
        w = w.parentWidget()
    return False


class AdminDrop(QObject, QAbstractNativeEventFilter):
    def __init__(self, app):
        QObject.__init__(self, app)
        QAbstractNativeEventFilter.__init__(self)
        self._later = QTimer(self); self._later.setSingleShot(True); self._later.setInterval(50)
        self._later.timeout.connect(self.arm)
        app.installNativeEventFilter(self)
        app.installEventFilter(self)

    def eventFilter(self, obj, ev):
        # janelas novas (também as vistas 3D, que são janelas do Windows dentro da nossa)
        if ev.type() in (QEvent.Show, QEvent.WinIdChange) and isinstance(obj, QWidget) \
                and (obj.isWindow() or obj.testAttribute(Qt.WA_NativeWindow)):
            self._later.start()
        return False

    def arm(self):
        import ctypes
        from ctypes import wintypes
        user, shell, ole = ctypes.windll.user32, ctypes.windll.shell32, ctypes.windll.ole32
        for w in QApplication.allWidgets():
            if not (w.isWindow() and w.isVisible() or w.testAttribute(Qt.WA_NativeWindow)) or not w.internalWinId():
                continue
            h = wintypes.HWND(int(w.internalWinId()))
            ole.RevokeDragDrop(h)  # o arrastar moderno teria prioridade, e é ele que o Windows proíbe
            for msg in (WM_DROPFILES, 0x004A, 0x0049):
                user.ChangeWindowMessageFilterEx(h, msg, 1, None)
            shell.DragAcceptFiles(h, True)

    def nativeEventFilter(self, kind, message):
        if kind == b"windows_generic_MSG":
            from ctypes import wintypes
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_DROPFILES:
                paths = _files(msg.wParam)
                at = QCursor.pos()
                if paths:
                    # fora do aviso do Windows: a tela pode abrir uma pergunta, e o Explorer ficaria esperando
                    QTimer.singleShot(0, lambda: deliver(paths, QApplication.widgetAt(at), QPointF(at)))
                return True, 0
        return False, 0


def _files(handle) -> list[str]:
    import ctypes
    from ctypes import wintypes
    shell = ctypes.windll.shell32
    shell.DragQueryFileW.argtypes = [ctypes.c_void_p, wintypes.UINT, wintypes.LPWSTR, wintypes.UINT]
    shell.DragFinish.argtypes = [ctypes.c_void_p]
    out = []
    for i in range(shell.DragQueryFileW(handle, 0xFFFFFFFF, None, 0)):
        n = shell.DragQueryFileW(handle, i, None, 0)
        buf = ctypes.create_unicode_buffer(n + 1)
        shell.DragQueryFileW(handle, i, buf, n + 1)
        out.append(buf.value)
    shell.DragFinish(handle)
    return out

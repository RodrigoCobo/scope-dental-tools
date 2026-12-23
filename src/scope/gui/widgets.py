"""Componentes reutilizáveis da interface."""

from __future__ import annotations

import atexit
import traceback

from PySide6.QtCore import QObject, QSize, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from . import theme
from .icons import icon, illustration, pixmap


class Task(QObject):
    """Executa uma função numa thread e devolve o resultado por sinais."""
    progress = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs

    def run(self):
        try:
            self.finished.emit(self.fn(*self.args, progress=self.progress.emit, **self.kwargs))
        except Exception:
            self.failed.emit(traceback.format_exc())


class _Relay(QObject):
    """Vive na thread da interface: os sinais da tarefa chegam aqui enfileirados e os callbacks rodam nela
    (funções locais e lambdas ligadas direto ao sinal da tarefa rodariam na thread da tarefa)."""
    progress = Signal(str)
    finished = Signal(object)
    failed = Signal(str)
    release = None  # solta as referências da tarefa

    @Slot()
    def cleanup(self):
        """Roda na thread da interface: soltar a QThread de dentro dela mesma a destruiria ainda em execução."""
        if self.release is not None:
            self.release(); self.release = None
        self.deleteLater()


_ALIVE: set = set()  # tarefas em andamento de todas as telas: nenhuma QThread é destruída enquanto roda


def _wait_threads():
    """Fechar o programa com um cálculo em segundo plano: espera ele parar (destruir a thread em execução derruba o
    programa na saída)."""
    for _task, th in list(_ALIVE):
        try:
            th.quit(); th.wait(20000)
        except RuntimeError:  # o Qt já a destruiu
            pass


atexit.register(_wait_threads)



def disposable(fn):
    """Marca uma tarefa que não grava nada (busca, leitura): ao sair do programa ela pode ser interrompida."""
    fn.disposable = True
    return fn


def finish_tasks(limit: float = 60.0) -> bool:
    """Ao sair do programa: espera as tarefas em andamento (um arquivo sendo salvo termina de gravar); as
    descartáveis, só um instante. Devolve False se alguma ainda está rodando."""
    import time

    from PySide6.QtCore import QCoreApplication
    start = time.monotonic()

    def waiting():
        spent = time.monotonic() - start
        return any(th.isRunning() and spent < (0.5 if getattr(k.fn, "disposable", False) else limit)
                   for k, th in _ALIVE)
    while waiting():
        QCoreApplication.processEvents()
        time.sleep(0.02)
    return not any(th.isRunning() for _, th in _ALIVE)


def end_process(code: int) -> None:
    """Encerra já, sem desmontar nada: com tarefas em execução, a saída normal (e até os._exit, que descarrega as
    DLLs com threads usando-as) terminaria em erro."""
    import os
    import sys
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.TerminateProcess(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_uint(code))
    os._exit(code)


def start_task(owner, fn, *args, on_done, on_fail, on_progress=None, **kwargs):
    """Cria a thread, conecta os sinais e guarda as referências em `owner` (evita coleta de lixo)."""
    thread = QThread()
    task = Task(fn, *args, **kwargs)
    task.moveToThread(thread)
    thread.started.connect(task.run)
    relay = _Relay(owner)
    task.progress.connect(relay.progress)
    task.finished.connect(relay.finished)
    task.failed.connect(relay.failed)
    if on_progress:
        relay.progress.connect(on_progress)
    relay.finished.connect(on_done)
    relay.failed.connect(on_fail)
    task.finished.connect(thread.quit)
    task.failed.connect(thread.quit)
    # uma tarefa pode começar outra ao terminar: as anteriores ficam guardadas até a thread parar de
    # verdade (destruir uma QThread em execução derruba o programa)
    for old in [x for x in _ALIVE if x[1].isFinished()]:  # de telas que fecharam antes de a tarefa acabar
        old[1].wait(); _ALIVE.discard(old)
    running = owner.__dict__.setdefault("_running_tasks", set())
    running.add((task, thread)); _ALIVE.add((task, thread))

    def release():
        thread.wait()  # "finished" é emitido um instante antes de a thread parar
        running.discard((task, thread)); _ALIVE.discard((task, thread))
    relay.release = release
    thread.finished.connect(relay.cleanup, Qt.QueuedConnection)
    owner._task, owner._thread = task, thread
    thread.start()
    return thread


class Stepper(QFrame):
    """Indicador de etapas: Carregar — Configuração — Avaliação — Salvar."""
    STEPS = ["Carregar", "Configuração", "Avaliação", "Salvar"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("pill")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 14, 4)
        lay.setSpacing(6)
        self.lines, self.steps = [], []
        for i, name in enumerate(self.STEPS):
            if i:
                line = QFrame(); line.setFixedSize(26, 2)
                lay.addWidget(line)
                self.lines.append(line)
            badge, label = QLabel(), QLabel(name)
            box = QFrame(); bl = QHBoxLayout(box); bl.setContentsMargins(6, 3, 10, 3); bl.setSpacing(6)
            bl.addWidget(badge); bl.addWidget(label)
            lay.addWidget(box)
            self.steps.append((box, badge, label))
        self.set_state(0, 0)

    def set_state(self, current: int, done_until: int):
        """`current`: etapa atual; etapas com índice < `done_until` aparecem concluídas."""
        for i, (box, badge, label) in enumerate(self.steps):
            if i == current:
                badge.setPixmap(_circle(theme.ACCENT, text=str(i + 1)))
                box.setStyleSheet(f"background: {theme.ACCENT_DIM}; border-radius: 13px;")
            elif i < done_until:
                badge.setPixmap(_circle(theme.ACCENT, check=True))
                box.setStyleSheet("")
            else:
                badge.setPixmap(_circle(None, text=str(i + 1)))
                box.setStyleSheet("")
            label.setStyleSheet(f"color: {theme.TEXT if (i <= current or i < done_until) else theme.MUTED};")
        for i, line in enumerate(self.lines):
            line.setStyleSheet(f"background: {theme.ACCENT if i + 1 <= max(current, done_until) else '#444'};")


def _circle(fill, text="", check=False, d=20):
    from PySide6.QtGui import QPixmap
    pm = QPixmap(d * 2, d * 2); pm.setDevicePixelRatio(2); pm.fill(Qt.transparent)
    p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing)
    if fill:
        p.setBrush(QColor(fill)); p.setPen(Qt.NoPen)
    else:
        p.setBrush(Qt.NoBrush); p.setPen(QPen(QColor("#88898c"), 1.2))
    p.drawEllipse(1, 1, d - 2, d - 2)
    if check:
        p.drawPixmap(3, 3, pixmap("check", d - 6, "white"))
    elif text:
        p.setPen(QColor("white" if fill else "#bbbcbf"))
        f = p.font(); f.setPointSizeF(7.5); f.setBold(True); p.setFont(f)
        p.drawText(0, 0, d, d, Qt.AlignCenter, text)
    p.end()
    return pm


class DropZone(QFrame):
    """Área tracejada que aceita arquivos arrastados e abre o diálogo ao ser clicada."""
    filesDropped = Signal(list)
    clicked = Signal()

    def __init__(self, parent=None, title: str | None = None, subtitle: str | None = None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self._hover = False
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(20, 20, 20, 20)
        self.empty = QWidget()
        el = QVBoxLayout(self.empty); el.setAlignment(Qt.AlignCenter)
        ic = QLabel(); ic.setPixmap(pixmap("upload", 48, "#cdced1")); ic.setAlignment(Qt.AlignCenter)
        t = QLabel(title or "Arraste e solte"); t.setObjectName("h2"); t.setAlignment(Qt.AlignCenter)
        s = QLabel(subtitle or "Solte aqui os escaneamentos (STL, PLY, OBJ) ou clique para procurar"); s.setObjectName("muted")
        s.setAlignment(Qt.AlignCenter)
        for w in (ic, t, s):
            el.addWidget(w)
        self.lay.addWidget(self.empty)
        self._style()

    def _style(self):
        color = theme.ACCENT if self._hover else "#36393e"
        self.setStyleSheet(f"DropZone {{ background: {theme.SURFACE if not self._hover else '#1c2a28'}; "
                           f"border: 1.5px dashed {color}; border-radius: 10px; }}")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction(); self._hover = True; self._style()

    def dragLeaveEvent(self, e):
        self._hover = False; self._style()

    def dropEvent(self, e):
        self._hover = False; self._style()
        self.filesDropped.emit([u.toLocalFile() for u in e.mimeData().urls()])

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.empty.isVisible():
            self.clicked.emit()


class WorkflowCard(QFrame):
    started = Signal()

    def __init__(self, kind, title, text, button="Iniciar projeto", enabled=True, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setFixedWidth(340)
        lay = QVBoxLayout(self); lay.setContentsMargins(16, 16, 16, 18); lay.setSpacing(8)
        img = QLabel(); img.setPixmap(illustration(kind, 308, 132)); lay.addWidget(img)
        t = QLabel(title); t.setObjectName("h2"); lay.addWidget(t)
        d = QLabel(text); d.setObjectName("muted"); d.setWordWrap(True); lay.addWidget(d)
        b = QPushButton(button if enabled else "Em breve")
        b.setObjectName("accent"); b.setEnabled(enabled); b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(self.started)
        row = QHBoxLayout(); row.addWidget(b); row.addStretch()
        lay.addStretch(1)  # o botão fica sempre embaixo (cartões lado a lado com os botões alinhados)
        lay.addSpacing(6); lay.addLayout(row)
        if not enabled:
            img.setStyleSheet("opacity: 0.5;")


def rail_button(name, text, checkable=True):
    b = QToolButton()
    b.setObjectName("rail")
    b.setIcon(icon(name, "#d6d7da", "white"))
    b.setIconSize(QSize(22, 22))
    b.setText(text)
    b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
    b.setCheckable(checkable)
    b.setFixedWidth(70)
    b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    b.setCursor(Qt.PointingHandCursor)
    return b


def tool_button(name, tip, checkable=False):
    b = QToolButton()
    b.setObjectName("tool")
    b.setIcon(icon(name, "#d6d7da", "white"))
    b.setIconSize(QSize(20, 20))
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setCursor(Qt.PointingHandCursor)
    return b


def round_button(name, white=True, size=48):
    b = QPushButton()
    b.setObjectName("round" if white else "ghost")
    b.setIcon(icon(name, "#111419" if white else "#dedfe2"))
    b.setIconSize(QSize(20, 20))
    b.setFixedSize(size, size)
    b.setCursor(Qt.PointingHandCursor)
    if not white:
        b.setStyleSheet(f"QPushButton {{ border-radius: {size // 2}px; }}")
    return b


def section_title(text):
    l = QLabel(text.upper())
    l.setObjectName("caption")
    return l


def chip(text, color):
    l = QLabel(text)
    l.setStyleSheet(f"background: {color}22; color: {color}; border: 1px solid {color}66; border-radius: 9px;"
                    f" padding: 1px 8px; font-size: 8pt;")
    return l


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
        self._raw = float(v)
        span = self._max - self._min
        self._target = 100.0 * (float(v) - self._min) / span if span > 0 else float(v)
        if v <= self._min:
            self._shown = 0.0

    def value(self):
        return int(getattr(self, "_raw", self._target))

    def maximum(self):
        return self._max

    def setFormat(self, _fmt):                      # compatível com QProgressBar (o texto fica no anel)
        pass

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
        # o fundo é transparente: quem apaga o quadro anterior é o pai. Com a interface em escala fracionária o
        # retângulo arredondado deixa restos (rastros dos pontinhos); o pai redesenha com folga
        par = self.parentWidget()
        if par is not None:
            par.update(self.geometry().adjusted(-2, -2, 2, 2))
        else:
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

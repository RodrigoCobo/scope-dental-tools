"""Janela "Pague um café": doação em Bitcoin, com o QR code do valor escolhido.

O QR é feito aqui mesmo (o hub não traz bibliotecas): versão 4, correção L, modo byte, máscara 0. Cabem 78 letras, e o
endereço com o valor (padrão BIP 21) usa 68."""

from __future__ import annotations

import re

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSlider, QVBoxLayout

from .. import i18n
from ..i18n import t
from . import theme
from .icons import icon

ADDRESS = "bc1qt70xftqksp7ucsndfnavwpyuzfwjxrclwewgxg"
AMOUNTS = (0, 10_000, 20_000, 30_000, 50_000, 100_000, 200_000, 300_000, 500_000, 1_000_000, 2_000_000, 5_000_000,
           10_000_000)  # satoshis; 0: quem doa escolhe na carteira
LEAST, MOST = 546, 21_000_000 * 10 ** 8  # menos que isso a rede não aceita; mais não existe
SIZE, DATA, CHECK = 33, 80, 20  # módulos do lado, bytes de dados e de correção


def uri(sats: int) -> str:
    return f"bitcoin:{ADDRESS}" + (f"?amount={sats // 10 ** 8}.{sats % 10 ** 8:08d}" if sats else "")


def parse(text: str) -> int | None:
    """Satoshis de um valor em BTC digitado (com vírgula ou ponto); 0 se vazio, None se não for um valor válido."""
    text = text.strip()
    if not text:
        return 0
    m = re.fullmatch(r"([0-9]{0,8})(?:[.,]([0-9]{0,8}))?", text)
    if not m:
        return None
    sats = int(m[1] or 0) * 10 ** 8 + int((m[2] or "").ljust(8, "0"))
    return sats if LEAST <= sats <= MOST else None


def qr(text: str) -> list[list[bool]]:
    """Matriz do QR code (True: preto), sem a margem branca."""
    raw = text.encode("ascii")
    if len(raw) > DATA - 2:
        raise ValueError("texto longo demais")
    bits = "0100" + f"{len(raw):08b}" + "".join(f"{b:08b}" for b in raw) + "0000"
    data = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    data += [(0xEC, 0x11)[i % 2] for i in range(DATA - len(data))]
    # Reed-Solomon em GF(256)
    exp, x = [], 1
    for _ in range(255):
        exp.append(x)
        x = x << 1 ^ (0x11D if x & 128 else 0)
    log = {v: i for i, v in enumerate(exp)}
    mul = lambda a, b: exp[(log[a] + log[b]) % 255] if a and b else 0  # noqa: E731
    gen = [1]
    for i in range(CHECK):
        gen = [a ^ mul(b, exp[i]) for a, b in zip(gen + [0], [0] + gen)]
    rest = data + [0] * CHECK
    for i in range(DATA):
        k = rest[i]
        for j, g in enumerate(gen):
            rest[i + j] ^= mul(g, k)
    stream = "".join(f"{b:08b}" for b in data + rest[DATA:]) + "0" * 7
    m: list[list] = [[None] * SIZE for _ in range(SIZE)]
    for r0, c0 in ((0, 0), (0, SIZE - 7), (SIZE - 7, 0)):  # os três cantos
        for r in range(-1, 8):
            for c in range(-1, 8):
                if 0 <= r0 + r < SIZE and 0 <= c0 + c < SIZE:
                    d = max(abs(r - 3), abs(c - 3))
                    m[r0 + r][c0 + c] = d in (0, 1, 3)
    for r in range(-2, 3):  # alinhamento
        for c in range(-2, 3):
            m[26 + r][26 + c] = max(abs(r), abs(c)) != 1
    for i in range(8, SIZE - 8):
        m[6][i] = m[i][6] = i % 2 == 0
    m[SIZE - 8][8] = True
    fmt = "111011111000100"  # correção L, máscara 0
    for i, b in enumerate(fmt):
        on = b == "1"
        r, c = (8, i) if i < 6 else (8, 7) if i == 6 else (8, 8) if i == 7 else (7, 8) if i == 8 else (14 - i, 8)
        m[r][c] = on
        r, c = (SIZE - 1 - i, 8) if i < 7 else (8, SIZE - 15 + i)
        m[r][c] = on
    at, col, up = 0, SIZE - 1, True
    while col > 0:
        if col == 6:
            col -= 1
        for r in range(SIZE - 1, -1, -1) if up else range(SIZE):
            for c in (col, col - 1):
                if m[r][c] is None:
                    m[r][c] = (stream[at] == "1") != ((r + c) % 2 == 0)
                    at += 1
        col, up = col - 2, not up
    return m


def qr_pixmap(text: str, side: int = 264, ratio: float = 1.0) -> QPixmap:
    m = qr(text)
    n = SIZE + 8  # a margem branca faz parte do código
    px = max(1, int(side * ratio) // n)
    pm = QPixmap(n * px, n * px)
    pm.fill(Qt.white)
    p = QPainter(pm)
    for r, row in enumerate(m):
        for c, on in enumerate(row):
            if on:
                p.fillRect((c + 4) * px, (r + 4) * px, px, px, QColor("black"))
    p.end()
    pm.setDevicePixelRatio(ratio)
    return pm


class DonateDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(t("donate.button"))
        self.setFixedWidth(400)
        lay = QVBoxLayout(self); lay.setContentsMargins(26, 22, 26, 22); lay.setSpacing(12)
        head = QLabel(t("donate.button")); head.setObjectName("h2"); head.setAlignment(Qt.AlignCenter)
        text = QLabel(t("donate.text")); text.setWordWrap(True); text.setAlignment(Qt.AlignCenter)
        text.setStyleSheet(f"color: {theme.MUTED};")
        lay.addWidget(head); lay.addWidget(text)
        self.code = QLabel(); self.code.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.code)
        line = QHBoxLayout(); line.setSpacing(8)
        self.amount = QLineEdit(); self.amount.setAlignment(Qt.AlignCenter); self.amount.setMaxLength(17)
        self.amount.setPlaceholderText(t("donate.any")); self.amount.setAccessibleName(t("donate.amount") + " (BTC)")
        self.amount.textChanged.connect(self._typed)
        unit = QLabel("BTC"); unit.setStyleSheet("font-size: 13pt; font-weight: 700;")
        line.addWidget(self.amount, 1); line.addWidget(unit)
        lay.addLayout(line)
        self.slider = QSlider(Qt.Horizontal); self.slider.setRange(0, len(AMOUNTS) - 1); self.slider.setPageStep(1)
        self.slider.setAccessibleName(t("donate.amount")); self.slider.setToolTip(t("donate.amount"))
        self.slider.valueChanged.connect(self._slid)
        lay.addWidget(self.slider)
        addr = QLabel(ADDRESS); addr.setAlignment(Qt.AlignCenter); addr.setTextInteractionFlags(Qt.TextSelectableByMouse)
        addr.setStyleSheet(f"color: {theme.MUTED}; font-size: 8.5pt;")
        lay.addWidget(addr)
        row = QHBoxLayout()
        self.copy = QPushButton(icon("report"), "  " + t("donate.copy")); self.copy.setMinimumHeight(38)
        self.copy.setAutoDefault(False)  # Enter no valor não copia
        self.copy.setCursor(Qt.PointingHandCursor); self.copy.clicked.connect(self._copy)
        row.addWidget(self.copy); lay.addLayout(row)
        self._back = QTimer(self); self._back.setSingleShot(True); self._back.setInterval(1800)
        self._back.timeout.connect(lambda: self.copy.setText("  " + t("donate.copy")))
        self.slider.setValue(3)
        self.setFocusPolicy(Qt.StrongFocus); self.setFocus()  # abre sem o cursor piscando no valor

    def _slid(self, i: int):
        sats = AMOUNTS[i]
        digits = f"{sats / 1e8:.8f}".rstrip("0").partition(".")[2]
        self.amount.setText(i18n.num(sats / 1e8, len(digits)) if sats else "")

    def _typed(self, text: str):
        sats = parse(text)
        color = theme.BORDER if sats is not None else "#d9534f"
        self.amount.setStyleSheet(f"font-size: 15pt; font-weight: 700; padding: 6px; border: 1px solid {color};")
        if sats is None:  # sem um valor certo não há código: o antigo cobraria outra quantia
            blank = QPixmap(self.code.pixmap().size()); blank.setDevicePixelRatio(self.devicePixelRatioF())
            blank.fill(Qt.transparent)
            self.code.setPixmap(blank)
            return
        self.code.setPixmap(qr_pixmap(uri(sats), ratio=self.devicePixelRatioF()))
        with QSignalBlocker(self.slider):  # o controle acompanha o que foi digitado
            self.slider.setValue(min(range(len(AMOUNTS)), key=lambda i: abs(AMOUNTS[i] - sats)))

    def _copy(self):
        QGuiApplication.clipboard().setText(ADDRESS)
        self.copy.setText("  " + t("donate.copied"))
        self._back.start()

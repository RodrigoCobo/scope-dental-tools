"""Bandeiras desenhadas por código (o Windows não mostra emojis de bandeira)."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

W, H = 30, 20


def _bands(p, colors, vertical=False, weights=None):
    weights = weights or [1] * len(colors)
    total = sum(weights)
    pos = 0.0
    for c, w in zip(colors, weights):
        size = (W if vertical else H) * w / total
        r = QRectF(pos, 0, size, H) if vertical else QRectF(0, pos, W, size)
        p.fillRect(r, QColor(c))
        pos += size


def _star(p, cx, cy, r, color):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.4
        pts.append(QPointF(cx + rr * math.cos(a), cy + rr * math.sin(a)))
    p.setBrush(QColor(color)); p.setPen(Qt.NoPen); p.drawPolygon(QPolygonF(pts))


def _draw(p: QPainter, code: str) -> None:
    if code == "en":  # Reino Unido
        p.fillRect(0, 0, W, H, QColor("#1f3c88"))
        for width, color in ((4.0, "#ffffff"), (1.8, "#c8102e")):
            p.setPen(QPen(QColor(color), width)); p.drawLine(0, 0, W, H); p.drawLine(0, H, W, 0)
        p.setPen(QPen(QColor("#ffffff"), 6)); p.drawLine(W / 2, 0, W / 2, H); p.drawLine(0, H / 2, W, H / 2)
        p.setPen(QPen(QColor("#c8102e"), 3.4)); p.drawLine(W / 2, 0, W / 2, H); p.drawLine(0, H / 2, W, H / 2)
    elif code == "pt-BR":
        p.fillRect(0, 0, W, H, QColor("#009b3a"))
        p.setBrush(QColor("#fedf00")); p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([QPointF(W / 2, 2), QPointF(W - 3, H / 2), QPointF(W / 2, H - 2), QPointF(3, H / 2)]))
        p.setBrush(QColor("#002776")); p.drawEllipse(QPointF(W / 2, H / 2), 4.6, 4.6)
    elif code == "pt-PT":
        p.fillRect(0, 0, W * 0.4, H, QColor("#046a38")); p.fillRect(W * 0.4, 0, W * 0.6, H, QColor("#da291c"))
        p.setBrush(QColor("#ffe000")); p.setPen(QPen(QColor("#ffffff"), 0.8)); p.drawEllipse(QPointF(W * 0.4, H / 2), 4, 4)
    elif code == "es":
        _bands(p, ["#aa151b", "#f1bf00", "#aa151b"], weights=[1, 2, 1])
    elif code == "fr":
        _bands(p, ["#0055a4", "#ffffff", "#ef4135"], vertical=True)
    elif code == "de":
        _bands(p, ["#000000", "#dd0000", "#ffce00"])
    elif code == "it":
        _bands(p, ["#009246", "#ffffff", "#ce2b37"], vertical=True)
    elif code == "ru":
        _bands(p, ["#ffffff", "#0039a6", "#d52b1e"])
    elif code == "uk":
        _bands(p, ["#0057b7", "#ffd700"])
    elif code == "zh":
        p.fillRect(0, 0, W, H, QColor("#de2910"))
        _star(p, 6, 6, 3.4, "#ffde00")
        for cx, cy in ((11.5, 2.5), (13.5, 5), (13.5, 8.5), (11.5, 11)):
            _star(p, cx, cy, 1.1, "#ffde00")
    elif code == "ja":
        p.fillRect(0, 0, W, H, QColor("#ffffff"))
        p.setBrush(QColor("#bc002d")); p.setPen(Qt.NoPen); p.drawEllipse(QPointF(W / 2, H / 2), 5.6, 5.6)
    elif code == "ko":
        p.fillRect(0, 0, W, H, QColor("#ffffff"))
        path = QPainterPath(); path.addEllipse(QPointF(W / 2, H / 2), 5.4, 5.4)
        p.setPen(Qt.NoPen); p.setBrush(QColor("#cd2e3a")); p.drawChord(QRectF(W / 2 - 5.4, H / 2 - 5.4, 10.8, 10.8), 0, 180 * 16)
        p.setBrush(QColor("#0047a0")); p.drawChord(QRectF(W / 2 - 5.4, H / 2 - 5.4, 10.8, 10.8), 180 * 16, 180 * 16)
        p.setPen(QPen(QColor("#000000"), 1.4))
        for x, y in ((4.5, 4.5), (W - 4.5, H - 4.5)):
            p.drawLine(x - 2, y - 1, x + 2, y - 1); p.drawLine(x - 2, y + 1, x + 2, y + 1)
        for x, y in ((W - 4.5, 4.5), (4.5, H - 4.5)):
            p.drawLine(x - 2, y, x + 2, y)
    else:
        p.fillRect(0, 0, W, H, QColor("#888888"))


def flag_pixmap(code: str, scale: int = 2) -> QPixmap:
    pm = QPixmap(W * scale, H * scale)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(scale, scale)
    clip = QPainterPath(); clip.addRoundedRect(QRectF(0, 0, W, H), 3, 3)
    p.setClipPath(clip)
    _draw(p, code)
    p.setClipping(False)
    p.setPen(QPen(QColor(255, 255, 255, 70), 1)); p.setBrush(Qt.NoBrush)
    p.drawRoundedRect(QRectF(0.5, 0.5, W - 1, H - 1), 3, 3)
    p.end()
    pm.setDevicePixelRatio(scale)
    return pm


def flag_icon(code: str) -> QIcon:
    return QIcon(flag_pixmap(code))

"""Gera as imagens do instalador (painel lateral e logo pequeno) com o visual do Scope."""
import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QApplication

HERE = Path(__file__).parent
LOGO = HERE.parents[1] / "src/scope/gui/assets/logo.png"
app = QApplication.instance() or QApplication(sys.argv)


def bg(p, w, h):
    g = QLinearGradient(0, 0, w, h)
    g.setColorAt(0, QColor("#0b1414")); g.setColorAt(.6, QColor("#0f1d1d")); g.setColorAt(1, QColor("#08100f"))
    p.fillRect(0, 0, w, h, g)
    r = QRadialGradient(QPointF(w * .5, h * .32), w * 1.1)
    r.setColorAt(0, QColor(42, 165, 149, 110)); r.setColorAt(1, QColor(42, 165, 149, 0))
    p.fillRect(0, 0, w, h, r)
    p.setPen(QPen(QColor(42, 165, 149, 22), 1))
    for x in range(0, w, w // 5):
        p.drawLine(x, 0, x, h)
    for y in range(0, h, w // 5):
        p.drawLine(0, y, w, y)


def side(w=410, h=797):
    img = QImage(w, h, QImage.Format_RGB32); p = QPainter(img); p.setRenderHint(QPainter.Antialiasing)
    bg(p, w, h)
    logo = QImage(str(LOGO))
    s = int(w * .42)
    p.drawImage(QRectF((w - s) / 2, h * .22, s, s), logo)
    p.setPen(QColor("#f2f5f4")); f = QFont("Segoe UI", 1, QFont.Bold); f.setPixelSize(int(w * .19)); p.setFont(f)
    p.drawText(QRectF(0, h * .22 + s + 20, w, w * .25), Qt.AlignHCenter, "Scope")
    f.setPixelSize(int(w * .055)); f.setLetterSpacing(QFont.AbsoluteSpacing, 4); p.setFont(f); p.setPen(QColor("#3cc4b1"))
    p.drawText(QRectF(0, h * .22 + s + 20 + w * .25, w, 40), Qt.AlignHCenter, "DENTAL TOOLS")
    p.end(); img.save(str(HERE / "wizard_side.bmp"))


def small(n=138):
    img = QImage(n, n, QImage.Format_RGB32); img.fill(QColor("#0f1d1d")); p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing); bg(p, n, n)
    p.drawImage(QRectF(n * .1, n * .1, n * .8, n * .8), QImage(str(LOGO))); p.end()
    img.save(str(HERE / "wizard_small.bmp"))


side(); small(); print("ok")

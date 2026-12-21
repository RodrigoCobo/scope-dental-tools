"""Ícones do Scope.

A interface usa o conjunto Phosphor (licença MIT, em assets/icons): traço regular nos botões e duotone nos
cartões do início. Os desenhos próprios abaixo (traço de 2 px numa grade 24×24) ficam para o que não tem
equivalente lá e como reserva se a pasta de ícones faltar."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer

_P = {
    "back": '<path d="M19 12H5M11 6l-6 6 6 6"/>',
    "next": '<path d="M5 12h14M13 6l6 6-6 6"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "close": '<path d="M6 6l12 12M18 6L6 18"/>',
    "trash": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/>',
    "more": '<circle cx="12" cy="5" r="1.4"/><circle cx="12" cy="12" r="1.4"/><circle cx="12" cy="19" r="1.4"/>',
    "menu": '<path d="M4 7h16M4 12h16M4 17h16"/>',
    "upload": '<path d="M7 18a5 5 0 0 1-.8-9.9A6 6 0 0 1 17.6 8 4.5 4.5 0 0 1 17 18"/><path d="M12 12v8M9 15l3-3 3 3"/>',
    "folder": '<path d="M3 6h6l2 2h10v11H3z"/>',
    "coffee": '<path d="M4 9h13v6a5 5 0 0 1-5 5H9a5 5 0 0 1-5-5z"/><path d="M17 10h1.5a2.5 2.5 0 0 1 0 5H17M8 3v3M12.5 3v3"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M4.9 19.1L7 17M17 7l2.1-2.1"/>',
    "eye": '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "eye_off": '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>'
               '<path d="M4 4l16 16"/>',
    "compare": '<path d="M4 8h13M13 4l4 4-4 4M20 16H7M11 12l-4 4 4 4"/>',
    "fold": '<path d="M4 20l8-6 8 6M4 4l8 6 8-6"/>',
    "articulator": '<circle cx="19" cy="7" r="2"/><path d="M17 7H5v3M17.5 8.5L6 15v3h12"/><path d="M9 10v2M12 10v2"/>',
    "print": '<path d="M3 15h18v5H3z"/><path d="M6 15c0-5.5 2.7-9 6-9s6 3.5 6 9"/><path d="M9.5 15v-2.5M12 15v-3.5M14.5 15v-2.5"/>',
    "clean": '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M8.5 7.5L20 18M8.5 16.5L20 6"/>',
    "brush": '<path d="M19 3l2 2-9 9-2-2z"/><path d="M10 12c-3-.5-5 1.5-5 4 0 1.5-1 2.5-2 3 3 1 7 .5 8-3"/>',
    "lasso": '<ellipse cx="12" cy="9" rx="8" ry="5"/><path d="M7 13c-1.5 2-1 5 2 6"/>',
    "cutline": '<path d="M3 13c3-3 6 1 9-1s6-2 9 1"/><path d="M3 19h18" stroke-dasharray="2 2"/>',
    "undo": '<path d="M9 14L4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-3"/>',
    "play": '<path d="M7 5l12 7-12 7z"/>',
    "pause": '<path d="M8 5v14M16 5v14"/>',
    "split": '<rect x="3" y="5" width="7.5" height="14" rx="1.5"/><rect x="13.5" y="5" width="7.5" height="14" rx="1.5"/>',
    "cut": '<path d="M3 12h18"/><path d="M7 5v4M12 5v4M17 5v4M7 15v4M12 15v4M17 15v4"/>',
    "ruler": '<path d="M4 16L16 4l4 4L8 20z"/><path d="M8 12l2 2M11 9l2 2M14 6l2 2"/>',
    "analyze": '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/>',
    "report": '<rect x="5" y="3" width="14" height="18" rx="2"/><path d="M9 8h6M9 12h6M9 16h4"/>',
    "save": '<path d="M5 3h11l3 3v15H5z"/><path d="M8 3v6h8V3M8 21v-7h8v7"/>',
    "rerun": '<path d="M20 12a8 8 0 1 1-2.3-5.7M20 4v5h-5"/>',
    "camera": '<path d="M4 9V5h4M20 9V5h-4M4 15v4h4M20 15v4h-4"/><circle cx="12" cy="12" r="3"/>',
    "grid": '<path d="M4 4h16v16H4zM4 10h16M4 15h16M10 4v16M15 4v16"/>',
    "mesh": '<path d="M3 20L12 4l9 16z"/><path d="M7.5 12h9M12 20l-4.5-8M12 20l4.5-8"/>',
    "paintbrush": '<path d="M20 4L11 13"/><path d="M11 13c-1.2-1.2-3.3-1-4.4.4C5.3 15 6 17.4 3.5 19.5c3 .9 6.4.3 8-1.6 1.2-1.4 1-3.6-.5-4.9z"/>',
    "pencil": '<path d="M4 20l1.4-5.1L15.6 4.7a2 2 0 0 1 2.8 0l.9.9a2 2 0 0 1 0 2.8L9.1 18.6z"/><path d="M13.8 6.5l3.7 3.7M4 20l5.1-1.4"/>',
    "cylinder": '<ellipse cx="12" cy="6" rx="6.5" ry="2.6"/><path d="M5.5 6v12c0 1.4 2.9 2.6 6.5 2.6s6.5-1.2 6.5-2.6V6"/>',
    "palette": '<path d="M12 3a9 9 0 1 0 0 18c1.2 0 1.6-1 1.1-1.9-.6-1 .1-2.1 1.2-2.1H17a4 4 0 0 0 4-4c0-5.5-4-10-9-10z"/><circle cx="7.5" cy="11" r="1"/><circle cx="10" cy="7" r="1"/><circle cx="15" cy="7.5" r="1"/>',
    "load": '<path d="M12 3v12M6 9l6 6 6-6M4 19h16"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
    "health": '<path d="M3 12h4l2-5 4 10 2-5h6"/>',
    "orientation": '<path d="M12 3v18M3 12h18M12 3l-3 3M12 3l3 3M21 12l-3-3M21 12l-3 3"/>',
    "bell": '<path d="M6 16V11a6 6 0 0 1 12 0v5l2 2H4z"/><path d="M10 20a2 2 0 0 0 4 0"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>',
    "open": '<path d="M3 7h6l2 2h10v10H3z"/><path d="M12 16v-5M9.5 13.5L12 11l2.5 2.5"/>',
}


_ICON_DIR = __import__("pathlib").Path(__file__).with_name("assets") / "icons"
# nome usado nas telas -> ícone do Phosphor
PHOSPHOR = {
    "back": "arrow-left", "next": "arrow-right", "plus": "plus", "close": "x", "trash": "trash",
    "more": "dots-three-vertical", "menu": "list", "upload": "cloud-arrow-up", "folder": "folder", "check": "check",
    "settings": "gear-six", "eye": "eye", "eye_off": "eye-slash", "compare": "arrows-left-right",
    "fold": "arrows-in-line-vertical", "articulator": "path", "print": "printer", "clean": "broom",
    "brush": "paint-brush", "lasso": "lasso", "cutline": "line-segments", "undo": "arrow-counter-clockwise",
    "play": "play", "pause": "pause", "split": "columns", "cut": "scissors", "ruler": "ruler",
    "analyze": "magnifying-glass", "report": "file-text", "save": "floppy-disk", "rerun": "arrows-clockwise",
    "camera": "camera", "grid": "grid-four", "mesh": "triangle", "paintbrush": "paint-brush",
    "pencil": "pencil-simple", "cylinder": "cylinder", "palette": "palette", "load": "download-simple",
    "layers": "stack", "health": "heartbeat", "orientation": "arrows-out-cardinal", "bell": "bell", "info": "info",
    "open": "folder-open", "tooth": "tooth", "cube": "cube", "wave": "wave-sine", "target": "target",
    "recent": "clock-counter-clockwise", "go": "arrow-up-right", "caret": "caret-right",
    "sliders": "sliders-horizontal", "pin": "push-pin", "bucket": "paint-bucket", "select": "selection",
    "select_all": "selection-all", "invert": "selection-inverse", "mirror": "flip-horizontal", "wand": "magic-wand",
    "eraser": "eraser", "rotate": "arrow-clockwise", "polygon": "polygon", "click": "cursor-click",
    "smooth": "drop-half", "grab": "hand-grabbing", "spread": "arrows-out-line-horizontal",
}
_svg_cache: dict = {}


def _phosphor(name: str, style: str = "regular") -> str | None:
    key = (name, style)
    if key not in _svg_cache:
        f = _ICON_DIR / style / f"{PHOSPHOR.get(name, name) if style == 'regular' else name}.svg"
        _svg_cache[key] = f.read_text(encoding="utf-8") if f.exists() else None
    return _svg_cache[key]


def svg(name: str, color: str = "#e4e5e8", width: float = 1.8, style: str = "regular") -> bytes:
    ph = _phosphor(name, style) if (name in PHOSPHOR or style != "regular") else None
    if ph is not None:
        return ph.replace("currentColor", color).encode()
    body = _P[name]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">{body}</svg>').encode()


def pixmap(name: str, size: int = 22, color: str = "#e4e5e8", style: str = "regular") -> QPixmap:
    renderer = QSvgRenderer(QByteArray(svg(name, color, style=style)))
    pm = QPixmap(size * 2, size * 2)  # 2× para telas de alta densidade
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    renderer.render(p, QRectF(0, 0, size * 2, size * 2))
    p.end()
    pm.setDevicePixelRatio(2)
    return pm


def icon(name: str, color: str = "#e4e5e8", checked_color: str | None = None) -> QIcon:
    ic = QIcon()
    ic.addPixmap(pixmap(name, 24, color), QIcon.Normal, QIcon.Off)
    ic.addPixmap(pixmap(name, 24, "#56595e"), QIcon.Disabled, QIcon.Off)
    if checked_color:
        ic.addPixmap(pixmap(name, 24, checked_color), QIcon.Normal, QIcon.On)
    return ic


_LOGO_PNG = __import__("pathlib").Path(__file__).with_name("assets") / "logo.png"


def logo_pixmap(size: int = 30, accent: str = "#1fa595") -> QPixmap:
    """Logotipo: dente dourado na mira sobre o quadrado verde-azulado (assets/logo.png). Sem o arquivo, desenha
    a versão vetorial antiga."""
    if _LOGO_PNG.exists():
        pm = QPixmap(str(_LOGO_PNG))
        if not pm.isNull():
            pm = pm.scaled(size * 2, size * 2, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pm.setDevicePixelRatio(2)
            return pm
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    s = size * 2
    p.setBrush(QColor(accent)); p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(0, 0, s, s), s * 0.24, s * 0.24)
    p.setPen(QPen(QColor("#f4efe3"), s * 0.09, Qt.SolidLine, Qt.RoundCap)); p.setBrush(Qt.NoBrush)
    r = QRectF(s * 0.2, s * 0.22, s * 0.6, s * 0.56)
    p.drawArc(r, 20 * 16, 140 * 16)
    p.drawArc(r, 200 * 16, 140 * 16)
    p.setPen(Qt.NoPen); p.setBrush(QColor("#f2b134"))
    p.drawEllipse(QRectF(s * 0.43, s * 0.43, s * 0.14, s * 0.14))
    p.end()
    pm.setDevicePixelRatio(2)
    return pm


def illustration(kind: str, w: int = 360, h: int = 150, accent: str = "#1fa595") -> QPixmap:
    """Ilustrações dos cartões da tela inicial (desenho vetorial próprio de arcadas estilizadas)."""
    pm = QPixmap(w * 2, h * 2)
    pm.setDevicePixelRatio(2)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    path = QPainterPath(); path.addRoundedRect(QRectF(0, 0, w, h), 8, 8)
    p.setClipPath(path)
    from PySide6.QtGui import QLinearGradient
    g = QLinearGradient(0, 0, w, h)
    g.setColorAt(0, QColor("#1b3b37")); g.setColorAt(1, QColor("#20272e"))
    p.fillRect(QRectF(0, 0, w, h), g)

    def teeth_row(cx, cy, n, tw, th, color, down):
        p.setPen(QColor("#9aa3a3")); p.setBrush(QColor(color))
        start = cx - n * tw / 2
        for i in range(n):
            # dentes do meio maiores, laterais menores: lembra uma arcada vista de frente
            k = 1 - abs(i - (n - 1) / 2) / n * 0.6
            x = start + i * tw
            hh = th * k
            y = cy - hh if not down else cy
            p.drawRoundedRect(QRectF(x + 1, y, tw - 2, hh), tw * 0.35, tw * 0.35)

    cx, cy = w / 2, h / 2
    if kind == "static":
        teeth_row(cx, cy, 10, 22, 40, "#e9e6df", False)
        teeth_row(cx, cy + 2, 10, 22, 34, "#d9d4c9", True)
        p.setPen(Qt.NoPen); p.setBrush(QColor("#f2b134"))
        for x in (cx - 55, cx + 12, cx + 66):
            p.drawEllipse(QRectF(x - 5, cy - 4, 10, 10))
    elif kind == "dynamic":
        teeth_row(cx, cy - 14, 10, 22, 36, "#e9e6df", False)
        teeth_row(cx, cy + 14, 10, 22, 30, "#d9d4c9", True)
        p.setPen(QPen(QColor(accent), 2.5, Qt.SolidLine, Qt.RoundCap)); p.setBrush(Qt.NoBrush)
        p.drawArc(QRectF(cx - 70, cy + 40, 140, 40), 200 * 16, 140 * 16)
    elif kind == "print":
        p.setPen(QColor("#9aa3a3")); p.setBrush(QColor("#c9c4b8"))
        p.drawRoundedRect(QRectF(cx - 120, cy + 6, 240, 38), 6, 6)
        teeth_row(cx, cy + 8, 10, 22, 40, "#e9e6df", False)
    elif kind == "crown":
        # implante (parafuso), Ti-Base e coroa por cima
        p.setPen(QPen(QColor("#c9d0d8"), 1.5)); p.setBrush(QColor("#6f7883"))
        p.drawRoundedRect(QRectF(cx - 13, cy + 8, 26, 52), 4, 4)
        for k in range(5):
            y = cy + 14 + k * 9
            p.drawLine(int(cx - 13), int(y + 3), int(cx + 13), int(y - 2))
        p.setBrush(QColor("#9aa3ad")); p.drawRoundedRect(QRectF(cx - 16, cy + 2, 32, 8), 2, 2)
        path = QPainterPath()
        path.moveTo(cx - 18, cy + 4)
        path.cubicTo(cx - 40, cy - 6, cx - 44, cy - 40, cx - 30, cy - 50)
        path.cubicTo(cx - 18, cy - 58, cx - 8, cy - 44, cx, cy - 50)
        path.cubicTo(cx + 8, cy - 56, cx + 22, cy - 58, cx + 32, cy - 48)
        path.cubicTo(cx + 44, cy - 36, cx + 40, cy - 6, cx + 18, cy + 4)
        path.closeSubpath()
        p.setPen(QPen(QColor("#9aa3a3"), 1.2)); p.setBrush(QColor("#ece6d6")); p.drawPath(path)
        p.setPen(QPen(QColor(accent), 2.5, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(int(cx), int(cy - 48), int(cx), int(cy - 30))
        teeth_row(cx - 100, cy - 6, 2, 26, 48, "#d9d4c9", False)
        teeth_row(cx + 100, cy - 6, 2, 26, 48, "#d9d4c9", False)
    else:  # abrir projeto
        p.setPen(QColor("#9aa3a3")); p.setBrush(QColor("#2b3436"))
        p.drawRoundedRect(QRectF(cx - 70, cy - 40, 140, 90), 8, 8)
        p.setBrush(QColor(accent)); p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(cx - 70, cy - 52, 60, 18), 5, 5)
        p.setPen(QPen(QColor("#e9e6df"), 3, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(int(cx - 40), int(cy), int(cx + 40), int(cy))
        p.drawLine(int(cx - 40), int(cy + 18), int(cx + 20), int(cy + 18))
    p.end()
    return pm


def sized(ic: QIcon, n: int = 22) -> QSize:
    return QSize(n, n)


_LOGO_CACHE: dict = {}


def brand_logo(path, name: str = "", size: int = 32):
    """Logo de uma biblioteca/marca num quadrado claro de cantos arredondados (a imagem do fabricante, inteira e
    centralizada). Sem imagem legível: as iniciais da marca num quadrado colorido."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPixmap
    key = (str(path or ""), name, size)
    if key in _LOGO_CACHE:
        return _LOGO_CACHE[key]
    img = QImage(str(path)) if path else QImage()
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr); pm.fill(Qt.transparent); pm.setDevicePixelRatio(dpr)
    p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing); p.setRenderHint(QPainter.SmoothPixmapTransform)
    clip = QPainterPath(); clip.addRoundedRect(QRectF(0, 0, size, size), size * .22, size * .22)
    if not img.isNull():
        p.fillPath(clip, QColor("#ffffff")); p.setClipPath(clip)
        pad = size * .1
        box = QRectF(pad, pad, size - 2 * pad, size - 2 * pad)
        sc = min(box.width() / img.width(), box.height() / img.height())
        w, h = img.width() * sc, img.height() * sc
        p.drawImage(QRectF(box.center().x() - w / 2, box.center().y() - h / 2, w, h), img)
    else:
        hue = sum(map(ord, name or "?")) * 37 % 360
        p.fillPath(clip, QColor.fromHsl(hue, 120, 90))
        f = QFont(); f.setBold(True); f.setPixelSize(int(size * .38)); p.setFont(f); p.setPen(QColor("white"))
        ini = "".join(w[0] for w in (name or "?").replace(".", " ").replace("_", " ").split()[:2]).upper()
        p.drawText(QRectF(0, 0, size, size), Qt.AlignCenter, ini)
    p.end()
    _LOGO_CACHE[key] = pm
    return pm

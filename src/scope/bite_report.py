"""Relatório em PDF do encaixe da mordida: antes e depois, com os pontos de contato nas duas arcadas.

Uma página A4 deitada:
- linhas "Antes" e "Depois", cada uma com a face oclusal da superior, a face oclusal da inferior e uma vista
  lateral do par, com o mapa de cor da tela (azul afastado → amarelo encostando → vermelho penetrando);
- tabela antes → depois (pontos de contato, área, penetração máxima, equilíbrio) e o movimento feito.

As imagens são renderizadas fora da tela com PyVista (na thread da interface); a página é desenhada com o
QPdfWriter do Qt, sem biblioteca a mais.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .analysis import AnalysisSettings, OcclusionReport
from .i18n import num, t
from .occlusion import occlusal_axis
from .views import view_frame

ACCENT = "#1E9E8F"


PROXIMITY_RANGE = 0.2  # mm: até onde a cor vai (azul); além disso, a cor da arcada


def contact_colors(signed: np.ndarray, settings: AnalysisSettings, jaw: str) -> np.ndarray:
    """O mesmo mapa da tela: azul (afastado) → verde → amarelo (encostando) → vermelho (penetrando)."""
    from .colors import BASE_LOWER, BASE_UPPER, proximity_colors
    return proximity_colors(signed, scale_penetration=settings.target_penetration, proximity_range=PROXIMITY_RANGE,
                            base=BASE_UPPER if jaw == "upper" else BASE_LOWER)


def _scale_color(x: float, settings: AnalysisSettings):
    """Cor da escala para a distância x (mm), como em `contact_colors`."""
    return contact_colors(np.array([x]), settings, "lower")[0]


def render_views(upper, lower, fields, settings: AnalysisSettings, size=(900, 680)) -> list:
    """Três imagens RGB: oclusal da superior, oclusal da inferior e lateral do par."""
    import pyvista as pv

    f = view_frame(upper, lower)
    f.up = occlusal_axis(lower)[1]  # na hemiarcada, o plano das cúspides (o da malha inteira sai torto)
    f.lateral = f.lateral - (f.lateral @ f.up) * f.up
    f.lateral /= np.linalg.norm(f.lateral)
    side = np.cross(f.lateral, f.up)
    f.front = side if side @ f.front > 0 else -side
    polys = {}
    for k, mesh in (("upper", upper), ("lower", lower)):
        p = pv.wrap(mesh).compute_normals(split_vertices=False, consistent_normals=False, auto_orient_normals=False)
        p.point_data["rgb"] = contact_colors(fields[k].signed, settings, k)
        polys[k] = p

    def shot(show, direction, viewup, zoom=1.3):
        pl = pv.Plotter(off_screen=True, window_size=size)
        pl.set_background("white")
        for k in show:
            a = pl.add_mesh(polys[k], scalars="rgb", rgb=True, specular=0.3, ambient=0.2, diffuse=0.8,
                            backface_params={"ambient": 0.55, "diffuse": 0.5})
            a.prop.interpolation = "phong"
        pl.view_vector(direction, viewup=viewup)
        pl.set_focus(polys[show[0]].center if len(show) == 1 else f.center)
        pl.reset_camera()
        pl.camera.zoom(zoom)
        img = pl.screenshot(return_img=True)
        pl.close()
        return img

    _, occ_up = occlusal_axis(upper)
    _, occ_lo = occlusal_axis(lower)
    return [shot(["upper"], occ_up, f.front),
            shot(["lower"], occ_lo, f.front),
            # um pouco abaixo do plano oclusal: de cima veríamos o "oco" do escaneamento superior
            shot(["upper", "lower"], f.lateral - 0.1 * f.up, f.up, zoom=1.55)]


def _balance(r: OcclusionReport | None) -> str:
    if r is None or r.contact_count == 0:
        return "–"
    left = round(r.load_balance_left * 100)
    return f"{100 - left} : {left}"


def _versions() -> str:
    """Versão do Scope e do módulo, para o canto do relatório."""
    from . import __version__
    out = f"Scope {__version__}"
    try:
        from . import modules
        m = modules.get("bite")
        if m and m.version:
            out += f" · {t('rep.module')} {m.version}"
    except Exception:  # noqa: BLE001
        pass
    return out


def _units() -> dict:
    """Unidades no alfabeto do idioma (russo e ucraniano escrevem мм, мкм); nos outros, mm e µm."""
    from .i18n import language
    if language() in ("ru", "uk"):
        return {"mm": "мм", "um": "мкм", "mm2": "мм²"}
    return {"mm": "mm", "um": "µm", "mm2": "mm²"}


def _now() -> str:
    """Data e hora no formato do idioma (dia/mês no Brasil, mês/dia nos EUA, ano primeiro no Japão...)."""
    from PySide6.QtCore import QDateTime, QLocale
    from .i18n import language
    code = {"en": "en_US", "pt-BR": "pt_BR", "pt-PT": "pt_PT", "zh": "zh_CN", "ja": "ja_JP", "ko": "ko_KR",
            "uk": "uk_UA"}.get(language(), language().replace("-", "_"))
    return QLocale(code).toString(QDateTime.currentDateTime(), QLocale.ShortFormat)


def build(path, data: dict, settings: AnalysisSettings | None = None) -> Path:
    """`data`: o resultado do encaixe (ver bite_view._work): upper, lower0 (antes), lower (depois), before/after
    (OcclusionReport, campos), result, mode, names."""
    from PySide6.QtCore import QMarginsF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QPen

    settings = settings or AnalysisSettings()
    path = Path(path)
    rows = []
    for key, lower in (("before", data["lower0"]), ("after", data["lower"])):
        rep, fields = data[key]
        rows.append((key, rep, render_views(data["upper"], lower, fields, settings)))

    pdf = QPdfWriter(str(path))
    pdf.setPageLayout(QPageLayout(QPageSize(QPageSize.A4), QPageLayout.Landscape, QMarginsF(0, 0, 0, 0)))
    pdf.setResolution(150)
    pdf.setTitle(t("rep.title"))
    pdf.setCreator("Scope")
    p = QPainter(pdf)
    W, H = pdf.width(), pdf.height()
    u = W / 297.0  # 1 mm em pixels
    p.fillRect(QRectF(0, 0, W, H), QColor("white"))

    def font(size, bold=False):
        f = QFont("Segoe UI"); f.setPointSizeF(size); f.setBold(bold)
        return f

    def text(x, y, w, h, s, size=10, bold=False, color="#2b2b2b", align=Qt.AlignLeft | Qt.AlignVCenter):
        """Texto numa caixa em mm; o que não cabe na largura é encurtado com reticências."""
        from PySide6.QtGui import QFontMetricsF
        f = font(size, bold)
        p.setFont(f); p.setPen(QColor(color))
        s = QFontMetricsF(f, pdf).elidedText(s, Qt.ElideMiddle, w * u)
        p.drawText(QRectF(x * u, y * u, w * u, h * u), int(align), s)

    # moldura e cabeçalho: logo e nome do Scope, título, paciente
    p.setPen(QPen(QColor(ACCENT), 0.5 * u)); p.setBrush(Qt.NoBrush)
    p.drawRect(QRectF(6 * u, 6 * u, (297 - 12) * u, (210 - 12) * u))
    try:
        from .gui.icons import _LOGO_PNG
        logo = QImage(str(_LOGO_PNG))
        if not logo.isNull():
            # a imagem inteira, já sobre o branco: transparência no PDF estraga a página em alguns leitores
            side = int(12 * u)
            flat = QImage(side, side, QImage.Format_RGB888); flat.fill(QColor("white"))
            lp = QPainter(flat); lp.setRenderHint(QPainter.SmoothPixmapTransform)
            lp.drawImage(QRectF(0, 0, side, side), logo); lp.end()
            p.drawImage(QRectF(11 * u, 8.5 * u, 12 * u, 12 * u), flat)
    except Exception:  # noqa: BLE001  (sem o logo, fica só o nome)
        pass
    text(24, 9, 60, 11, "Scope", 16, True, ACCENT)
    text(0, 9, 297, 9, t("rep.title").upper(), 19, True, align=Qt.AlignHCenter | Qt.AlignVCenter)
    patient = (data.get("patient") or "").strip()
    text(0, 17.5, 297, 6, t("rep.patient", n=patient) if patient else t("rep.anon"), 11, True,
         align=Qt.AlignHCenter | Qt.AlignVCenter)
    un = _units()
    names = f"{data['names'][0]}  +  {data['names'][1]}   ·   {_now()}"
    text(60, 22.5, 177, 5, names, 8, color="#666666", align=Qt.AlignHCenter | Qt.AlignVCenter)

    # vistas: legenda das colunas e as duas linhas
    x0, colw, imgh = 42, 80, 58
    for j, key in enumerate(("rep.upper", "rep.lower", "rep.side")):
        text(x0 + j * (colw + 3), 28, colw, 5, t(key), 9, True, "#555555", Qt.AlignHCenter | Qt.AlignVCenter)
    for i, (key, rep, imgs) in enumerate(rows):
        y = 34 + i * (imgh + 4)
        good = key == "after"
        text(12, y, 30, imgh, t(f"rep.{key}"), 15, True, "#2e9d57" if good else "#c8382f")
        for j, img in enumerate(imgs):
            img = np.ascontiguousarray(img[..., :3])
            qi = QImage(img.data, img.shape[1], img.shape[0], 3 * img.shape[1], QImage.Format_RGB888).copy()
            r = QRectF((x0 + j * (colw + 3)) * u, y * u, colw * u, imgh * u)
            p.setPen(QPen(QColor("#dddddd"), 0.25 * u)); p.setBrush(Qt.NoBrush)
            p.drawRect(r)
            sc = min(r.width() / qi.width(), r.height() / qi.height())
            dw, dh = qi.width() * sc, qi.height() * sc
            p.drawImage(QRectF(r.center().x() - dw / 2, r.center().y() - dh / 2, dw, dh), qi)

    # escala de cor
    ly = 34 + 2 * (imgh + 4) + 1
    # da esquerda (azul, afastado) para a direita (vermelho, penetrando), como na tela
    lo_, hi_ = PROXIMITY_RANGE, -3 * settings.target_penetration
    for k in range(80):
        c = _scale_color(lo_ + (hi_ - lo_) * k / 79, settings)
        p.fillRect(QRectF((x0 + k * 0.6) * u, ly * u, 0.6 * u + 1, 3 * u), QColor(int(c[0]), int(c[1]), int(c[2])))
    text(x0 + 51, ly - 1, 190, 5, t("rep.legend", d=num(PROXIMITY_RANGE, 1)), 8, color="#555555")

    # tabela antes → depois
    before, after = rows[0][1], rows[1][1]
    ty = ly + 7
    metrics = [
        (t("rep.contacts"), lambda r: f"{r.contact_count}"),
        (t("rep.area"), lambda r: f"{num(r.contact_area, 1)} {un['mm2']}"),
        (t("rep.maxpen"), lambda r: f"{r.max_penetration * 1000:.0f} {un['um']}"),
        (t("rep.balance"), lambda r: "–" if data.get("hemi") else _balance(r)),
    ]
    text(12, ty, 78, 6, t("rep.metric"), 9, True, ACCENT)
    text(92, ty, 28, 6, t("rep.before"), 9, True, "#8a8a8a")
    text(128, ty, 28, 6, t("rep.after"), 9, True, ACCENT)
    for r, (name, fmt) in enumerate(metrics):
        yy = ty + 6.5 + r * 6
        p.setPen(QPen(QColor("#e4e4e4"), 0.2 * u)); p.drawLine(int(12 * u), int(yy * u), int(156 * u), int(yy * u))
        text(12, yy, 78, 6, name, 9.5)
        text(92, yy, 28, 6, fmt(before) if before else "–", 9.5, color="#8a8a8a")
        text(120, yy, 7, 6, "→", 9.5, color="#555555")
        text(128, yy, 28, 6, fmt(after) if after else "–", 9.5, True)

    # quadro do encaixe
    res = data["result"]
    bx = 162
    p.fillRect(QRectF(bx * u, ty * u, 123 * u, 31 * u), QColor("#f4f4f4"))
    info = [(t("rep.mode"), t(f"bite.mode.{data['mode']}")),
            (t("rep.move"), f"{num(res.translation_mm, 2)} {un['mm']}  ·  {num(res.rotation_deg, 1)}°"),
            (t("rep.target"), f"{settings.target_penetration * 1000:.0f} {un['um']}")]
    for r, (k, v) in enumerate(info):
        yy = ty + 2 + r * 9
        text(bx + 4, yy, 64, 8, k, 9.5, True)  # rótulos longos (russo, alemão) precisam de espaço
        text(bx + 70, yy, 50, 8, v, 9.5)
    text(12, 210 - 12.5, 180, 5, t("rep.note"), 7.5, color="#888888")
    text(200, 210 - 12.5, 85, 5, _versions(), 6.5, color="#a0a0a0", align=Qt.AlignRight | Qt.AlignVCenter)
    p.end()
    return path

"""Scanbodies fora do cálculo da mordida.

Um scanbody é uma coluna estreita, redonda e de largura constante que sobe bem acima do entorno. No encaixe
ele atravessa a arcada oposta (no paciente ele não estaria lá); deixado no cálculo, segura a mordida aberta ou
torta. Aqui ele é achado só pela forma (sem biblioteca de fabricante) e a coluna sai de uma cópia da malha usada
no cálculo; a malha original não muda.

Achar: pontas que sobram do "top-hat" do mapa de alturas (a abertura com um disco maior que um scanbody apaga
o scanbody; dente largo sobrevive) e, em cada ponta, cortes horizontais a 1,5, 3, 4,5 e 6 mm abaixo do topo:
a peça cortada tem de ser redonda, estreita e da mesma largura em todos (dente muda de forma: cúspides soltas
no alto, coroa mais larga embaixo; incisivo é chato). Scanbodies colados: o achado sai e os outros são vistos
de novo.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy import ndimage

DEPTHS = (1.5, 3.0, 4.5, 6.0)  # cortes abaixo do topo (mm)
MAX_WIDTH = 8.6  # mm: maior largura de um corte
MIN_WIDTH = 2.6  # mm: menor largura de um corte
ROUND = 0.65  # menor/maior largura de cada corte
STEADY = 1.2  # mm: variação da maior largura entre os cortes
COLUMN = 12.0  # mm abaixo do topo que saem com o scanbody
MARGIN = 0.6  # mm além do raio


def _frame(up: np.ndarray):
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    return a, np.cross(up, a)


def _tips(P2: np.ndarray, H: np.ndarray, cell: float = 0.4, open_radius: float = 3.4,
          min_height: float = 2.0, max_tips: int = 28) -> list[tuple[int, float]]:
    """Pontas estreitas (índice do vértice mais alto, altura sobre o entorno), mais altas primeiro."""
    iu = np.floor((P2[:, 0] - P2[:, 0].min()) / cell).astype(int)
    iw = np.floor((P2[:, 1] - P2[:, 1].min()) / cell).astype(int)
    shape = (iu.max() + 1, iw.max() + 1)
    if shape[0] * shape[1] > 6_000_000:
        return []
    grid = np.full(shape, -np.inf)
    np.maximum.at(grid, (iu, iw), H)
    empty = ~np.isfinite(grid)
    grid[empty] = float(np.percentile(H, 2))
    r = int(round(open_radius / cell))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    tophat = grid - ndimage.grey_opening(grid, footprint=(xx ** 2 + yy ** 2) <= r * r)
    tophat[ndimage.binary_dilation(empty, iterations=2)] = 0
    rp = int(round(1.2 / cell))  # olhando de perto: scanbodies colados ou encostados num dente mais alto
    yy, xx = np.mgrid[-rp:rp + 1, -rp:rp + 1]
    peak = (tophat >= ndimage.maximum_filter(tophat, footprint=(xx ** 2 + yy ** 2) <= rp * rp)) & (tophat >= min_height)
    out = []
    for pu, pw in zip(*np.nonzero(peak)):
        sel = np.nonzero((np.abs(iu - pu) <= rp) & (np.abs(iw - pw) <= rp))[0]
        if len(sel):
            out.append((int(sel[np.argmax(H[sel])]), float(tophat[pu, pw])))
    out.sort(key=lambda t: -t[1])
    kept: list[tuple[int, float]] = []
    for i, h in out:  # platôs dão vários máximos: um por região
        if all(np.linalg.norm(P2[i] - P2[j]) > 2.0 for j, _ in kept):
            kept.append((i, h))
    return kept[:max_tips]


def _section(P2: np.ndarray, center: np.ndarray, cell: float = 0.25, reach: float = 5.0):
    """(maior largura, menor largura, centro − `center`) da peça cortada em volta de `center`; None se não há."""
    d = P2 - center
    d = d[np.abs(d).max(1) < reach]
    if len(d) < 8:
        return None
    n = int(2 * reach / cell) + 1
    g = np.zeros((n, n), bool)
    ij = np.floor((d + reach) / cell).astype(int)
    g[ij[:, 0], ij[:, 1]] = True
    g = ndimage.binary_fill_holes(ndimage.binary_closing(g, iterations=2))
    lab, _ = ndimage.label(g)
    c = n // 2
    ids = lab[max(0, c - 4):c + 5, max(0, c - 4):c + 5]
    ids = ids[ids > 0]
    if not len(ids):
        return None
    piece = lab == np.bincount(ids).argmax()
    if piece[[0, -1], :].any() or piece[:, [0, -1]].any():
        return (99.0, 99.0, np.zeros(2))  # passa da janela: peça larga (dente, gengiva)
    pts = np.argwhere(piece) * cell
    pc = pts - pts.mean(0)
    _, V = np.linalg.eigh(pc.T @ pc)
    proj = pc @ V
    ext = proj.max(0) - proj.min(0) + cell
    return float(ext.max()), float(ext.min()), pts.mean(0) - reach + cell / 2


def _circle(P2: np.ndarray, center: np.ndarray, reach: float = 5.0):
    """Círculo ajustado aos pontos de um corte perto de `center`: (raio, centro, resíduo mediano, cobertura em
    setores de 15°) ou None."""
    d = P2[np.linalg.norm(P2 - center, axis=1) < reach]
    if len(d) < 12:
        return None
    A = np.c_[2 * d, np.ones(len(d))]
    sol, *_ = np.linalg.lstsq(A, (d ** 2).sum(1), rcond=None)
    c = sol[:2]
    r2 = sol[2] + c @ c
    if r2 <= 0:
        return None
    r = float(np.sqrt(r2))
    res = float(np.median(np.abs(np.linalg.norm(d - c, axis=1) - r)))
    ang = np.arctan2(d[:, 1] - c[1], d[:, 0] - c[0])
    cover = len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 24).astype(int)))
    return r, c, res, cover


TILT_DEPTHS = (3.0, 4.5, 6.0, 7.5)


def _tilted(v: np.ndarray, tip: np.ndarray, up: np.ndarray, gone: np.ndarray):
    """Scanbody inclinado: o eixo sai da reta que passa pelos centros dos círculos cortados, refeita algumas vezes
    (o corte só fica redondo quando é perpendicular ao eixo). (centro do topo, eixo, raio) ou None."""
    near = np.nonzero((np.abs(v - tip) < 14.0).all(1) & ~gone)[0]
    if len(near) < 30:
        return None
    rel = v[near] - tip
    ax = up
    for it in range(4):
        a, b = _frame(ax)
        H = rel @ ax
        P2 = np.c_[rel @ a, rel @ b]
        lat = np.linalg.norm(P2, axis=1)
        if not (lat < 2.5).any():
            return None
        top = H[lat < 2.5].max()
        fits, c = [], np.zeros(2)
        for dz in TILT_DEPTHS:
            f = _circle(P2[np.abs(H - (top - dz)) < 0.3], c)
            jump = MAX_WIDTH / 2 if not fits else 2.0  # a ponta pode estar na borda do topo, longe do centro
            if f is None or not (MIN_WIDTH / 2 < f[0] < MAX_WIDTH / 2) or np.linalg.norm(f[1] - c) > jump:
                return None
            fits.append((dz, f))
            c = f[1]
        pts = np.array([tip + f[1][0] * a + f[1][1] * b + (top - dz) * ax for dz, f in fits])
        _, _, Vt = np.linalg.svd(pts - pts.mean(0))
        new = Vt[0] if Vt[0] @ ax > 0 else -Vt[0]
        if new @ up < 0.5:  # mais deitado que 60°
            return None
        if np.degrees(np.arccos(np.clip(new @ ax, -1, 1))) < 1.0:
            break
        ax = new
    r = np.array([f[0] for _, f in fits])
    if not (max(f[2] for _, f in fits) < 0.12 and min(f[3] for _, f in fits) >= 18 and np.ptp(r) < STEADY / 2):
        return None
    if np.linalg.norm(np.diff([f[1] for _, f in fits], axis=0), axis=1).max() > 0.4:  # ainda torto: não é coluna
        return None
    c0 = fits[0][1][1]
    a, b = _frame(ax)
    return tip + c0[0] * a + c0[1] * b + top * ax, ax, float(r.max())


def _axis_near(v: np.ndarray, n: np.ndarray, tip: np.ndarray, up: np.ndarray, radius: float = 5.0):
    """Eixo de uma coluna na ponta `tip`: a direção mais perpendicular às normais da parede, apontando para a
    ponta (scanbody inclinado: o corte tem de ser perpendicular a ele, não ao plano oclusal)."""
    d = np.linalg.norm(v - tip, axis=1)
    sel = d < radius
    if sel.sum() < 30:
        return None
    N = n[sel]
    _, V = np.linalg.eigh(N.T @ N)
    ax = V[:, 0]
    if (tip - v[sel].mean(0)) @ ax < 0:
        ax = -ax
    return ax / np.linalg.norm(ax)


def _column(v: np.ndarray, tip: np.ndarray, ax: np.ndarray, gone: np.ndarray):
    """Teste da coluna ao longo de `ax` a partir de `tip`: (centro do topo, eixo, raio) ou None."""
    a, b = _frame(ax)
    rel = v - tip
    near = np.nonzero((np.abs(rel) < 12.0).all(1) & ~gone)[0]
    if len(near) < 30:
        return None
    R = rel[near]
    H = R @ ax
    P2 = np.c_[R @ a, R @ b]
    lat = np.linalg.norm(P2, axis=1)
    top = H[lat < 2.5].max() if (lat < 2.5).any() else 0.0  # ponta mais alta ao longo do eixo, perto da linha
    secs = []
    for dz in DEPTHS:
        m = np.abs(H - (top - dz)) < 0.4
        secs.append(_section(P2[m], np.zeros(2)))
    ok = [x for x in secs if x is not None]
    if not _round_column(ok):
        return None
    big = np.array([x[0] for x in ok])
    off = np.mean([x[2] for x in ok], 0)
    return tip + off[0] * a + off[1] * b + top * ax, ax, 0.5 * float(big.max())


def _round_column(ok: list) -> bool:
    if len(ok) < 3:
        return False
    big = np.array([x[0] for x in ok])
    small = np.array([x[1] for x in ok])
    return bool(big.max() < MAX_WIDTH and small.min() > MIN_WIDTH and (small / big).min() > ROUND
                and np.ptp(big) < STEADY)


def _inside(v: np.ndarray, sb, margin: float = MARGIN, below: float = COLUMN, above: float = 0.5) -> np.ndarray:
    c, ax, r = sb
    rel = v - c
    h = rel @ ax
    lat = np.linalg.norm(rel - np.outer(h, ax), axis=1)
    return (lat < r + margin) & (h > -below) & (h < above)


def find(mesh: trimesh.Trimesh, up: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Scanbodies da arcada: (centro do topo, eixo, raio)."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    v = np.asarray(mesh.vertices, float)
    n = np.asarray(mesh.vertex_normals, float)
    a, b = _frame(up)
    tips = _tips(np.c_[v @ a, v @ b], v @ up)
    found: list = []
    done: set[int] = set()
    gone = np.zeros(len(v), bool)
    for _ in range(3):  # scanbodies colados: o achado sai e os outros são vistos de novo
        new = []
        for i, _h in tips:
            if i in done or any(_inside(v[i:i + 1], sb, above=1.0)[0] for sb in found + new):
                continue  # outra ponta do mesmo scanbody (a borda do topo)
            axes = [up]
            est = _axis_near(v[~gone], n[~gone], v[i], up)
            if est is not None and 0.5 < est @ up < 0.97:  # inclinado até 60°; mais deitado, o corte pega dente de lado
                axes.append(est)
            for ax in axes:
                sb = _column(v, v[i], ax, gone)
                if sb is not None:
                    break
            else:
                sb = _tilted(v, v[i], up, gone)
            if sb is not None:
                new.append(sb)
                done.add(i)
        if not new:
            break
        for sb in new:
            gone |= _inside(v, sb, above=1.0)
        found += new
    return found


def strip(mesh: trimesh.Trimesh, up: np.ndarray) -> tuple[trimesh.Trimesh, int]:
    """Cópia da malha sem os scanbodies (a coluna até COLUMN abaixo do topo) e quantos eram; sem scanbody, a
    própria malha."""
    out, n, _ = strip_index(mesh, up)
    return out, n


def strip_index(mesh: trimesh.Trimesh, up: np.ndarray) -> tuple[trimesh.Trimesh, int, np.ndarray]:
    """Como `strip`, e o índice, na malha original, de cada vértice que ficou."""
    whole = np.arange(len(mesh.vertices))
    try:
        found = find(mesh, up)
    except Exception:  # achar scanbody é ajuda: se falhar, segue com a malha inteira
        return mesh, 0, whole
    if not found:
        return mesh, 0, whole
    v = np.asarray(mesh.vertices, float)
    bad = np.zeros(len(v), bool)
    for sb in found:
        bad |= _inside(v, sb)
    faces = np.asarray(mesh.faces)
    keep = ~bad[faces].any(1)
    if keep.sum() < 0.3 * len(faces):  # sobraria pouco: não é scanbody, é a arcada
        return mesh, 0, whole
    ids = np.unique(faces[keep])
    new = np.zeros(len(v), np.int64)
    new[ids] = np.arange(len(ids))
    return trimesh.Trimesh(v[ids], new[faces[keep]], process=False), len(found), ids

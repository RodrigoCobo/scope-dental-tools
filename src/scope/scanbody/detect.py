"""Identificação automática dos scanbodies de uma arcada, comparando com a biblioteca.

1. Candidatos: pontas estreitas que se destacam da arcada (altura acima do entorno, por "top-hat" num mapa de
   alturas). Dentes largos e a gengiva não passam; o que passar e não encaixar em nenhum scanbody é descartado.
2. Cada candidato é encaixado (ICP ponto-a-plano, várias inclinações e giros) com os scanbodies da biblioteca; a
   busca é rápida e os melhores refinam.
3. O encaixe é medido de dois lados: quanto do scanbody da biblioteca está sobre o escaneamento e quanto do
   escaneamento dentro do cilindro do scanbody é explicado por ele (um scanbody mais baixo que o real fica
   "dentro" do real, mas não explica o topo — e perde).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import os

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..restoration.implants import _frame_from_axis, _icp
from .library import ScanbodyEntry

Progress = Callable[[str], None]

# limites para aceitar um encaixe
MAX_RMS = 0.15  # mm
MIN_INLIERS = 0.75  # fração do scanbody (parte visível) a menos de 0,25 mm do escaneamento
MIN_COVERAGE = 0.6  # fração do escaneamento, dentro do cilindro do scanbody, explicada por ele
CUT_BASE = 1.5  # mm acima da plataforma que ficam fora do encaixe (gengiva, vizinhos)


@dataclass
class Site:
    """Um ponto da arcada onde pode haver um scanbody."""
    top: np.ndarray  # ponto mais alto
    up: np.ndarray
    score: float  # altura acima do entorno (mm)
    axis: np.ndarray | None = None  # eixo estimado pela face plana do topo (scanbody inclinado); None = igual a `up`
    center: np.ndarray | None = None  # centro dessa face plana


@dataclass
class Fit:
    entry: ScanbodyEntry
    matrix: np.ndarray  # malha da biblioteca → escaneamento
    rms: float
    inliers: float
    coverage: float
    penalty: float = 0.0
    explain: float = 1.0  # fração do scanbody ESCANEADO (coluna abaixo do topo) que a malha explica

    @property
    def score(self) -> float:
        """Menor é melhor. `explain` pesa contra modelos curtos/finos que só cobrem parte do scanbody escaneado
        (encaixam perfeitamente em si mesmos e deixam o resto da coluna sem explicação)."""
        r = self.rms if np.isfinite(self.rms) else 1.0
        return (1.0 - self.inliers) + COV_W * (1.0 - self.coverage) + RMS_W * r + self.penalty \
            + EXPLAIN_W * (1.0 - self.explain)

    @property
    def rough(self) -> float:
        """Nota da triagem (encaixes grossos, rms ainda ruidoso): a fórmula antiga, que pesa pouco o rms."""
        r = self.rms if np.isfinite(self.rms) else 1.0
        return (1.0 - self.inliers) + (1.0 - self.coverage) + 4.0 * r

    @property
    def accepted(self) -> bool:
        return self.rms <= MAX_RMS and self.inliers >= MIN_INLIERS and self.coverage >= MIN_COVERAGE

    @property
    def quality(self) -> float:
        """0–100 %, para mostrar."""
        return float(np.clip(100.0 * (1.0 - self.score / 1.2), 0, 100))


@dataclass
class Found:
    """Scanbody identificado: onde está, qual é e o mapa de calor do encaixe."""
    index: int
    site: Site
    fit: Fit
    others: list[Fit] = field(default_factory=list)  # as próximas melhores identificações
    equivalents: list = field(default_factory=list)  # entradas de formato idêntico (empate no encaixe)
    heat_mesh: trimesh.Trimesh | None = None  # malha da biblioteca (subdividida), no referencial do escaneamento
    distances: np.ndarray | None = None  # mm por vértice (NaN = enterrado na gengiva)
    gum_height: float = 0.0  # altura (acima da plataforma) em que o scanbody emerge da gengiva (mm); NaN se não deu para medir
    removed: np.ndarray | None = None  # triângulos do escaneamento que são o scanbody (preenchido pela interface)

    @property
    def entry(self) -> ScanbodyEntry:
        return self.fit.entry

    @property
    def matrix(self) -> np.ndarray:
        return self.fit.matrix

    @property
    def label(self) -> str:
        return f"Scanbody {self.index + 1}"

    def stats(self) -> dict:
        d = self.distances[np.isfinite(self.distances)] if self.distances is not None else np.array([])
        if not len(d):
            return {"rms": self.fit.rms, "p95": float("nan"), "dentro_50": 0.0, "dentro_100": 0.0}
        return {"rms": float(np.sqrt(np.mean(d ** 2))), "p95": float(np.percentile(d, 95)),
                "dentro_50": float((d <= 0.05).mean()), "dentro_100": float((d <= 0.10).mean())}


# ---------------------------------------------------------------- candidatos

def estimate_up(mesh: trimesh.Trimesh) -> np.ndarray:
    """Direção "para cima" da arcada: a normal do plano médio, com o sentido para onde apontam as superfícies
    escaneadas (a arcada só é escaneada pelo lado oclusal; a base é aberta)."""
    v = np.asarray(mesh.vertices, float)
    if len(v) > 60000:
        v = v[np.random.default_rng(0).choice(len(v), 60000, replace=False)]
    c = v.mean(0)
    _, _, vt = np.linalg.svd(v - c, full_matrices=False)
    n = vt[2]
    flux = float((np.asarray(mesh.face_normals) * np.asarray(mesh.area_faces)[:, None]).sum(0) @ n)
    return n if flux >= 0 else -n


def find_sites(scan: trimesh.Trimesh, up: np.ndarray, max_sites: int = 12, cell: float = 0.4,
               open_radius: float = 3.4, min_height: float = 2.0) -> list[Site]:
    """Pontas estreitas que se destacam do entorno: máximos locais do "top-hat" do mapa de alturas (a abertura
    com um disco maior que um scanbody apaga os scanbodies; o que sobra da subtração são eles)."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    v = np.asarray(scan.vertices, float)
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    u, w, h = v @ a, v @ b, v @ up
    iu = np.floor((u - u.min()) / cell).astype(int)
    iw = np.floor((w - w.min()) / cell).astype(int)
    shape = (iu.max() + 1, iw.max() + 1)
    if shape[0] * shape[1] > 6_000_000:
        return []
    grid = np.full(shape, -np.inf)
    np.maximum.at(grid, (iu, iw), h)
    empty = ~np.isfinite(grid)
    grid[empty] = float(np.percentile(h, 2))
    r = int(round(open_radius / cell))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx ** 2 + yy ** 2) <= r * r
    tophat = grid - ndimage.grey_opening(grid, footprint=disk)
    tophat[ndimage.binary_dilation(empty, iterations=2)] = 0  # bordas sem dados não valem
    rp = int(round(2.5 / cell))
    yy, xx = np.mgrid[-rp:rp + 1, -rp:rp + 1]
    peaks = (tophat >= ndimage.maximum_filter(tophat, footprint=(xx ** 2 + yy ** 2) <= rp * rp)) & (tophat >= min_height)
    sites: list[Site] = []
    for pu, pw in zip(*np.nonzero(peaks)):
        sel = (np.abs(iu - pu) <= rp) & (np.abs(iw - pw) <= rp)
        if not sel.any():
            continue
        i = np.nonzero(sel)[0][np.argmax(h[sel])]
        sites.append(Site(v[i].copy(), up.copy(), float(tophat[pu, pw])))
    sites.sort(key=lambda s: -s.score)
    kept: list[Site] = []
    for s in sites:  # plateaus dão vários máximos: um por região
        if all(np.linalg.norm(s.top - k.top) > 2.5 for k in kept):
            kept.append(s)
    return kept[:max_sites]


def estimate_axis(scan: trimesh.Trimesh, site: Site, radius: float = 3.2) -> None:
    """Eixo do scanbody pela face plana do topo: perto do ponto mais alto, a direção de normal que mais área reúne
    (as paredes laterais espalham as normais em círculo; só o topo as junta). Preenche `site.axis`/`site.center`
    quando o eixo se afasta do "para cima" da arcada (scanbodies de implantes inclinados)."""
    cen = np.asarray(scan.triangles_center)
    near = np.nonzero(np.linalg.norm(cen - site.top, axis=1) < radius)[0]
    if len(near) < 30:
        return
    n = np.asarray(scan.face_normals)[near]
    a = np.asarray(scan.area_faces)[near]
    n = n * np.where(n @ site.up < 0, 0.0, 1.0)[:, None]  # só normais voltadas para cima
    keep = np.linalg.norm(n, axis=1) > 0.5
    if keep.sum() < 20:
        return
    n, a, near = n[keep], a[keep], near[keep]
    cand = n[:: max(1, len(n) // 300)]
    w = (cand @ n.T > 0.94) @ a  # área reunida em torno de cada direção candidata
    best = cand[int(np.argmax(w))]
    sel = n @ best > 0.94
    if a[sel].sum() < 4.0:  # mm²: o anel do topo de um scanbody tem bem mais que isso
        return
    axis = (n[sel] * a[sel][:, None]).sum(0)
    axis /= np.linalg.norm(axis)
    if np.degrees(np.arccos(np.clip(axis @ site.up, -1, 1))) < 8.0:
        return
    site.axis = axis
    site.center = (cen[near[sel]] * a[sel][:, None]).sum(0) / a[sel].sum()


# ---------------------------------------------------------------- encaixe

_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))
QUICK_DROP = 0.5  # abaixo disso na amostra: não é scanbody
QUICK_SURE = 0.72  # a partir daqui a amostra já basta (sem olhar a biblioteca toda)
QUICK_MIN_INLIERS = 0.6  # na triagem rápida os pontas reais passam de ~0,7 e as falsas (dente, gengiva) ficam abaixo de ~0,57
TIE_RMS = 0.035  # mm: diferença de encaixe abaixo da qual dois formatos são tidos como indistinguíveis no escaneamento
PRESCREEN = 16  # primeira triagem de cada ponta (barata): dente e gengiva ficam abaixo de ~0,47, scanbody passa de ~0,63
DIVERSE = 48  # tamanhos diferentes testados primeiro em cada ponta
SHORTLIST = 18  # quantos scanbodies passam da triagem rápida para a busca completa


def _pmap(fn, items):
    """Roda `fn` nos itens em paralelo (as consultas à árvore e a álgebra liberam o GIL)."""
    items = list(items)
    if _WORKERS <= 1 or len(items) < 4:
        return [fn(i) for i in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(_WORKERS) as ex:
        return list(ex.map(fn, items))

class _Region:
    """A superfície do escaneamento em volta de um candidato, amostrada densamente."""

    def __init__(self, scan: trimesh.Trimesh, site: Site, radius: float = 9.0, depth: float = 14.0):
        v = np.asarray(scan.vertices)
        rel = v - site.top
        along = rel @ site.up
        horiz = np.linalg.norm(rel - np.outer(along, site.up), axis=1)
        near = (horiz < radius) & (along > -depth) & (along < 3.0)
        faces = np.nonzero(near[scan.faces].any(1))[0]
        if near.sum() < 50 or len(faces) < 20:
            raise ValueError("poucos pontos")
        sub = scan.submesh([faces], append=True)
        count = int(np.clip(sub.area / 0.015, 4000, 45000))
        pts, fi = trimesh.sample.sample_surface(sub, count, seed=5)
        self.pts = np.asarray(pts, float)
        self.normals = np.asarray(sub.face_normals[fi], float)
        self.tree = cKDTree(self.pts)
        # versão rala para a busca rápida (a árvore menor responde bem mais depressa)
        k = np.random.default_rng(1).choice(len(self.pts), min(len(self.pts), 7000), replace=False)
        self.pts_c, self.normals_c, self.tree_c = self.pts[k], self.normals[k], cKDTree(self.pts[k])
        self.site = site


def _tilts(coarse: bool):
    if not coarse:
        return [(0.0, 0.0)] + [(np.radians(t), np.radians(a)) for t in (6.0, 12.0) for a in range(0, 360, 60)]
    return [(0.0, 0.0)] + [(np.radians(7.0), np.radians(a)) for a in (0, 180)]


def _fit_entry(reg: _Region, entry: ScanbodyEntry, coarse: bool, start: np.ndarray | None = None,
               quick: bool = False, hint: str = "both") -> Fit:
    site = reg.site
    pts, nrm = entry.samples()
    pz = entry.platform_z
    top = float(entry.mesh.vertices[:, 2].max())
    keep = (pts[:, 2] - pz) > CUT_BASE
    src, src_n = pts[keep], nrm[keep]
    if len(src) < 60:
        return Fit(entry, np.eye(4), np.inf, 0.0, 0.0)
    step = 10 if quick else 6 if coarse else 1
    best = None
    if start is not None:
        cands = [start]
        if not coarse and not quick:
            cands.append(_refine_top_and_spin(reg, entry, start))
    else:
        cands = []
        perp = np.cross(site.up, [1.0, 0, 0] if abs(site.up[0]) < 0.9 else [0, 1.0, 0])
        perp /= np.linalg.norm(perp)
        spins = np.radians(np.arange(0, 360, 90 if quick else 45 if coarse else 15))
        for tilt, az in ([] if hint == "only" else _tilts(True)[:1] if quick else _tilts(coarse)):
            if coarse and tilt > 0:  # nas inclinadas, giros mais espaçados: o ICP completa o resto
                spins = np.radians(np.arange(0, 360, 90))
            axis = Rotation.from_rotvec(Rotation.from_rotvec(site.up * az).apply(perp) * tilt).apply(site.up)
            for spin in spins:
                rot = _frame_from_axis(axis, spin)
                m = np.eye(4)
                m[:3, :3] = rot
                m[:3, 3] = site.top - rot @ np.array([0, 0, top]) - axis * 0.2
                cands.append(m)
        if site.axis is not None and hint != "none":  # scanbody inclinado: começa também pelo eixo da face do topo
            for spin in np.radians(np.arange(0, 360, 90 if (quick or coarse) else 30)):
                rot = _frame_from_axis(site.axis, spin)
                m = np.eye(4)
                m[:3, :3] = rot
                m[:3, 3] = site.center - rot @ np.array([0, 0, top])
                cands.append(m)
    iters = 8 if quick else 10 if coarse else 40
    feat = _feature_points(entry) if (not coarse and not quick) else None
    for m0 in cands:
        if coarse or quick:
            m, rms, inl = _icp(src[::step], src_n[::step], reg.pts_c, reg.normals_c, reg.tree_c, m0, iters=iters,
                               max_d=1.0)
        else:
            m, rms, inl = _icp(src, src_n, reg.pts, reg.normals, reg.tree, m0, iters=iters, max_d=0.6)
        score = rms / max(inl, 1e-3)
        if feat is not None and np.isfinite(rms):  # no refino, o chanfro no lugar também conta
            score += 1.5 * _feature_cost(reg, feat, m)
        if best is None or score < best[0]:
            best = (score, m, rms, inl)
    _, m, rms, inl = best
    if not np.isfinite(rms):
        return Fit(entry, m, np.inf, 0.0, 0.0)
    ex = 1.0 if (coarse or quick) else _explained(reg, entry, m, src)
    return Fit(entry, m, rms, inl, _coverage(reg, entry, m), 0.0, ex)


EXPLAIN_W = 0.0  # marcadores curtos (ex.: Singular, só o topo) são assim de propósito: não penalizar
RMS_W = 10.0  # o erro do encaixe é o que mais separa o modelo certo (0,03 mm × 0,08 mm)
COV_W = 0.5
EXPLAIN_DEPTH = 8.0  # mm abaixo do topo olhados no escaneamento
EXPLAIN_R = 3.0  # mm do eixo


def _explained(reg, entry, m, src) -> float:
    """Dos pontos do escaneamento na coluna do scanbody (do topo até EXPLAIN_DEPTH abaixo, dentro do raio), a fração
    que fica a menos de 0,25 mm da malha encaixada."""
    from scipy.spatial import cKDTree
    R, t = m[:3, :3], m[:3, 3]
    ax = R @ np.array([0.0, 0, 1])
    top_w = R @ np.array([0, 0, float(entry.mesh.vertices[:, 2].max())]) + t
    rel = reg.pts - top_w
    along = rel @ ax
    lat = np.linalg.norm(rel - np.outer(along, ax), axis=1)
    mask = (along < 0.3) & (along > -EXPLAIN_DEPTH) & (lat < EXPLAIN_R)  # janela igual para todos os modelos
    if mask.sum() < 30:
        return 1.0
    world = src @ R.T + t
    d, _ = cKDTree(world).query(reg.pts[mask], distance_upper_bound=0.3)
    return float(np.mean(d < 0.25))


_FEATURES: dict = {}
TOP_FIRST = 4.0  # mm do topo usados primeiro para travar a profundidade


def _feature_points(entry: ScanbodyEntry):
    """Pontos da malha que marcam a indexação (chanfro, plano, entalhe): os que fogem do contorno cilíndrico da
    própria altura ou ficam perto do ponto central de registro da biblioteca. Dão o giro; o corpo não dá."""
    key = (str(entry.path), entry.scale)
    if key not in _FEATURES:
        pts, _ = entry.samples()
        v = np.asarray(entry.mesh.vertices)
        rv, zv = np.linalg.norm(v[:, :2], axis=1), v[:, 2]
        bins = np.floor((zv - zv.min()) / 0.5).astype(int)
        rmax = np.zeros(bins.max() + 1)
        np.maximum.at(rmax, bins, rv)
        pr = np.linalg.norm(pts[:, :2], axis=1)
        pb = np.clip(np.floor((pts[:, 2] - zv.min()) / 0.5).astype(int), 0, len(rmax) - 1)
        mask = (pr < rmax[pb] - 0.15) & (pr > 0.4)  # o furo central não conta: é simétrico
        if entry.click is not None:
            mask |= np.linalg.norm(pts - np.asarray(entry.click), axis=1) < 1.6
        _FEATURES[key] = pts[mask] if mask.sum() >= 25 else None
    return _FEATURES[key]


def _feature_cost(reg: _Region, feat: np.ndarray, m: np.ndarray) -> float:
    w = feat @ m[:3, :3].T + m[:3, 3]
    d, j = reg.tree.query(w)
    plane = np.abs(np.einsum("ij,ij->i", w - reg.pts[j], reg.normals[j]))
    return float(np.minimum(np.where(d < 0.8, plane, d), 0.6).mean())


def _refine_top_and_spin(reg: _Region, entry: ScanbodyEntry, m: np.ndarray) -> np.ndarray:
    """1) Alinha só pela parte de cima do scanbody (é ela que dá a profundidade do implante); 2) gira ao redor do
    eixo até o chanfro/indexação da biblioteca cair onde está no escaneamento."""
    pts, nrm = entry.samples()
    top = float(entry.mesh.vertices[:, 2].max())
    keep = ((pts[:, 2] - entry.platform_z) > CUT_BASE) & (pts[:, 2] > top - TOP_FIRST)
    if keep.sum() >= 60:
        m2, rms, inl = _icp(pts[keep], nrm[keep], reg.pts, reg.normals, reg.tree, m, iters=15, max_d=0.5)
        if np.isfinite(rms) and inl >= 0.3:
            m = m2
    feat = _feature_points(entry)
    if feat is not None:
        origin, axis = m[:3, 3], m[:3, 2]
        best_m, best_c = m, _feature_cost(reg, feat, m)
        base_c = best_c
        for deg in range(-180, 180, 6):
            r = np.eye(4)
            r[:3, :3] = Rotation.from_rotvec(axis * np.radians(deg)).as_matrix()
            r[:3, 3] = origin - r[:3, :3] @ origin
            c = _feature_cost(reg, feat, r @ m)
            if c < best_c:
                best_m, best_c = r @ m, c
        if best_c < base_c * 0.97:
            m = best_m
    return m


def _coverage(reg: _Region, entry: ScanbodyEntry, m: np.ndarray) -> float:
    """Fração do escaneamento dentro do cilindro do scanbody (acima da gengiva) que o scanbody explica."""
    pts, _ = entry.samples()
    p = pts @ m[:3, :3].T + m[:3, 3]
    tree = cKDTree(p)
    inv = np.linalg.inv(m)
    loc = reg.pts @ inv[:3, :3].T + inv[:3, 3]
    r = float(np.linalg.norm(entry.mesh.vertices[:, :2], axis=1).max())
    top = float(entry.mesh.vertices[:, 2].max())
    z = loc[:, 2] - entry.platform_z
    # só a altura que a malha desenha: muitas bibliotecas trazem apenas o topo do scanbody (o corpo de baixo,
    # que aparece no escaneamento, não está na malha e não pode contar contra ela)
    zmin = float(entry.mesh.vertices[:, 2].min())
    env = (np.linalg.norm(loc[:, :2], axis=1) < r + 0.15) & (z > CUT_BASE + 1.0) & (loc[:, 2] > zmin + 0.3) \
        & (loc[:, 2] < top + 2.0)
    if env.sum() < 30:
        return 0.0
    d = tree.query(reg.pts[env])[0]
    return float((d < 0.3).mean())


def heat_map(scan_reg: _Region, entry: ScanbodyEntry, m: np.ndarray):
    """Distância de cada ponto do scanbody da biblioteca ao escaneamento. A parte enterrada na gengiva não
    aparece no escaneamento e fica de fora (NaN). Devolve também a altura (acima da plataforma) em que o scanbody
    emerge da gengiva: o ponto mais baixo da biblioteca que encosta no escaneamento."""
    mesh = entry.mesh
    sub = mesh
    longest = float(np.max(mesh.edges_unique_length)) if len(mesh.faces) else 0.0
    if longest > 0.6:
        v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=0.6)
        sub = trimesh.Trimesh(v, f, process=False)
    v = np.asarray(sub.vertices)
    world = v @ m[:3, :3].T + m[:3, 3]
    d, j = scan_reg.tree.query(world)
    # distância até o plano da amostra mais próxima (a até a amostra incluiria o espaçamento entre amostras)
    plane = np.abs(np.einsum("ij,ij->i", world - scan_reg.pts[j], scan_reg.normals[j]))
    d = np.where(d < 0.5, np.minimum(plane, d), d).astype(float)
    z = v[:, 2] - entry.platform_z
    touch = d < 0.12
    emergence = float(np.percentile(z[touch], 2)) if touch.sum() > 50 else float("nan")
    d[z < (emergence - 0.1 if np.isfinite(emergence) else CUT_BASE * 0.5)] = np.nan
    out = trimesh.Trimesh(world, np.asarray(sub.faces), process=False)
    return out, d, emergence


_PROFILES: dict = {}


def _profile(entry: ScanbodyEntry, depth: float = 6.0, step: float = 0.5) -> np.ndarray:
    """Perfil da parte à vista: raio máximo e raio quadrático médio por faixa de altura, contando do topo."""
    key = (str(entry.path), entry.scale)
    if key not in _PROFILES:
        v = np.asarray(entry.mesh.vertices)
        z = v[:, 2].max() - v[:, 2]
        r = np.linalg.norm(v[:, :2], axis=1)
        rows = []
        for k in range(int(depth / step)):
            sel = (z >= k * step) & (z < (k + 1) * step)
            rows.append((r[sel].max(), float(np.sqrt((r[sel] ** 2).mean()))) if sel.any() else (0.0, 0.0))
        _PROFILES[key] = np.asarray(rows)
    return _PROFILES[key]


def _same_shape_candidates(best: ScanbodyEntry, entries: list, tol: float = 0.16) -> list:
    """Os modelos de silhueta igual à do `best` na parte à vista (nem a gengiva nem o escaneamento os distinguem)."""
    pb = _profile(best)
    out = []
    for e in entries:
        if str(e.path) == str(best.path):
            continue
        pe = _profile(e)
        both = (pe[:, 0] > 0) & (pb[:, 0] > 0)  # só a faixa (a partir do topo) que as duas malhas desenham
        if both.sum() < 4:  # menos de 2 mm em comum: não dá para dizer que são iguais
            continue
        d = float(np.abs(pe[both] - pb[both]).max())
        if d <= tol:
            out.append((d, e))
    return [e for _, e in sorted(out, key=lambda x: x[0])[:14]]


def _consistent(scan, pending: list, margin: float = 0.10) -> list:
    """Uma arcada costuma ter o mesmo scanbody em todos os implantes. Se um modelo explica o conjunto melhor que os
    demais, ele passa a valer nos pontos onde empata com o escolhido (nota até `margin` pior): assim um ruído do
    escaneamento não troca a marca de um implante para outro."""
    if len(pending) < 2:
        return pending
    models: dict[str, ScanbodyEntry] = {}
    for _, _, top, _ in pending:
        for f in top:
            models.setdefault(str(f.entry.path), f.entry)

    fits, todo = {}, []
    for i, (site, reg, top, _) in enumerate(pending):
        have = {str(f.entry.path): f for f in top}
        for path, e in models.items():
            if path in have:
                fits[(i, path)] = have[path]
            else:  # parte da pose do melhor, alinhando os topos (o topo é o que está à vista)
                todo.append(((i, path), (site, reg, e, _top_aligned(top[0], e))))
    for (key, _), f in zip(todo, _fine_fits(scan, [j for _, j in todo])):
        fits[key] = f

    def total(path: str) -> float:
        return sum(min(fits[(i, path)].score, 3.0) if np.isfinite(fits[(i, path)].rms) else 3.0
                   for i in range(len(pending)))

    winner = min(models, key=total)
    out = []
    for i, (site, reg, top, coarse) in enumerate(pending):
        f = fits[(i, winner)]
        if f.accepted and str(top[0].entry.path) != winner and f.score <= top[0].score + margin:
            top = [f] + [g for g in top if str(g.entry.path) != winner]
        out.append((site, reg, top, coarse))
    return out


UNSURE_SPIN = 0.04  # nota de outro giro até isto pior: giro duvidoso
UNSURE_MODEL = 0.08  # nota de outro modelo (de formato diferente) até isto pior: modelo duvidoso
NEAR_R = 0.35  # mm de raio
NEAR_H = 3.0  # mm de altura
SPIN_STARTS = 10  # giros iniciais testados no modelo escolhido (o refino sozinho pode parar num mínimo local)


def _polish_spin(pending):
    """No modelo escolhido de cada ponto, recomeça o encaixe fino de vários giros em volta do próprio eixo e fica com
    o melhor: o chanfro/entalhe às vezes fica preso num giro errado que encaixa quase tão bem."""
    from scipy.spatial.transform import Rotation as _R
    jobs = []
    for k, (site, reg, top, _) in enumerate(pending):
        best = top[0]
        for i in range(1, SPIN_STARTS):
            r = np.eye(4)
            r[:3, :3] = _R.from_rotvec([0, 0, 2 * np.pi * i / SPIN_STARTS]).as_matrix()
            jobs.append((k, reg, best.entry, best.matrix @ r))
    fits = _pmap(lambda j: _fit_entry(j[1], j[2], coarse=False, start=j[3]), jobs)
    out = []
    for k, (site, reg, top, coarse) in enumerate(pending):
        cands = [top[0]] + [f for (kk, *_), f in zip(jobs, fits) if kk == k and np.isfinite(f.rms) and f.accepted]
        best = min(cands, key=lambda f: f.score)
        # giro duvidoso: outra posição bem diferente (indexação a > 0,15 mm) com nota quase igual
        feat = _feature_points(best.entry)
        if len(feat):
            a = feat @ best.matrix[:3, :3].T + best.matrix[:3, 3]
            best.spin_unsure = any(
                f.score <= best.score + UNSURE_SPIN and
                np.mean(np.linalg.norm(feat @ f.matrix[:3, :3].T + f.matrix[:3, 3] - a, axis=1)) > 0.15
                for f in cands if f is not best)
        out.append((site, reg, [best] + top[1:], coarse))
    return out


def _tie_jobs(site, reg, top, entries) -> list:
    best = top[0]
    have = {str(f.entry.path) for f in top}
    return [(site, reg, e, _top_aligned(best, e)) for e in _same_shape_candidates(best.entry, entries)
            if str(e.path) not in have]


def _build_found(site: Site, reg: _Region, top: list, entries: list, all_entries: list, index: int,
                 tie_fits: list | None = None) -> Found:
    """Monta o resultado de um ponto: mapa de calor, altura de emergência e os modelos de formato idêntico."""
    best = top[0]
    hm, d, gum = heat_map(reg, best.entry, best.matrix)
    # formato idêntico: scanbodies que encaixam tão bem quanto o melhor (a diferença some no ruído do escaneamento)
    tied = [f for f in top if f.accepted and f.rms <= best.rms + TIE_RMS and f.inliers >= 0.8]
    have = {str(f.entry.path) for f in top}
    if tie_fits is None:  # de forma igual à do escolhido: confirma com o encaixe de verdade (topos alinhados)
        tie_fits = _fine_fits(None, _tie_jobs(site, reg, top, entries))
    # formato idêntico na parte à vista: a cobertura/inliers mudam com o comprimento enterrado, então só o rms conta
    tied += [f for f in tie_fits if np.isfinite(f.rms) and f.rms <= best.rms + TIE_RMS and f.inliers >= 0.6]
    tied_paths = {str(f.entry.path) for f in tied} | {str(best.entry.path)}
    equiv = [e for e in all_entries if str(e.path) in tied_paths]
    others = [f for f in top[1:] if f.accepted and f not in tied][:3]
    fnd = Found(index, site, best, others=others, heat_mesh=hm, distances=d, gum_height=gum)
    fnd.equivalents = equiv or [best.entry]
    rival = min((f.score for f in others), default=np.inf)
    # idênticos à vista mas com a plataforma em alturas diferentes (comprimentos diferentes): a profundidade do
    # implante depende de qual é — o escaneamento não decide, o usuário confere
    tops = [float(e.mesh.vertices[:, 2].max()) - e.platform_z for e in fnd.equivalents]
    depth_amb = (max(tops) - min(tops)) > 0.3 if tops else False
    fnd.depth_ambiguous = depth_amb
    fnd.uncertain = bool(getattr(best, "spin_unsure", False) or rival <= best.score + UNSURE_MODEL or depth_amb)
    return fnd


def _top_aligned(best: Fit, entry: ScanbodyEntry) -> np.ndarray:
    """Pose inicial de `entry` a partir da de `best`, com os topos alinhados (o topo é o que está à vista)."""
    shift = np.eye(4)
    shift[2, 3] = float(best.entry.mesh.vertices[:, 2].max()) - float(entry.mesh.vertices[:, 2].max())
    return best.matrix @ shift


def _unique(entries: list) -> list:
    seen, out = set(), []
    for e in entries:
        k = str(e.path) if e.path else e.key
        if k not in seen:
            seen.add(k); out.append(e)
    return out


def find_at(scan: trimesh.Trimesh, entries: list, point, up=None, known: list | None = None,
            index: int = 0) -> Found | None:
    """Procura um scanbody em volta de um ponto clicado (modo manual, quando a busca automática não achou).
    Os critérios são mais brandos que os da busca automática: quem clicou já disse que há um scanbody ali."""
    point = np.asarray(point, float)
    all_entries = list(entries)
    uniq = _unique(entries)
    if not uniq:
        return None
    up = estimate_up(scan) if up is None else np.asarray(up, float)
    cands = [s for s in find_sites(scan, up, max_sites=60, min_height=1.2) if np.linalg.norm(s.top - point) < 9.0]
    if cands:
        site = min(cands, key=lambda s: np.linalg.norm(s.top - point))
    else:  # sem ponta clara: o ponto mais alto (para o lado "para cima") perto do clique
        v = np.asarray(scan.vertices, float)
        rel = v - point
        along = rel @ up
        near = np.linalg.norm(rel - np.outer(along, up), axis=1) < 3.5
        if near.sum() < 30:
            return None
        i = np.nonzero(near)[0][np.argmax(along[near])]
        site = Site(v[i].copy(), up.copy(), 0.0)
    estimate_axis(scan, site)
    try:
        reg = _Region(scan, site)
    except ValueError:
        return None
    by_size: dict = {}
    for e in uniq:
        by_size.setdefault((round(e.radius, 1), round(e.height)), e)
    sample = list(by_size.values())
    sample = sample[:: max(1, len(sample) // DIVERSE)][:DIVERSE]
    first = _unique([*(known or []), *sample]) if len(uniq) > DIVERSE else uniq
    quick = sorted(_pmap(lambda e: _fit_entry(reg, e, coarse=True, quick=True), first), key=lambda f: f.score)
    if len(uniq) > len(first) and quick[0].inliers < QUICK_SURE:
        done = {str(e.path) for e in first}
        rest = [e for e in uniq if str(e.path) not in done]
        quick = sorted(quick + _pmap(lambda e: _fit_entry(reg, e, coarse=True, quick=True), rest), key=lambda f: f.score)
    shortlist = [f.entry for f in quick[:SHORTLIST]]
    coarse = sorted(_pmap(lambda e: _fit_entry(reg, e, coarse=True), shortlist), key=lambda f: f.score)
    top = _pmap(lambda f: _fit_entry(reg, f.entry, coarse=False, start=f.matrix),
                [f for f in coarse[:6] if np.isfinite(f.rms)])
    top.sort(key=lambda f: f.score)
    ok = [f for f in top if f.accepted] or [f for f in top if f.rms <= 0.2 and f.inliers >= 0.5]
    if not ok:
        return None
    if known:  # o mesmo modelo dos outros implantes, se empata com o melhor: nota até 0,10 pior
        pool = [f for f in _pmap(lambda e: _fit_entry(reg, e, coarse=False, start=_top_aligned(ok[0], e)), _unique(known))
                if f.accepted or (f.rms <= 0.2 and f.inliers >= 0.5)]
        pool = [f for f in pool if f.score <= ok[0].score + 0.10]
        if pool:
            pick = min(pool, key=lambda f: f.score)
            ok = [pick] + [f for f in ok if str(f.entry.path) != str(pick.entry.path)]
    return _build_found(site, reg, ok, uniq, all_entries, index)


def refit(scan: trimesh.Trimesh, found: Found, entry: ScanbodyEntry, entries: list) -> Found:
    """Reajusta SÓ este ponto com o modelo escolhido à mão (os demais ficam onde estão). Parte da pose atual,
    com os topos alinhados, e varre o giro ao redor do eixo; refaz o encaixe e o mapa de calor."""
    site = found.site
    reg = _Region(scan, site)
    base = _top_aligned(found.fit, entry)
    origin, axis = base[:3, 3], base[:3, 2]
    starts = []
    for deg in range(0, 360, 30):
        r = np.eye(4)
        r[:3, :3] = Rotation.from_rotvec(axis * np.radians(deg)).as_matrix()
        r[:3, 3] = origin - r[:3, :3] @ origin
        starts.append(r @ base)
    fits = _pmap(lambda m0: _fit_entry(reg, entry, coarse=False, start=m0), starts)
    c = _fit_entry(reg, entry, coarse=True)  # e uma busca geral, caso a pose atual esteja longe
    if np.isfinite(c.rms):
        fits.append(_fit_entry(reg, entry, coarse=False, start=c.matrix))
    fits = [f for f in fits if np.isfinite(f.rms)]
    if not fits:
        raise ValueError("no fit")
    fits.sort(key=lambda f: f.score)
    return _build_found(site, reg, fits[:1], _unique(entries), list(entries), found.index)


def _identify_site(scan, site, entries, sample, pre, known=()):
    """Identifica um candidato. Devolve (top, coarse) ou None. Independe dos outros: roda em paralelo."""
    estimate_axis(scan, site)
    try:
        reg = _Region(scan, site)
    except ValueError:
        return None
    quick_fit = lambda e: _fit_entry(reg, e, coarse=True, quick=True, hint="none")  # noqa: E731
    if max(f.inliers for f in _pmap(quick_fit, pre)) < QUICK_DROP:
        return None
    first = list({str(e.path): e for e in [*known, *sample]}.values())
    quick = sorted(_pmap(quick_fit, first), key=lambda f: f.rough)
    if site.axis is not None and quick[0].inliers < QUICK_SURE:
        tilted = _pmap(lambda e: _fit_entry(reg, e, coarse=True, quick=True, hint="only"), first)
        quick = sorted([min(a, b, key=lambda f: f.rough) for a, b in
                        zip(sorted(quick, key=lambda f: str(f.entry.path)),
                            sorted(tilted, key=lambda f: str(f.entry.path)))], key=lambda f: f.rough)
        quick_fit = lambda e: _fit_entry(reg, e, coarse=True, quick=True)  # noqa: E731
    if quick[0].inliers < QUICK_DROP:
        return None
    done = {str(e.path) for e in first}
    if len(entries) > len(first) and quick[0].inliers < QUICK_SURE:
        rest = [e for e in entries if str(e.path) not in done]
        quick = sorted(quick + _pmap(quick_fit, rest), key=lambda f: f.rough)
        if quick[0].inliers < QUICK_MIN_INLIERS:
            return None
    else:
        # a amostra só acha "um parecido"; o certo costuma ser um vizinho de tamanho que ficou fora dela:
        # testa todos os de raio e altura parecidos com os melhores da amostra
        refs = [f.entry for f in quick[:4]]
        near = [e for e in entries if str(e.path) not in done and
                any(abs(e.radius - r.radius) <= NEAR_R and abs(e.height - r.height) <= NEAR_H for r in refs)]
        if near:
            quick = sorted(quick + _pmap(quick_fit, near), key=lambda f: f.rough)
    shortlist = [f.entry for f in quick[:SHORTLIST]]
    coarse = sorted(_pmap(lambda e: _fit_entry(reg, e, coarse=True), shortlist), key=lambda f: f.rough)
    top = _pmap(lambda f: _fit_entry(reg, f.entry, coarse=False, start=f.matrix),
                [f for f in coarse[:8] if np.isfinite(f.rms)])
    top.sort(key=lambda f: f.score)
    top = [f for f in top if f.accepted]
    if not top:
        return None
    return top, coarse


# ---------- processos: cada candidato num núcleo (o Python com threads fica preso no GIL) ----------
_POOL = None
_W: dict = {}


def _pack(f: Fit, index: dict) -> tuple:
    return (index[str(f.entry.path)], f.matrix, f.rms, f.inliers, f.coverage, f.penalty, f.explain)


def _unpack(t: tuple, entries) -> Fit:
    i, m, rms, inl, cov, pen, ex = t
    return Fit(entries[i], m, rms, inl, cov, pen, ex)


def _worker_init(entries):
    global _WORKERS
    _WORKERS = 1  # um núcleo por processo: sem disputa
    _W["entries"] = entries
    _W["index"] = {str(e.path): i for i, e in enumerate(entries)}
    for e in entries:  # já deixa as malhas e amostras prontas (vêm do cache em disco)
        try:
            e.samples(); _ = e.radius
        except Exception:  # noqa: BLE001
            pass


def _worker_ping(_x=None):
    return len(_W.get("entries", ()))


def _worker_site(v, fcs, site, sample_i, pre_i):
    key = (len(v), float(v[0, 0]) if len(v) else 0.0, len(fcs))
    if _W.get("scan_key") != key:
        _W["scan"] = trimesh.Trimesh(v, fcs, process=False); _W["scan_key"] = key
    ents = _W["entries"]
    r = _identify_site(_W["scan"], site, ents, [ents[i] for i in sample_i], [ents[i] for i in pre_i])
    if r is None:
        return site, None
    top, coarse = r
    return site, ([_pack(f, _W["index"]) for f in top], [_pack(f, _W["index"]) for f in coarse])


def _worker_fits(v, fcs, batch):
    key = (len(v), float(v[0, 0]) if len(v) else 0.0, len(fcs))
    if _W.get("scan_key") != key:
        _W["scan"] = trimesh.Trimesh(v, fcs, process=False); _W["scan_key"] = key; _W["regs"] = {}
    regs = _W.setdefault("regs", {})
    ents, out = _W["entries"], []
    for site, ei, start in batch:
        k = tuple(np.round(site.top, 4))
        if k not in regs:
            regs[k] = _Region(_W["scan"], site)
        out.append(_pack(_fit_entry(regs[k], ents[ei], coarse=False, start=start), _W["index"]))
    return out


def _fine_fits(scan, jobs) -> list:
    """Encaixes finos [(site, reg, entry, start)] → [Fit], nos processos quando possível."""
    if not jobs:
        return []
    if os.environ.get("SCOPE_DEBUG"):
        print("fine_fits jobs", len(jobs), "pool", _POOL is not None)
    if scan is not None and _POOL is not None and len(jobs) >= 4:
        ents = None
        try:
            index = {p: i for i, p in enumerate(_POOL[0])}
            if all(str(e.path) in index for _, _, e, _ in jobs):
                ex = _POOL[1]
                v, fcs = np.asarray(scan.vertices), np.asarray(scan.faces)
                n = max(1, min(_WORKERS, len(jobs)))
                chunks = [jobs[i::n] for i in range(n)]
                futs = [ex.submit(_worker_fits, v, fcs, [(s, index[str(e.path)], st) for s, _, e, st in c]) for c in chunks]
                by_entry = {str(e.path): e for _, _, e, _ in jobs}
                res = {}
                for c, fu in zip(chunks, futs):
                    for job, t in zip(c, fu.result()):
                        res[id(job)] = _unpack((0,) + tuple(t[1:]), [by_entry[str(job[2].path)]])
                return [res[id(j)] for j in jobs]
        except Exception as exc:  # noqa: BLE001  (sem processos: segue com threads)
            if os.environ.get("SCOPE_DEBUG"):
                print("fine_fits pool:", repr(exc))
    return _pmap(lambda j: _fit_entry(j[1], j[2], coarse=False, start=j[3]), jobs)


def _light(e: ScanbodyEntry) -> ScanbodyEntry:
    import dataclasses
    return dataclasses.replace(e, _mesh=None, _samples=None)


def _pool_for(entries):
    """Processos com a biblioteca já carregada (reaproveitados enquanto a biblioteca for a mesma)."""
    global _POOL
    from concurrent.futures import ProcessPoolExecutor
    sig = tuple(str(e.path) for e in entries)
    if _POOL is None or _POOL[0] != sig:
        if _POOL is not None:
            _POOL[1].shutdown(wait=False, cancel_futures=True)
        # cada processo com 1 thread de álgebra: 7 processos × 8 threads disputando os núcleos deixa tudo lento
        saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        os.environ.update({k: "1" for k in saved})
        try:
            ex = ProcessPoolExecutor(_WORKERS, initializer=_worker_init, initargs=([_light(e) for e in entries],))
            ex.submit(_worker_ping).result()  # os processos nascem aqui, com o ambiente acima
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        _POOL = (sig, ex)
    return _POOL[1]


def prewarm(entries) -> None:
    """Liga os processos e carrega a biblioteca neles em segundo plano (chamar quando a biblioteca é aberta):
    a primeira identificação já começa sem a espera de inicialização."""
    if _WORKERS <= 1 or not int(os.environ.get("SCOPE_PROCS", "0") or 0):
        return
    try:
        ex = _pool_for(_unique_paths(entries))
        for _ in range(_WORKERS):
            ex.submit(_worker_ping)
    except Exception:  # noqa: BLE001
        pass


def _unique_paths(entries):
    seen, out = set(), []
    for e in entries:
        k = str(e.path) if e.path else e.key
        if k not in seen:
            seen.add(k); out.append(e)
    return out


def _run_sites(scan, sites, entries, sample, pre, say):
    """Gera (site, top, coarse) dos candidatos aceitos, na ordem. Usa processos quando há vários candidatos."""
    global _POOL
    n = len(sites)
    # processos só se pedidos (SCOPE_PROCS): medido, as threads já paralelizam a álgebra e saem mais rápidas
    procs = int(os.environ.get("SCOPE_PROCS", "0") or 0)
    if n >= 2 and procs > 1:
        try:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            index = {str(e.path): i for i, e in enumerate(entries)}
            ex = _pool_for(entries)
            v, fcs = np.asarray(scan.vertices), np.asarray(scan.faces)
            si = [index[str(e.path)] for e in sample]
            pi = [index[str(e.path)] for e in pre]
            futs = {ex.submit(_worker_site, v, fcs, s, si, pi): k for k, s in enumerate(sites)}
            out = [None] * n
            for done, fut in enumerate(as_completed(futs), 1):
                say(f"loading.compare|{done}|{n}|{len(entries)}")
                k = futs[fut]
                site, r = fut.result()
                if r is not None:
                    estimate_axis(scan, site)
                    out[k] = (site, [_unpack(t, entries) for t in r[0]], [_unpack(t, entries) for t in r[1]])
            # 2ª passada: com os modelos já achados (o mesmo costuma repetir), nos candidatos que falharam
            known = list({str(f.entry.path): f.entry for o in out if o for f in o[1]}.values())
            for k, s in enumerate(sites):
                if out[k] is None and known:
                    r = _identify_site(scan, s, entries, known, pre, known)
                    if r is not None:
                        out[k] = (s, r[0], r[1])
            for o in out:
                if o is not None:
                    yield o
            return
        except ImportError:  # noqa: BLE001  (sem processos — ex.: ambiente restrito — segue no modo simples)
            _POOL = None
    known: dict = {}
    for i, site in enumerate(sites):
        say(f"loading.compare|{i + 1}|{n}|{len(entries)}")
        r = _identify_site(scan, site, entries, sample, pre, list(known.values()))
        if r is None:
            continue
        known.update({str(f.entry.path): f.entry for f in r[0]})
        yield site, r[0], r[1]


def identify(scan: trimesh.Trimesh, entries: list[ScanbodyEntry], progress: Progress | None = None,
             max_sites: int = 10) -> list[Found]:
    """Acha e identifica os scanbodies da arcada. Lista vazia se nenhum encaixa em nenhum da biblioteca."""
    say = progress or (lambda _m: None)
    # a mesma malha aparece em várias variantes (laboratório/intraoral, giro): identifica uma vez por arquivo
    all_entries = list(entries)
    seen, uniq = set(), []
    for e in entries:
        k = str(e.path) if e.path else e.key
        if k not in seen:
            seen.add(k); uniq.append(e)
    entries = uniq
    if not entries:
        return []
    # amostra de tamanhos diferentes para a triagem dos candidatos
    by_size: dict = {}
    for e in entries:
        by_size.setdefault((round(e.radius, 1), round(e.height)), e)
    sample = list(by_size.values())
    sample = sample[:: max(1, len(sample) // DIVERSE)][:DIVERSE]
    pre = sample[:: max(1, len(sample) // PRESCREEN)][:PRESCREEN]
    up0 = estimate_up(scan)
    pending: list = []
    for up in (up0, -up0):
        say("loading.search")
        sites = find_sites(scan, up, max_sites=max_sites)
        for site, top, coarse in _run_sites(scan, sites, entries, sample, pre, say):
            if any(np.linalg.norm(top[0].matrix[:3, 3] - p[2][0].matrix[:3, 3]) < 3.0 for p in pending):
                continue
            pending.append((site, _Region(scan, site), top, coarse))
        if pending:
            break
    pending = _consistent(scan, pending)
    pending = _polish_spin(pending)
    jobs = [_tie_jobs(site, reg, top, entries) for site, reg, top, _ in pending]
    flat = _fine_fits(scan, [j for js in jobs for j in js])
    results: list[Found] = []
    pos = 0
    for k, (site, reg, top, _) in enumerate(pending):
        results.append(_build_found(site, reg, top, entries, all_entries, k, flat[pos:pos + len(jobs[k])]))
        pos += len(jobs[k])
    # numera da esquerda para a direita no eixo maior da arcada
    if len(results) > 1:
        pos = np.array([r.fit.matrix[:3, 3] for r in results])
        _, _, vt = np.linalg.svd(pos - pos.mean(0), full_matrices=False)
        order = np.argsort(pos @ vt[0])
        results = [results[i] for i in order]
        for k, r in enumerate(results):
            r.index = k
    return results

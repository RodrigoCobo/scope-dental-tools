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

from pathlib import Path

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
    face: np.ndarray | None = None  # centro da face do topo, mesmo sem inclinação (o ponto mais alto fica na borda)
    cap: np.ndarray | None = None  # centro da área voltada para cima perto do topo (outra estimativa do centro)
    extra: bool = False  # ponta achada só de perto (fim da fila): para seguir, o encaixe inicial tem de ser bom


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


EXTRA_SITES = int(os.environ.get("SCOPE_EXTRA_SITES", "8"))
EXTRA_MIN_H = float(os.environ.get("SCOPE_EXTRA_MIN_H", "2.0"))  # mm acima do entorno para uma ponta extra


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
    def peaks_of(radius: float) -> list[Site]:
        rp = int(round(radius / cell))
        yy, xx = np.mgrid[-rp:rp + 1, -rp:rp + 1]
        pk = (tophat >= ndimage.maximum_filter(tophat, footprint=(xx ** 2 + yy ** 2) <= rp * rp)) & (tophat >= min_height)
        out: list[Site] = []
        for pu, pw in zip(*np.nonzero(pk)):
            sel = (np.abs(iu - pu) <= rp) & (np.abs(iw - pw) <= rp)
            if sel.any():
                i = np.nonzero(sel)[0][np.argmax(h[sel])]
                out.append(Site(v[i].copy(), up.copy(), float(tophat[pu, pw])))
        out.sort(key=lambda s: -s.score)
        kept: list[Site] = []
        for s in out:  # plateaus dão vários máximos: um por região
            if all(np.linalg.norm(s.top - k.top) > 2.5 for k in kept):
                kept.append(s)
        return kept

    main = peaks_of(2.5)[:max_sites]
    # pontas que só aparecem olhando de perto: um scanbody baixo ou inclinado encostado num dente mais alto não é
    # o máximo num raio de 2,5 mm. Entram no fim da fila (não tiram lugar dos principais) e o filtro rápido do
    # encaixe descarta o que não for scanbody
    extra = [s for s in peaks_of(1.2) if s.score >= max(min_height, EXTRA_MIN_H)
             and all(np.linalg.norm(s.top - k.top) > 2.0 for k in main)]
    if extra:  # na fila, primeiro o que tem parede íngreme logo abaixo da ponta (gengiva e cristas não têm)
        steep = _steepness(scan, up, extra)
        extra = [s for s, k in sorted(zip(extra, steep), key=lambda t: -t[1]) if k >= 0.18]
    for s in extra:
        s.extra = True
    return main + extra[:EXTRA_SITES]


def _steepness(scan, up, sites, radius: float = 3.0, depth: float = 4.0) -> list[float]:
    """Fração da área perto de cada ponta (até `radius` ao lado e `depth` abaixo) com parede íngreme."""
    cen = np.asarray(scan.triangles_center)
    nz = np.abs(np.asarray(scan.face_normals) @ up)
    area = np.asarray(scan.area_faces)
    tree = _face_tree(scan)
    out = []
    for s in sites:
        idx = np.asarray(tree.query_ball_point(s.top, np.hypot(radius, depth)), int)
        if len(idx) == 0:
            out.append(0.0); continue
        rel = cen[idx] - s.top
        hh = rel @ up
        lat = np.linalg.norm(rel - np.outer(hh, up), axis=1)
        m = (lat < radius) & (hh < 0.3) & (hh > -depth)
        a = area[idx][m]
        out.append(float(a[nz[idx][m] < 0.55].sum() / max(a.sum(), 1e-9)))
    return out


def _face_tree(scan):
    t = scan.__dict__.get("_scope_face_tree")
    if t is None:
        from scipy.spatial import cKDTree
        t = cKDTree(np.asarray(scan.triangles_center))
        scan.__dict__["_scope_face_tree"] = t
    return t


def estimate_axis(scan: trimesh.Trimesh, site: Site, radius: float = 3.2) -> None:
    """Eixo do scanbody pela face plana do topo: perto do ponto mais alto, a direção de normal que mais área reúne
    (as paredes laterais espalham as normais em círculo; só o topo as junta). Preenche `site.axis`/`site.center`
    quando o eixo se afasta do "para cima" da arcada (scanbodies de implantes inclinados)."""
    cen = np.asarray(scan.triangles_center)
    # centro do "chapéu": o que olha para cima até 1,6 mm abaixo do ponto mais alto e a até 4 mm do eixo. Com o
    # scanbody um pouco inclinado, o ponto mais alto fica na borda do topo; o centro do chapéu fica no meio dele
    rel = cen - site.top
    h = rel @ site.up
    lat = np.linalg.norm(rel - np.outer(h, site.up), axis=1)
    sel = (lat < 4.0) & (h > -1.6) & (np.asarray(scan.face_normals) @ site.up > 0.7)
    if sel.any():
        w = np.asarray(scan.area_faces)[sel]
        site.cap = (cen[sel] * w[:, None]).sum(0) / w.sum()
    # em volta do centro do chapéu (o ponto mais alto de um scanbody inclinado fica na borda e a esfera em volta
    # dele pega mais parede que topo)
    mid = site.cap if site.cap is not None else site.top
    near = np.nonzero(np.linalg.norm(cen - mid, axis=1) < radius)[0]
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
        _axis_from_wall(scan, site, mid)  # topo arredondado ou cônico: o eixo vem da parede
        return
    axis = (n[sel] * a[sel][:, None]).sum(0)
    axis /= np.linalg.norm(axis)
    site.face = (cen[near[sel]] * a[sel][:, None]).sum(0) / a[sel].sum()
    tilt = np.degrees(np.arccos(np.clip(axis @ site.up, -1, 1)))
    if tilt > 40.0:  # mais que 40°: é uma face lateral plana (indexação), não o topo
        _axis_from_wall(scan, site, mid)
        return
    if tilt < 8.0:  # topo reto; mas há topos chanfrados: a parede confirma (ou não) que a peça está em pé
        _axis_from_wall(scan, site, mid, strict=True)
        return
    site.axis = axis
    site.center = (cen[near[sel]] * a[sel][:, None]).sum(0) / a[sel].sum()


def _wall_axis(scan, site, mid, radius: float = 3.6, depth: float = 4.5):
    """Eixo pela parede: as normais de uma parede cilíndrica são perpendiculares ao eixo, então o eixo é a direção
    em que elas menos variam (menor autovalor de Σ a·n·nᵀ). Refina em casca: com o eixo da volta anterior, fica só
    com a parede à distância típica dele (tira gengiva e dente vizinho). Devolve (eixo, razão dos autovalores)."""
    cen = np.asarray(scan.triangles_center)
    n = np.asarray(scan.face_normals)
    area = np.asarray(scan.area_faces)
    axis, c = np.asarray(site.up, float), np.asarray(mid, float)
    ratio = 1.0
    for it in range(int(os.environ.get("SCOPE_WALL_IT", "4"))):
        rel = cen - c
        h = rel @ axis
        radial = rel - np.outer(h, axis)
        lat = np.linalg.norm(radial, axis=1)
        m = (lat < radius) & (h < 0.5) & (h > -depth) & (np.abs(n @ axis) < 0.75)
        if it > 0 and m.sum() >= 40:  # casca: parede a uma distância parecida do eixo e olhando para fora
            r0 = float(np.median(lat[m]))
            outward = np.einsum("ij,ij->i", n, radial) > 0.5 * lat
            m &= (np.abs(lat - r0) < 0.8) & outward
        if m.sum() < 40:
            return None, 1.0
        nn, a = n[m], area[m]
        w, vec = np.linalg.eigh((nn * a[:, None]).T @ nn)
        new = vec[:, 0] * np.sign(vec[:, 0] @ site.up)
        ratio = float(w[0] / max(w[1], 1e-12))
        # o centro da casca: média dos pontos da parede projetada no plano do eixo novo
        pts = cen[m]
        hh = (pts - c) @ new
        c = c + ((pts - c) - np.outer(hh, new)).mean(0) * 0.0  # mantém o topo; só o eixo muda
        if np.degrees(np.arccos(np.clip(new @ axis, -1, 1))) < 0.3:
            axis = new
            break
        axis = new
    return axis, ratio


def _axis_from_wall(scan, site, mid, radius: float = 3.6, depth: float = 4.5, strict: bool = False) -> None:
    """Eixo pela parede, para topos arredondados, cônicos ou chanfrados (ver _wall_axis)."""
    axis, ratio = _wall_axis(scan, site, mid, radius, depth)
    if axis is None or ratio > (0.08 if strict else 0.15):  # as normais não formam um anel
        return
    tilt = np.degrees(np.arccos(np.clip(axis @ site.up, -1, 1)))
    if 8.0 <= tilt <= 40.0:
        site.axis = axis
        site.center = mid


# ---------------------------------------------------------------- encaixe

_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))
QUICK_DROP = 0.58  # abaixo disso na amostra: não é scanbody
EXTRA_DROP = float(os.environ.get("SCOPE_EXTRA_DROP", "0.7"))  # o mesmo para as pontas extras
QUICK_SURE = 0.72  # a partir daqui a amostra já basta (sem olhar a biblioteca toda)
QUICK_MIN_INLIERS = 0.6  # na triagem rápida os pontas reais passam de ~0,7 e as falsas (dente, gengiva) ficam abaixo de ~0,57
TIE_RMS = 0.035  # mm: diferença de encaixe abaixo da qual dois formatos são tidos como indistinguíveis no escaneamento
PRESCREEN = 16  # primeira triagem de cada ponta (barata): dente e gengiva ficam abaixo de ~0,47, scanbody passa de ~0,63
DIVERSE = 48  # tamanhos diferentes testados primeiro em cada ponta
POOR_RMS = 0.06  # mm: encaixe final pior que isto num ponto que a triagem deu como scanbody → olha a biblioteca toda
SHORTLIST = 18  # quantos scanbodies passam da triagem rápida para a busca completa


import threading as _threading
_LOCAL = _threading.local()


def _pmap(fn, items):
    """Roda `fn` nos itens em paralelo (as consultas à árvore e a álgebra liberam o GIL)."""
    items = list(items)
    if _WORKERS <= 1 or len(items) < 4 or getattr(_LOCAL, "single", False):
        return [fn(i) for i in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(_WORKERS) as ex:
        return list(ex.map(fn, items))

class _Grid:
    """Vizinho mais próximo por tabela: uma grade 3D (células de `h` mm) que guarda, em cada célula perto da
    superfície, o ponto mais próximo do centro dela. A consulta vira uma leitura de tabela (dezenas de vezes mais
    rápida que a árvore). O ponto devolvido fica a no máximo meia diagonal de célula do mais próximo de verdade:
    serve para as voltas do ICP; a nota final de cada encaixe usa a árvore."""

    def __init__(self, pts: np.ndarray, tree: cKDTree, h: float = 0.2, band: float = 1.4):
        self.h = h
        self.lo = pts.min(0) - band
        self.shape = np.ceil((pts.max(0) + band - self.lo) / h).astype(int) + 1
        g = np.indices(self.shape, dtype=np.float32).reshape(3, -1).T * h + self.lo + h / 2
        d, j = tree.query(g, distance_upper_bound=band, workers=-1)
        j = j.astype(np.int32); j[~np.isfinite(d)] = -1
        self.idx = j
        self.pts = pts

    def query(self, p: np.ndarray):
        c = np.floor((p - self.lo) / self.h).astype(np.int64)
        inside = np.all((c >= 0) & (c < self.shape), axis=1)
        flat = np.where(inside, (c[:, 0] * self.shape[1] + c[:, 1]) * self.shape[2] + c[:, 2], 0)
        j = np.where(inside, self.idx[flat], -1)
        miss = j < 0
        j = np.where(miss, 0, j)
        d = np.linalg.norm(p - self.pts[j], axis=1)
        d[miss] = np.inf
        return d, j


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
        self.scan = scan
        self._grid_c = None
        self._grid_lock = _threading.Lock()

    @property
    def grid_c(self) -> "_Grid":
        """Tabela de vizinhos da versão rala (montada na primeira busca rápida)."""
        if self._grid_c is None:
            with self._grid_lock:
                if self._grid_c is None:
                    self._grid_c = _Grid(self.pts_c, self.tree_c)
        return self._grid_c




def _par(x) -> int:
    """Consultas grandes à árvore usam todos os núcleos; nas pequenas, criar threads custa mais que ganha. Dentro
    de uma thread que já é uma de várias (um candidato por núcleo), uma só."""
    if getattr(_LOCAL, "single", False):
        return 1
    return -1 if np.size(x) > 90000 else 1


def _rotvecs(w: np.ndarray) -> np.ndarray:
    """Matrizes de rotação (k×3×3) de vários vetores de rotação (k×3), pela fórmula de Rodrigues."""
    th = np.linalg.norm(w, axis=1)
    ax = w / np.maximum(th, 1e-12)[:, None]
    kk = np.zeros((len(w), 3, 3))
    kk[:, 0, 1], kk[:, 0, 2], kk[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    kk[:, 1, 0], kk[:, 2, 0], kk[:, 2, 1] = ax[:, 2], -ax[:, 1], ax[:, 0]
    return np.eye(3) + np.sin(th)[:, None, None] * kk + (1 - np.cos(th))[:, None, None] * (kk @ kk)


def _cross(a, b):
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


def _icp_batch(src, src_n, tgt, tgt_n, tree, ms, iters: int = 35, max_d: float = 1.2, valid=None, grid=None):
    """O ICP ponto-a-plano de `restoration.implants._icp`, para várias poses iniciais de uma vez (mesmas contas:
    limite de distância que encolhe a cada volta, inliers, rms ponto-a-plano até 0,25 mm). Uma consulta à
    árvore e uma solução 6×6 por pose em cada volta: a sobrecarga do Python some. Nas buscas longas, as voltas
    do começo usam um terço dos pontos e as 10 últimas, todos (a pose final é a mesma, bem mais depressa).
    Devolve [(m, rms, inl)]."""
    ms = np.array(ms, float)
    k = len(ms)
    if src.ndim == 3:  # um conjunto de pontos por pose (vários scanbodies num lote só; `valid` marca os de verdade)
        return _icp_batch_each(src, tgt, tgt_n, tree, ms, iters, max_d, valid, grid)
    sub = src[::3] if (iters >= 30 and len(src) > 1200) else src
    alive = np.ones(k, bool)
    for it in range(iters):
        idx = np.nonzero(alive)[0]
        if not len(idx):
            break
        pts = src if (sub is src or it >= iters - 10) else sub
        n = len(pts)
        mm = ms[idx]
        p = np.matmul(pts, mm[:, :3, :3].transpose(0, 2, 1)) + mm[:, None, :3, 3]
        d, j = (grid or tree).query(p.reshape(-1, 3), **({} if grid else {"workers": _par(p)}))
        d = d.reshape(len(idx), n); j = j.reshape(len(idx), n)
        ok = d < max_d * (1.0 - 0.7 * it / iters)
        few = ok.sum(1) < 30
        if few.any():  # poucos pares: essa pose falhou (como no ICP de uma pose só)
            alive[idx[few]] = False
            ms[idx[few]] = np.nan
        q, nn = tgt[j], tgt_n[j]
        a = np.concatenate([_cross(p, nn), nn], axis=2)
        b = ((q - p) * nn).sum(-1)
        aw = (a * ok[..., None]).transpose(0, 2, 1)
        sol = np.linalg.solve(aw @ a + np.eye(6) * 1e-10, aw @ b[..., None])[..., 0]
        st = np.tile(np.eye(4), (len(idx), 1, 1))
        st[:, :3, :3] = _rotvecs(sol[:, :3]); st[:, :3, 3] = sol[:, 3:]
        upd = ~few
        ms[idx[upd]] = st[upd] @ mm[upd]
        done = np.linalg.norm(sol, axis=1) < 1e-6
        if pts is src:  # convergiu de verdade só com todos os pontos
            alive[idx[done & upd]] = False
    res = [(np.eye(4), np.inf, 0.0)] * k
    gi = np.nonzero(~np.isnan(ms[:, 0, 0]))[0]
    if len(gi):
        mm = ms[gi]
        n = len(src)
        p = np.matmul(src, mm[:, :3, :3].transpose(0, 2, 1)) + mm[:, None, :3, 3]
        d, j = tree.query(p.reshape(-1, 3), workers=_par(p))
        d = d.reshape(len(gi), n); j = j.reshape(len(gi), n)
        ok = d < 0.25
        pd = np.abs(((p - tgt[j]) * tgt_n[j]).sum(-1))
        for r, g in enumerate(gi):
            o = ok[r]
            rms = float(np.sqrt(np.mean(pd[r][o] ** 2))) if o.any() else np.inf
            res[g] = (ms[g], rms, float(o.mean()))
    return res


def _icp_batch_each(src, tgt, tgt_n, tree, ms, iters, max_d, valid, grid=None):
    """`_icp_batch` com pontos próprios por pose (src: k×n×3; valid: k×n)."""
    k, n = src.shape[:2]
    valid = np.ones((k, n), bool) if valid is None else valid
    nval = valid.sum(1)
    alive = np.ones(k, bool)
    for it in range(iters):
        idx = np.nonzero(alive)[0]
        if not len(idx):
            break
        mm = ms[idx]
        p = np.matmul(src[idx], mm[:, :3, :3].transpose(0, 2, 1)) + mm[:, None, :3, 3]
        d, j = (grid or tree).query(p.reshape(-1, 3), **({} if grid else {"workers": _par(p)}))
        d = d.reshape(len(idx), n); j = j.reshape(len(idx), n)
        ok = (d < max_d * (1.0 - 0.7 * it / iters)) & valid[idx]
        few = ok.sum(1) < 30
        if few.any():
            alive[idx[few]] = False
            ms[idx[few]] = np.nan
        q, nn = tgt[j], tgt_n[j]
        a = np.concatenate([_cross(p, nn), nn], axis=2)
        b = ((q - p) * nn).sum(-1)
        aw = (a * ok[..., None]).transpose(0, 2, 1)
        sol = np.linalg.solve(aw @ a + np.eye(6) * 1e-10, aw @ b[..., None])[..., 0]
        st = np.tile(np.eye(4), (len(idx), 1, 1))
        st[:, :3, :3] = _rotvecs(sol[:, :3]); st[:, :3, 3] = sol[:, 3:]
        upd = ~few
        ms[idx[upd]] = st[upd] @ mm[upd]
        alive[idx[(np.linalg.norm(sol, axis=1) < 1e-6) & upd]] = False
    res = [(np.eye(4), np.inf, 0.0)] * k
    gi = np.nonzero(~np.isnan(ms[:, 0, 0]))[0]
    if len(gi):
        mm = ms[gi]
        p = np.matmul(src[gi], mm[:, :3, :3].transpose(0, 2, 1)) + mm[:, None, :3, 3]
        d, j = tree.query(p.reshape(-1, 3), workers=_par(p))
        d = d.reshape(len(gi), n); j = j.reshape(len(gi), n)
        ok = (d < 0.25) & valid[gi]
        pd = np.abs(((p - tgt[j]) * tgt_n[j]).sum(-1))
        for r, g in enumerate(gi):
            o = ok[r]
            rms = float(np.sqrt(np.mean(pd[r][o] ** 2))) if o.any() else np.inf
            res[g] = (ms[g], rms, float(o.sum() / max(nval[g], 1)))
    return res


def _tilts(coarse: bool):
    if not coarse:
        return [(0.0, 0.0)] + [(np.radians(t), np.radians(a)) for t in (6.0, 12.0) for a in range(0, 360, 60)]
    return [(0.0, 0.0)] + [(np.radians(7.0), np.radians(a)) for a in (0, 180)]


def _entry_src(entry: ScanbodyEntry):
    """Pontos e normais do scanbody que entram no encaixe (sem a base, que some na gengiva)."""
    c = entry.__dict__.get("_src")
    if c is None:
        pts, nrm = entry.samples()
        keep = (pts[:, 2] - entry.platform_z) > CUT_BASE
        c = entry.__dict__["_src"] = (pts[keep], nrm[keep], float(entry.mesh.vertices[:, 2].max()))
    return c


def _fit_many(reg: _Region, entries: list, coarse: bool = True, quick: bool = True, hint: str = "both") -> list:
    """`_fit_entry` (busca sem pose inicial, rápida ou grossa) para vários scanbodies de uma vez: as poses
    iniciais de todos entram num único ICP em lote (os que têm menos pontos são completados com pontos sem peso).
    Mesmo resultado, sem uma chamada por scanbody."""
    entries = list(entries)
    if not entries:
        return []
    step = 10 if quick else 6
    iters = 8 if quick else 10
    srcs, owners, cands = [], [], []
    out: list = [None] * len(entries)
    for i, e in enumerate(entries):
        src, src_n, top = _entry_src(e)
        if len(src) < 60:
            out[i] = Fit(e, np.eye(4), np.inf, 0.0, 0.0)
            continue
        cs = _starts_for(reg, src, top, coarse, quick, hint)
        srcs.append((src[::step], src_n[::step]))
        owners += [len(srcs) - 1] * len(cs)
        cands += cs
        out[i] = len(srcs) - 1
    if cands:
        nmax = max(len(a) for a, _ in srcs)
        P = np.zeros((len(srcs), nmax, 3)); N = np.zeros((len(srcs), nmax, 3)); W = np.zeros((len(srcs), nmax), bool)
        for k, (a, b) in enumerate(srcs):
            P[k, :len(a)] = a; N[k, :len(a)] = b; W[k, :len(a)] = True
        own = np.asarray(owners)
        runs = _icp_batch(P[own], N[own], reg.pts_c, reg.normals_c, reg.tree_c, cands, iters=iters, max_d=1.0,
                          valid=W[own], grid=reg.grid_c)
    best: dict = {}
    for (m, rms, inl), k in zip(runs if cands else [], owners):
        score = rms / max(inl, 1e-3)
        if k not in best or score < best[k][0]:
            best[k] = (score, m, rms, inl)
    res = []
    for i, e in enumerate(entries):
        o = out[i]
        if isinstance(o, Fit):
            res.append(o); continue
        _, m, rms, inl = best[o]
        if not np.isfinite(rms):
            res.append(Fit(e, m, np.inf, 0.0, 0.0)); continue
        res.append(Fit(e, m, rms, inl, _coverage(reg, e, m), 0.0, 1.0))
    return res


def _starts_for(reg: _Region, src, top: float, coarse: bool, quick: bool, hint: str) -> list:
    """Poses iniciais da busca sem pose: eixo da arcada (e algumas inclinações) × giros, com o topo do scanbody no
    topo do candidato; e o eixo da face plana do topo, se o scanbody parece inclinado."""
    site = reg.site
    cands = []
    perp = np.cross(site.up, [1.0, 0, 0] if abs(site.up[0]) < 0.9 else [0, 1.0, 0])
    perp /= np.linalg.norm(perp)
    spins = np.radians(np.arange(0, 360, 90 if quick else 45 if coarse else 15))
    centers: list = []
    for c in (site.face, site.cap):
        if c is not None and np.linalg.norm(c - site.top) > 0.8 and all(np.linalg.norm(c - o) > 0.8 for o in centers):
            centers.append(c)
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
            for c in centers:  # e pelos centros estimados do topo
                m2 = m.copy()
                m2[:3, 3] = c - rot @ np.array([0, 0, top]) - axis * 0.1
                cands.append(m2)
    if site.axis is not None and hint != "none":  # scanbody inclinado: começa também pelo eixo da face do topo
        for spin in np.radians(np.arange(0, 360, 90 if (quick or coarse) else 30)):
            rot = _frame_from_axis(site.axis, spin)
            m = np.eye(4)
            m[:3, :3] = rot
            m[:3, 3] = site.center - rot @ np.array([0, 0, top])
            cands.append(m)
    return cands


def _fit_entry(reg: _Region, entry: ScanbodyEntry, coarse: bool, start: np.ndarray | None = None,
               quick: bool = False, hint: str = "both") -> Fit:
    if start is None and (coarse or quick):
        return _fit_many(reg, [entry], coarse=coarse, quick=quick, hint=hint)[0]
    src, src_n, top = _entry_src(entry)
    if len(src) < 60:
        return Fit(entry, np.eye(4), np.inf, 0.0, 0.0)
    step = 10 if quick else 6 if coarse else 1
    best = None
    if start is not None:
        cands = [start]
        if not coarse and not quick:
            cands.append(_refine_top_and_spin(reg, entry, start))
    else:
        cands = _starts_for(reg, src, top, coarse, quick, hint)
    iters = 8 if quick else 10 if coarse else 40
    feat = _feature_points(entry) if (not coarse and not quick) else None
    if coarse or quick:
        runs = _icp_batch(src[::step], src_n[::step], reg.pts_c, reg.normals_c, reg.tree_c, cands, iters=iters,
                          max_d=1.0, grid=reg.grid_c)
    else:
        runs = _icp_batch(src, src_n, reg.pts, reg.normals, reg.tree, cands, iters=iters, max_d=0.6)
    for m, rms, inl in runs:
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
    # a árvore das amostras fica no referencial do próprio scanbody (montada uma vez): o escaneamento é que vai
    # para esse referencial (transformação rígida: as distâncias são as mesmas)
    c = entry.__dict__.get("_cov")
    if c is None:
        pts, _ = entry.samples()
        v = np.asarray(entry.mesh.vertices)
        c = entry.__dict__["_cov"] = (cKDTree(pts), float(np.linalg.norm(v[:, :2], axis=1).max()),
                                      float(v[:, 2].max()), float(v[:, 2].min()))
    tree, r, top, zmin = c
    inv = np.linalg.inv(m)
    loc = reg.pts @ inv[:3, :3].T + inv[:3, 3]
    z = loc[:, 2] - entry.platform_z
    # só a altura que a malha desenha: muitas bibliotecas trazem apenas o topo do scanbody (o corpo de baixo,
    # que aparece no escaneamento, não está na malha e não pode contar contra ela)
    env = (np.einsum("ij,ij->i", loc[:, :2], loc[:, :2]) < (r + 0.15) ** 2) & (z > CUT_BASE + 1.0) \
        & (loc[:, 2] > zmin + 0.3) & (loc[:, 2] < top + 2.0)
    if env.sum() < 30:
        return 0.0
    d = tree.query(loc[env], distance_upper_bound=0.3)[0]
    return float((d < 0.3).mean())


def _wide_region(scan, site: Site, fit: Fit) -> "_Region":
    """Região do escaneamento que cobre a barra inteira (larga): de cima do ponto mais alto da peça até abaixo do
    mais baixo, e até a ponta mais afastada do eixo. Com a região do scanbody fino (centrada na plataforma), o topo
    da barra ficava de fora e o mapa de calor o pintava de vermelho (sem escaneamento por perto)."""
    w = np.asarray(fit.entry.mesh.vertices) @ fit.matrix[:3, :3].T + fit.matrix[:3, 3]
    h = (w - site.top) @ site.up
    top = site.top + site.up * float(h.max())
    rel = w - top
    along = rel @ site.up
    horiz = np.linalg.norm(rel - np.outer(along, site.up), axis=1)
    box = Site(top, site.up, site.score, site.axis, site.center)
    return _Region(scan, box, radius=float(horiz.max()) + 2.0, depth=float(-along.min()) + 2.0)


_HOLES: dict = {}


def _hole_tree(scan) -> cKDTree | None:
    """Árvore dos vértices nas bordas abertas do escaneamento (buracos e o contorno recortado)."""
    if scan is None:
        return None
    key = id(scan)
    hit = _HOLES.get(key)
    if hit is not None and hit[0] is scan:
        return hit[1]
    from trimesh.grouping import group_rows
    e = scan.edges_sorted
    b = np.unique(e[group_rows(e, require_count=1)].ravel())
    tree = cKDTree(np.asarray(scan.vertices)[b]) if len(b) else None
    if len(_HOLES) > 8:
        _HOLES.clear()
    _HOLES[key] = (scan, tree)
    return tree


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
    # buraco no escaneamento (o scanner não alcançou: fresta entre peças, sombra): o ponto mais próximo do
    # escaneamento é a borda do buraco e a distância até ele não mede encaixe nenhum. Fica como "sem escaneamento"
    holes = _hole_tree(getattr(scan_reg, "scan", None))
    if holes is not None:
        far = np.nonzero(d > 0.15)[0]
        if len(far):
            at_edge = holes.query(scan_reg.pts[j[far]], distance_upper_bound=0.45)[0] < 0.45
            d[far[at_edge]] = np.nan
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


def _same_shape_candidates(best: ScanbodyEntry, entries: list, tol: float = 0.16, limit: int = 14,
                           min_rows: int = 4) -> list:
    """Os modelos de silhueta igual à do `best` na parte à vista (nem a gengiva nem o escaneamento os distinguem)."""
    pb = _profile(best)
    out = []
    for e in entries:
        if str(e.path) == str(best.path):
            continue
        pe = _profile(e)
        both = (pe[:, 0] > 0) & (pb[:, 0] > 0)  # só a faixa (a partir do topo) que as duas malhas desenham
        if both.sum() < min_rows:  # pouca altura em comum: não dá para dizer que são iguais
            continue
        d = float(np.abs(pe[both] - pb[both]).max())
        if d <= tol:
            out.append((d, e))
    return [e for _, e in sorted(out, key=lambda x: x[0])[:limit]]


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
NEAR_TRY = float(os.environ.get("SCOPE_NEAR_TRY", "0.5"))  # triagem entre isto e o corte: testa os vizinhos antes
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


_SHAPE_GROUP: dict = {}  # modelo encaixado no desempate → outros de perfil igual (cópias em outras pastas)


def _tie_jobs(site, reg, top, entries) -> list:
    best = top[0]
    have = {str(f.entry.path) for f in top}
    # a mesma peça em pastas de vários sistemas (às vezes com outra malha) ocuparia todas as vagas: encaixa uma de
    # cada perfil e, se ela empatar, as do mesmo perfil empatam junto (_SHAPE_GROUP)
    reps: list = []
    for e in _same_shape_candidates(best.entry, entries, limit=400):
        pe = _profile(e)
        for r in reps:
            pr = _profile(r)
            both = (pe[:, 0] > 0) & (pr[:, 0] > 0)
            if both.sum() >= 8 and float(np.abs(pe[both, 0] - pr[both, 0]).max()) < 0.02:
                _SHAPE_GROUP.setdefault(str(r.path), set()).add(str(e.path))
                break
        else:
            reps.append(e)
    cands = [e for e in reps if str(e.path) not in have][:14]
    return [(site, reg, e, _top_aligned(best, e)) for e in cands]


def _mesh_key(e) -> str:
    """Chave da malha (vértices arredondados + altura da plataforma): cópias idênticas em pastas diferentes."""
    k = e.__dict__.get("_mesh_key")
    if k is None:
        import hashlib
        v = np.round(np.asarray(e.mesh.vertices, float), 3)
        k = hashlib.md5(v.tobytes()).hexdigest() + f"|{e.platform_z:.3f}"
        e.__dict__["_mesh_key"] = k
    return k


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
    for t in list(tied_paths):
        tied_paths |= _SHAPE_GROUP.get(t, set())
    # perfil à vista praticamente igual (mesma silhueta nos 5 mm de cima): também empata, sem precisar de encaixe
    tied_paths |= {str(e.path) for e in _same_shape_candidates(best.entry, entries, tol=0.05, limit=200, min_rows=10)}
    # a mesma malha copiada em pastas de outros sistemas (mesmo scanbody para conexões diferentes) também empata
    tied_e = [e for e in all_entries if str(e.path) in tied_paths]
    sizes = {len(e.mesh.vertices) for e in tied_e}
    keys = {_mesh_key(e) for e in tied_e}
    equiv = [e for e in all_entries if str(e.path) in tied_paths
             or (len(e.mesh.vertices) in sizes and _mesh_key(e) in keys)]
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
    up = estimate_up(scan) if up is None else np.asarray(up, float)
    f = _find_bar(scan, entries, [point], up, index, known=known)
    if f is not None:
        return f
    cands = [s for s in find_sites(scan, up, max_sites=60, min_height=1.2) if np.linalg.norm(s.top - point) < 9.0]
    if cands:
        site = min(cands, key=lambda s: np.linalg.norm(s.top - point))
    else:  # sem ponta clara: o ponto mais alto (para o lado "para cima") perto do clique
        site = _highest(np.asarray(scan.vertices, float), point, up)
    return _find_thin(scan, entries, [site] if site is not None else [], known, index)


AREA_MARGIN = 2.5  # mm em volta da área pintada que também entram na busca (a pintura nunca pega a peça inteira)
AREA_SITES = 5  # pontas tentadas dentro da área


def find_in_area(scan: trimesh.Trimesh, entries: list, painted, up=None, known: list | None = None,
                 index: int = 0) -> Found | None:
    """Procura um scanbody na área pintada pelo usuário (`painted`: um valor lógico por vértice do escaneamento).
    A busca só vê a área e uma folga em volta: o dente, a gengiva e as peças vizinhas não atrapalham."""
    painted = np.asarray(painted, bool)
    v = np.asarray(scan.vertices, float)
    if painted.sum() < 30:
        return None
    area = v[painted]
    up = estimate_up(scan) if up is None else np.asarray(up, float)
    near = cKDTree(area).query(v, distance_upper_bound=AREA_MARGIN)[0] <= AREA_MARGIN
    keep = np.nonzero(near[scan.faces].all(1))[0]
    if len(keep) < 40:
        return None
    local = scan.submesh([keep], append=True, repair=False)
    f = _find_bar(local, entries, _scatter(area, up), up, index, area=area, full=scan, known=known)
    if f is None:
        tree = cKDTree(area)
        sites = [s for s in find_sites(scan, up, max_sites=60, min_height=1.2) if tree.query(s.top)[0] < 1.0]
        sites.sort(key=lambda s: -s.score)
        high = Site(area[np.argmax(area @ up)].copy(), up.copy(), 0.0)  # e o ponto mais alto da área, com ou sem ponta
        if all(np.linalg.norm(high.top - s.top) > 1.5 for s in sites[:AREA_SITES]):
            sites = [*sites[:AREA_SITES], high]
        f = _find_thin(local, entries, sites[:AREA_SITES + 1], known, index, area=area)
    if f is None:
        return None
    from . import wide  # o mapa de calor olha o escaneamento inteiro (a borda da área não é buraco)
    try:
        reg = _wide_region(scan, f.site, f.fit) if wide.is_wide(f.entry) else _Region(scan, f.site)
    except ValueError:
        return f
    f.heat_mesh, f.distances, f.gum_height = heat_map(reg, f.entry, f.matrix)
    return f


def _scatter(area: np.ndarray, up, spacing: float = 5.0, limit: int = 12) -> list:
    """Pontos espalhados pela área, dos mais altos para os mais baixos."""
    pts = area[np.argsort(-(area @ up))]
    out: list = []
    while len(pts) and len(out) < limit:
        out.append(pts[0].copy())
        pts = pts[np.linalg.norm(pts - pts[0], axis=1) > spacing]
    return out


def _highest(v: np.ndarray, point, up) -> Site | None:
    rel = v - point
    along = rel @ up
    near = np.linalg.norm(rel - np.outer(along, up), axis=1) < 3.5
    if near.sum() < 30:
        return None
    i = np.nonzero(near)[0][np.argmax(along[near])]
    return Site(v[i].copy(), np.asarray(up, float).copy(), 0.0)


def _same_system(groups: list, known=()) -> list:
    """Barras de sistemas diferentes costumam ter a mesma malha: o escaneamento não as separa e o ruído escolheria
    um sistema para cada implante. Entre as que empatam, todas ficam com o sistema (pasta) que serve à arcada toda;
    `known`: modelos dos scanbodies já achados, que têm a preferência. groups: listas de encaixes por barra."""
    def tied(fits):
        b = fits[0]
        return [f for f in fits if f.rms <= b.rms + 0.005 and f.inliers >= b.inliers - 0.06]

    def folder(e):
        return str(Path(e.path).parent) if e.path else ""

    ties = [tied(g) for g in groups]
    prefer = {folder(e) for e in known}
    votes: dict = {}
    for k, tf in enumerate(ties):
        for f in tf:
            row = votes.setdefault(folder(f.entry), {})
            row[k] = min(row.get(k, np.inf), f.score)
    if not votes:
        return groups
    best = min(votes, key=lambda d: (d not in prefer, -len(votes[d]), sum(votes[d].values())))
    out = []
    for g, tf in zip(groups, ties):
        own = [f for f in tf if folder(f.entry) == best]
        if own:
            pick = min(own, key=lambda f: f.score)
            g = [pick] + [f for f in g if f is not pick]
        out.append(g)
    return out


def _find_bar(scan, entries, points, up, index, area=None, full=None, known=()) -> Found | None:
    """Barra de escaneamento (scanbody largo) que passa pelos pontos indicados: tem busca própria."""
    from . import wide
    bars = [e for e in entries if wide.is_wide(e)]
    if not bars:
        return None
    best = None
    for site, fits in wide.identify_wide(scan, bars, up, points=points, told=True, full=full):
        fit = fits[0]
        surf = cKDTree(fit.entry.mesh.sample(6000, seed=6) @ fit.matrix[:3, :3].T + fit.matrix[:3, 3])
        if area is None:  # tem de passar pelo clique
            touch = float(surf.query(np.asarray(points))[0].min() < 1.5)
        else:  # e, na área, a peça tem de explicar parte do que foi pintado
            touch = float((surf.query(area)[0] < 0.5).mean())
        if touch < 0.15:
            continue
        note = fit.score - touch
        if best is None or note < best[0]:
            best = (note, site, fits)
    if best is None:
        return None
    _, site, fits = best
    fits = _same_system([fits], [e for e in known or () if wide.is_wide(e)])[0]
    try:
        reg = _wide_region(scan, site, fits[0])
    except ValueError:
        return None
    return _build_found(site, reg, fits, _unique(bars), list(entries), index, tie_fits=[])


def _find_thin(scan, entries, sites, known, index, area=None) -> Found | None:
    """Scanbody comum nas pontas indicadas: fica a de melhor encaixe."""
    from . import wide
    uniq = [e for e in _unique(entries) if not wide.is_wide(e)]
    known = [e for e in (known or []) if not wide.is_wide(e)]
    if not uniq:
        return None
    best = None
    for site in sites:
        r = _match_site(scan, site, uniq, known)
        if r is not None and (best is None or r[1][0].score < best[2][0].score):
            best = (site, *r)
            if r[1][0].accepted and r[1][0].rms <= POOR_RMS:
                break
    if best is None:
        return None
    site, reg, ok = best
    return _build_found(site, reg, ok, uniq, list(entries), index)


def _match_site(scan, site, uniq, known):
    """Compara a ponta com a biblioteca. Devolve (região, encaixes do melhor para o pior) ou None."""
    estimate_axis(scan, site)
    try:
        reg = _Region(scan, site)
    except ValueError:
        return None
    by_size: dict = {}
    for e in uniq:
        by_size.setdefault((round(e.radius, 1), round(e.height)), e)
    sample = [by_size[k] for k in sorted(by_size)]  # em ordem de raio e altura: a amostra cobre todos os tamanhos
    sample = _spread(sample, DIVERSE)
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
    return reg, ok


def refit(scan: trimesh.Trimesh, found: Found, entry: ScanbodyEntry, entries: list) -> Found:
    """Reajusta SÓ este ponto com o modelo escolhido à mão (os demais ficam onde estão). Parte da pose atual,
    com os topos alinhados, e varre o giro ao redor do eixo; refaz o encaixe e o mapa de calor."""
    site = found.site
    from . import wide
    if wide.is_wide(entry) or wide.is_wide(found.entry):
        f = wide.refit_wide(scan, entry, found.fit.matrix)
        if not np.isfinite(f.rms):
            raise ValueError("no fit")
        reg = _wide_region(scan, site, f)
        return _build_found(site, reg, [f], _unique(entries), list(entries), found.index, tie_fits=[])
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


def _spread(items: list, n: int) -> list:
    """`n` itens espalhados de ponta a ponta da lista (que vem em ordem de tamanho)."""
    if len(items) <= n:
        return list(items)
    return [items[i] for i in np.unique(np.linspace(0, len(items) - 1, n).round().astype(int))]


def _chunked(fn, items, size: int = 48) -> list:
    """Lotes de até `size` scanbodies (cada lote é um ICP grande)."""
    items = list(items)
    parts = [items[i:i + size] for i in range(0, len(items), size)]
    if len(parts) <= 1:
        return fn(items) if items else []
    if len(parts) >= 4 and not getattr(_LOCAL, "single", False):  # lotes em paralelo (cada um libera o GIL)
        return [f for part in _pmap(fn, parts) if part for f in part]
    return [f for p in parts for f in fn(p)]


def _identify_site(scan, site, entries, sample, pre, known=(), deep=False):
    """Identifica um candidato. Devolve (top, coarse) ou None. Independe dos outros: roda em paralelo."""
    estimate_axis(scan, site)
    try:
        reg = _Region(scan, site)
    except ValueError:
        return None
    hint = "none"
    quick_many = lambda es: _fit_many(reg, es, coarse=True, quick=True, hint=hint)  # noqa: E731
    # triagem: em pé e, se a face do topo parece inclinada, também pelo eixo dela (scanbody inclinado)
    if max(f.inliers for f in _fit_many(reg, pre, coarse=True, quick=True,
                                        hint="none" if site.axis is None else "both")) < QUICK_DROP:
        return None
    first = list({str(e.path): e for e in [*known, *sample]}.values())
    quick = sorted(quick_many(first), key=lambda f: f.rough)
    if site.axis is not None and quick[0].inliers < QUICK_SURE:
        tilted = _fit_many(reg, first, coarse=True, quick=True, hint="only")
        quick = sorted([min(a, b, key=lambda f: f.rough) for a, b in
                        zip(sorted(quick, key=lambda f: str(f.entry.path)),
                            sorted(tilted, key=lambda f: str(f.entry.path)))], key=lambda f: f.rough)
        hint = "both"
    drop = EXTRA_DROP if site.extra and not deep else QUICK_DROP
    done = {str(e.path) for e in first}
    if NEAR_TRY <= quick[0].inliers < drop:
        # no limite: a amostra pode só não ter um parecido (formato raro). Antes de desistir, os de tamanho vizinho
        refs = [f.entry for f in quick[:4]]
        near = [e for e in entries if str(e.path) not in done and
                any(abs(e.radius - r.radius) <= NEAR_R and abs(e.height - r.height) <= NEAR_H for r in refs)]
        if near:
            quick = sorted(quick + _chunked(quick_many, near), key=lambda f: f.rough)
            done |= {str(e.path) for e in near}
    if quick[0].inliers < drop:
        return None
    if len(entries) > len(first) and quick[0].inliers < QUICK_SURE:
        rest = [e for e in entries if str(e.path) not in done]
        quick = sorted(quick + _chunked(quick_many, rest), key=lambda f: f.rough)
        if quick[0].inliers < QUICK_MIN_INLIERS:
            return None
    else:
        # a amostra só acha "um parecido"; o certo costuma ser um vizinho de tamanho que ficou fora dela:
        # testa todos os de raio e altura parecidos com os melhores da amostra
        refs = [f.entry for f in quick[:4]]
        near = [e for e in entries if str(e.path) not in done and
                any(abs(e.radius - r.radius) <= NEAR_R and abs(e.height - r.height) <= NEAR_H for r in refs)]
        if near:
            quick = sorted(quick + _chunked(quick_many, near), key=lambda f: f.rough)
    shortlist = [f.entry for f in quick[:SHORTLIST]]
    coarse = sorted(_fit_many(reg, shortlist, coarse=True, quick=False), key=lambda f: f.rough)
    top = _pmap(lambda f: _fit_entry(reg, f.entry, coarse=False, start=f.matrix),
                [f for f in coarse[:8] if np.isfinite(f.rms)])
    top.sort(key=lambda f: f.score)
    # a triagem teve certeza de que é um scanbody, mas o melhor encaixe ficou ruim: o modelo certo ficou fora da
    # lista curta. Olha a biblioteca toda (os que ainda não foram testados) e refaz com a nova lista curta
    if deep and len(entries) > len(quick):
        seen_q = {str(f.entry.path) for f in quick}
        rest = [e for e in entries if str(e.path) not in seen_q]
        quick2 = sorted(quick + _chunked(quick_many, rest), key=lambda f: f.rough)
        tried = {str(f.entry.path) for f in coarse}
        short2 = [f.entry for f in quick2[:SHORTLIST] if str(f.entry.path) not in tried]
        if short2:
            c2 = sorted(_fit_many(reg, short2, coarse=True, quick=False), key=lambda f: f.rough)
            coarse = sorted(coarse + c2, key=lambda f: f.rough)
            t2 = _pmap(lambda f: _fit_entry(reg, f.entry, coarse=False, start=f.matrix),
                       [f for f in c2[:8] if np.isfinite(f.rms)])
            top = sorted(top + t2, key=lambda f: f.score)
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
    # o primeiro candidato sozinho (com todos os núcleos): o modelo dele costuma repetir nos outros implantes
    # e encurta a busca deles; os demais em paralelo, um por núcleo
    known: dict = {}
    out: list = [None] * n
    first_ok = 0
    for i, site in enumerate(sites):
        say(f"loading.compare|{i + 1}|{n}|{len(entries)}")
        r = _identify_site(scan, site, entries, sample, pre, [])
        first_ok = i + 1
        if r is not None:
            out[i] = (site, r[0], r[1])
            known.update({str(f.entry.path): f.entry for f in r[0]})
            break
    rest = list(range(first_ok, n))
    if rest:
        from concurrent.futures import ThreadPoolExecutor
        kn = list(known.values())
        done = [first_ok]

        def one(i):
            _LOCAL.single = True
            try:
                return i, _identify_site(scan, sites[i], entries, sample, pre, kn)
            finally:
                _LOCAL.single = False

        def run(idx):
            with ThreadPoolExecutor(max(1, _WORKERS)) as ex:
                for i, r in ex.map(one, idx):
                    done[0] += 1
                    say(f"loading.compare|{min(done[0], n)}|{n}|{len(entries)}")
                    if r is not None:
                        out[i] = (sites[i], r[0], r[1])
        run([i for i in rest if not sites[i].extra])
        # as pontas extras depois: a que cai em cima de um scanbody já achado é um pedaço dele (não procura de novo)
        extra = [i for i in rest if sites[i].extra]
        if extra:
            placed = [o[1][0] for o in out if o is not None]
            if placed:
                from scipy.spatial import cKDTree as _KD
                surf = _KD(np.vstack([f.entry.samples()[0][::4] @ f.matrix[:3, :3].T + f.matrix[:3, 3]
                                      for f in placed]))
                extra = [i for i in extra if surf.query(sites[i].top)[0] > 0.8]
            done[0] += len([i for i in rest if sites[i].extra]) - len(extra)
            run(extra)
    # encaixe bem pior que o dos outros pontos da mesma arcada (o ruído do escaneamento é parecido em todos): o
    # modelo certo ficou fora da lista curta. Esses pontos olham a biblioteca toda
    rms = [o[1][0].rms for o in out if o is not None]
    if rms:
        poor = max(POOR_RMS, 1.8 * float(np.median(rms)))
        redo = [i for i, o in enumerate(out) if o is not None and o[1][0].rms > poor]

        def deep(i):
            _LOCAL.single = len(redo) > 1
            try:
                return i, _identify_site(scan, sites[i], entries, sample, pre, list(known.values()), deep=True)
            finally:
                _LOCAL.single = False
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max(1, min(_WORKERS, len(redo) or 1))) as ex:
            for i, r in ex.map(deep, redo):
                if r is not None and r[0][0].score < out[i][1][0].score:
                    out[i] = (sites[i], r[0], r[1])
    for o in out:
        if o is not None:
            yield o


def identify(scan: trimesh.Trimesh, entries: list[ScanbodyEntry], progress: Progress | None = None,
             max_sites: int = 10, points=None) -> list[Found]:
    """Acha e identifica os scanbodies da arcada. Lista vazia se nenhum encaixa em nenhum da biblioteca.
    Com `points` (um clique do usuário em cima de cada scanbody), só olha esses lugares: mais rápido e sem
    achados falsos; um ponto onde nada encaixa fica de fora."""
    if points is not None:
        points = [np.asarray(p, float) for p in points]
        if not points:
            return []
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
    # barras de escaneamento (scanbodies largos, ex.: Axisbody) têm busca própria
    from . import wide
    wide_entries = [e for e in entries if wide.is_wide(e)]
    entries = [e for e in entries if not wide.is_wide(e)]
    wide_found = []
    if wide_entries:
        up_w = estimate_up(scan)
        bars_found = wide.identify_wide(scan, wide_entries, up_w, progress, points=points)
        for (site, _), fits in zip(bars_found, _same_system([f for _, f in bars_found])):
            if points is not None:  # a barra tem de passar por um dos cliques
                f0 = fits[0]
                bar = np.asarray(f0.entry.mesh.vertices) @ f0.matrix[:3, :3].T + f0.matrix[:3, 3]
                if min(float(np.min(np.linalg.norm(bar - p, axis=1))) for p in points) > 2.5:
                    continue
            try:
                reg = _wide_region(scan, site, fits[0])
            except ValueError:
                continue
            wide_found.append(_build_found(site, reg, fits, wide_entries, all_entries, 0, tie_fits=[]))
    if points is not None and wide_found:  # cliques já resolvidos por uma barra não procuram mais nada
        from scipy.spatial import cKDTree as _T
        bars = _T(np.vstack([w.fit.entry.mesh.vertices @ w.fit.matrix[:3, :3].T + w.fit.matrix[:3, 3]
                             for w in wide_found]))
        points = [p for p in points if bars.query(p)[0] > 2.5]
    if not entries or (points is not None and not points):
        return _number(wide_found)
    # amostra de tamanhos diferentes para a triagem dos candidatos
    by_size: dict = {}
    for e in entries:
        by_size.setdefault((round(e.radius, 1), round(e.height)), e)
    sample = [by_size[k] for k in sorted(by_size)]  # em ordem de raio e altura: a amostra cobre todos os tamanhos
    sample = _spread(sample, DIVERSE)
    pre = _spread(sample, PRESCREEN)
    up0 = estimate_up(scan)
    bar_tree = None
    if wide_found:  # pontas em cima de uma barra já achada são pedaços dela: nem entram na busca
        bar_tree = cKDTree(np.vstack([w.fit.entry.mesh.vertices @ w.fit.matrix[:3, :3].T + w.fit.matrix[:3, 3]
                                      for w in wide_found]))
    pending: list = []
    for up in (up0, -up0):
        say("loading.search")
        sites = find_sites(scan, up, max_sites=max_sites) if points is None else _sites_at(scan, up, points)
        if bar_tree is not None:
            sites = [st for st in sites if bar_tree.query(st.top)[0] > 1.5]
        for site, top, coarse in _run_sites(scan, sites, entries, sample, pre, say):
            if any(np.linalg.norm(top[0].matrix[:3, 3] - p[2][0].matrix[:3, 3]) < 3.0 for p in pending):
                continue
            pending.append((site, _Region(scan, site), top, coarse))
        if pending or wide_found:  # com barras achadas, o "para cima" já está confirmado: não procura do avesso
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
    if wide_found:  # um "scanbody comum" achado em cima de uma barra é um pedaço dela
        from scipy.spatial import cKDTree as _T
        bars = _T(np.vstack([w.fit.entry.mesh.vertices @ w.fit.matrix[:3, :3].T + w.fit.matrix[:3, 3]
                             for w in wide_found]))
        results = [r for r in results if bars.query(r.site.top)[0] > 1.5] + wide_found
    return _number(results)


def _sites_at(scan, up, points) -> list:
    """Um candidato por clique: a ponta de scanbody achada mais perto dele ou, sem ponta clara, o ponto mais
    alto logo em volta do clique."""
    found = find_sites(scan, up, max_sites=60, min_height=1.2)
    v = np.asarray(scan.vertices, float)
    out = []
    for p in points:
        near = [s for s in found if np.linalg.norm(s.top - p) < 7.0]
        if near:
            site = min(near, key=lambda s: np.linalg.norm(s.top - p))
        else:
            rel = v - p
            along = rel @ up
            ring = np.linalg.norm(rel - np.outer(along, up), axis=1) < 3.5
            if ring.sum() < 30:
                continue
            i = np.nonzero(ring)[0][np.argmax(along[ring])]
            site = Site(v[i].copy(), np.asarray(up, float).copy(), 0.0)
        if all(np.linalg.norm(site.top - o.top) > 2.0 for o in out):
            out.append(site)
    return out


def _number(results: list) -> list:
    """Numera da esquerda para a direita no eixo maior da arcada."""
    if len(results) > 1:
        pos = np.array([r.fit.matrix[:3, 3] for r in results])
        _, _, vt = np.linalg.svd(pos - pos.mean(0), full_matrices=False)
        order = np.argsort(pos @ vt[0])
        results = [results[i] for i in order]
        for k, r in enumerate(results):
            r.index = k
    return results

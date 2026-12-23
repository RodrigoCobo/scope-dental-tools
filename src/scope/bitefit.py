"""Encaixe automático da mordida (algoritmo próprio do Scope), sem pintura e sem confiar na posição dos arquivos.

Serve para arcada inteira, hemiarcada, uma de cada e arcada com scanbodies. Etapas:

1. **Oclusal de cada arcada** (`occlusion.occlusal_axis`/`occlusal_mask`), sem os scanbodies, e uma amostra de pontos
   espalhada por igual na superfície.
2. **Campo de distância** de cada arcada num volume de voxels (`_Field`): consultar um ponto é só ler 8 voxels, então
   milhares de poses por segundo.
3. **Partidas**: visto de cima, o contorno oclusal de uma arcada é casado com o da outra em todos os giros e
   deslocamentos (correlação por FFT). As melhores posições diferentes seguem.
4. **Descida 3D** em lote: todas as partidas descem juntas (Levenberg-Marquardt em 6 graus de liberdade) numa energia
   em que encostar é bom, atravessar é caro e o que está longe não conta; o alcance diminui a cada fase e só as
   melhores passam à fase seguinte.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .distance import _WORKERS
from .heightmap import plane_basis

VOXEL = 0.35  # mm
REACH = 3.0  # mm: até onde o campo sabe a distância
FAR = 1.0e3


@dataclass
class Fit:
    """Resultado do encaixe. Tem os campos de `occlusion.AlignmentResult` mais as outras posições possíveis."""
    matrix: np.ndarray  # 4x4 a aplicar na inferior (a superior fica parada)
    options: list  # todas as posições boas, a escolhida primeiro
    sure: str  # "yes": uma posição só se destaca; "check": há outra quase tão boa, ou se apoia em pouca coisa
    gap: float  # quanto a melhor posição ganha da segunda
    translation_mm: float
    rotation_deg: float
    max_penetration: float
    evaluations: int = 0
    message: str = ""
    mode: str = "auto"
    scanbodies: int = 0
    support_area: float | None = None
    axis: np.ndarray | None = None  # direção em que a inferior fecha
    outside: float = 0.0  # mm: quanto a oclusal da inferior fica por fora da superior (o normal é por dentro: < 0)
    arches: dict = field(default_factory=dict)  # as duas `Arch`


def _edge_radius(mesh) -> np.ndarray:
    """Comprimento médio das arestas de cada vértice."""
    v, e = np.asarray(mesh.vertices, float), np.asarray(mesh.edges_unique)
    length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    s = np.bincount(e.ravel(), np.repeat(length, 2), len(v))
    return s / np.maximum(1, np.bincount(e.ravel(), minlength=len(v)))


def _border(mesh) -> np.ndarray:
    e = np.sort(np.asarray(mesh.edges), axis=1)
    key = e[:, 0].astype(np.int64) * len(mesh.vertices) + e[:, 1]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    out = np.zeros(len(mesh.vertices), bool)
    out[e[first[count == 1]].ravel()] = True
    return out


class _Surface:
    """Distância com sinal pelo plano do vértice mais próximo (erro de centésimos numa malha de escaneamento)."""

    def __init__(self, mesh):
        self.v = np.asarray(mesh.vertices, float)
        self.n = np.asarray(mesh.vertex_normals, float)
        self.edge = _edge_radius(mesh)
        self.border = _border(mesh)
        self.tree = cKDTree(self.v)

    def signed(self, q, i, dist):
        """Distância de cada ponto `q` ao plano do vértice `i`, que está a `dist` dele."""
        plane = np.einsum("ij,ij->i", q - self.v[i], self.n[i])
        side = np.sqrt(np.maximum(0.0, dist ** 2 - plane ** 2))
        # perto do vértice vale o plano dele; a parte de lado além de uma aresta é distância de verdade
        mag = np.hypot(plane, np.maximum(0.0, side - self.edge[i]))
        s = np.where(plane < 0, -mag, mag)
        gone = self.border[i] & (s < 0)  # atrás da borda do escaneamento o "dentro" não existe
        s[gone] = dist[gone] + 1.0
        return s

    def value(self, q: np.ndarray):
        """(distância, normal)"""
        dist, i = self.tree.query(q, workers=_WORKERS)
        return self.signed(q, i, dist), self.n[i]


class _Field:
    """Distância com sinal (d > 0: folga) num volume em volta da oclusal; fora dele, `REACH`."""

    def __init__(self, surface: _Surface, points: np.ndarray, voxel: float = VOXEL):
        self.h = voxel
        self.lo = points.min(0) - REACH - voxel
        self.shape = np.ceil((points.max(0) + REACH + voxel - self.lo) / voxel).astype(int) + 1
        grid = np.stack(np.meshgrid(*[np.arange(s) for s in self.shape], indexing="ij"), -1).reshape(-1, 3)
        q = self.lo + grid * voxel
        dist, idx = self._nearest(surface, q)
        out = np.full(len(q), REACH, np.float32)
        ok = np.nonzero(dist < REACH)[0]
        out[ok] = np.clip(surface.signed(q[ok], idx[ok], dist[ok]), -REACH, REACH)
        self.grid = out
        self._stride = np.array([self.shape[1] * self.shape[2], self.shape[2], 1])
        c = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1).reshape(-1, 3)
        self._corner = c @ self._stride

    def _nearest(self, surface: _Surface, q: np.ndarray):
        """(distância, vértice) mais próximo de cada nó. Longe da malha basta o vértice do voxel ocupado mais próximo
        (transformada de distância, rápida); perto, a busca exata."""
        from scipy.ndimage import distance_transform_edt
        v = surface.v
        box = np.nonzero(((v > self.lo - REACH) & (v < self.lo + self.shape * self.h + REACH)).all(1))[0]
        ij = np.round((v[box] - self.lo) / self.h).astype(int)
        ok = ((ij >= 0) & (ij < self.shape)).all(1)
        rep = np.full(self.shape, -1, np.int64)
        rep[tuple(ij[ok].T)] = box[ok]
        far, at = distance_transform_edt(rep < 0, return_indices=True)
        idx = rep[tuple(at)].ravel()
        dist = np.linalg.norm(q - v[idx], axis=1)
        near = np.nonzero(far.ravel() * self.h < 1.0)[0]
        dist[near], idx[near] = surface.tree.query(q[near], workers=_WORKERS)
        return dist, idx

    def value(self, p: np.ndarray, grad: bool = True):
        """(distância, gradiente) por interpolação trilinear; `p` com forma (..., 3)."""
        x = (p - self.lo) / self.h
        i = np.floor(x).astype(np.int64)
        a, b, c = i[..., 0], i[..., 1], i[..., 2]
        n = self.shape
        inside = (a >= 0) & (b >= 0) & (c >= 0) & (a < n[0] - 1) & (b < n[1] - 1) & (c < n[2] - 1)
        at = np.where(inside, a * self._stride[0] + b * self._stride[1] + c, 0)
        f = x - i
        fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
        g = [np.take(self.grid, at + k) for k in self._corner]  # cantos em ordem x, y, z
        dx = [g[k + 4] - g[k] for k in range(4)]
        m = [g[k] + dx[k] * fx for k in range(4)]  # (y, z): 00 01 10 11
        y0, y1 = m[2] - m[0], m[3] - m[1]
        r0, r1 = m[0] + y0 * fy, m[1] + y1 * fy
        gz = r1 - r0
        d = np.where(inside, r0 + gz * fz, REACH)
        if not grad:
            return d, None
        q0, q1 = dx[0] + (dx[2] - dx[0]) * fy, dx[1] + (dx[3] - dx[1]) * fy
        k = inside / self.h
        return d, np.stack([(q0 + (q1 - q0) * fz) * k, (y0 + (y1 - y0) * fz) * k, gz * k], -1)


def _spread(mesh, mask: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """`n` pontos da área `mask` espalhados por igual (um por célula de uma grade 3D)."""
    p = np.asarray(mesh.vertices, float)[mask]
    p = p[np.random.default_rng(seed).permutation(len(p))]
    lo, hi = 0.1, 4.0
    best = p
    for _ in range(12):
        cell = np.sqrt(lo * hi)
        _, first = np.unique(np.floor(p / cell).astype(np.int64), axis=0, return_index=True)
        if len(first) > n:
            lo = cell
        else:
            hi = cell
        best = p[np.sort(first)]
        if abs(len(first) - n) < 0.05 * n:
            break
    return best


BARE = 7.5  # mm dos scanbodies acima do resto da arcada a partir dos quais ela não tem dentes


class Arch:
    """Uma arcada pronta para o encaixe."""

    def __init__(self, mesh: trimesh.Trimesh, mask: np.ndarray | None = None, strip: bool = True, points: int = 1600):
        """`mask`: vértices a usar (os pintados); sem ela, a oclusal é achada sozinha."""
        from .occlusion import occlusal_axis, occlusal_mask
        self.full = mesh
        self.scanbodies = 0
        self.center, self.up = occlusal_axis(mesh)
        self.keep = np.arange(len(mesh.vertices))  # vértices da malha original que ficaram
        if strip:
            from .scanbody_strip import strip_index
            mesh, self.scanbodies, self.keep = strip_index(mesh, self.up)
            if self.scanbodies:
                self.center, self.up = occlusal_axis(mesh)
                if mask is not None:
                    mask = mask[self.keep]
        self.mesh = mesh
        self.mask = occlusal_mask(mesh, (self.center, self.up)) if mask is None else mask
        self.toothless = bool(self.scanbodies) and self._bare()
        self.points = _spread(mesh, self.mask, points)
        self.mid = self.points.mean(0)
        self.out, self.bend = self._outward()
        self.surface = _Surface(mesh)
        self.field = _Field(self.surface, self.points)


    def _bare(self) -> bool:
        """Sem dentes, só scanbodies: as pontas deles passam muito acima do que sobrou. Medido em casos reais e
        simulados: com dentes até 6,7 mm; sem dentes de 8,2 mm para cima."""
        off = np.ones(len(self.full.vertices), bool)
        off[self.keep] = False
        tips = (np.asarray(self.full.vertices)[off] - self.center) @ self.up
        rest = (np.asarray(self.mesh.vertices)[self.mask] - self.center) @ self.up
        return bool(len(tips) and len(rest) and np.quantile(tips, 0.99) - np.quantile(rest, 0.95) > BARE)

    def _outward(self):
        """(direção para fora do arco em cada ponto, quanto o arco curva em rad). O lado de fora (vestibular) é o que
        se afasta do centro do círculo ajustado aos pontos, na arcada inteira e na hemiarcada."""
        e1, e2 = plane_basis(self.up)
        p = np.c_[(self.points - self.mid) @ e1, (self.points - self.mid) @ e2]
        sol = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
        d = p - sol[:2]
        n = np.linalg.norm(d, axis=1)
        o = d / np.maximum(n, 1e-9)[:, None]
        m = o.mean(0)
        ang = np.abs(np.arctan2(o[:, 0] * m[1] - o[:, 1] * m[0], o @ m))
        return o[:, :1] * e1 + o[:, 1:] * e2, float(2 * np.quantile(ang, 0.95))


BEND_MIN = np.radians(35)  # arco mais reto que isto não diz qual é o lado de fora


def _facing(up: Arch, lo: Arch, M: np.ndarray, n: int = 150) -> np.ndarray:
    """Quanto o lado de fora de uma arcada concorda com o da outra em cada pose, onde elas se cobrem (cosseno médio;
    1 = igual, -1 = vestibular com lingual). Arco reto demais: 1 (não opina)."""
    if min(up.bend, lo.bend) < BEND_MIN:
        return np.ones(len(M))
    e1, e2 = plane_basis(up.up)
    base = np.c_[e1, e2]
    tree = cKDTree(up.points @ base)
    step = max(1, len(lo.points) // n)
    p, o = lo.points[::step], lo.out[::step]
    q = p @ M[:, :3, :3].transpose(0, 2, 1) + M[:, None, :3, 3]
    v = o @ M[:, :3, :3].transpose(0, 2, 1)
    dist, idx = tree.query(q @ base, distance_upper_bound=8.0)
    ok = np.isfinite(dist)
    dots = (v * up.out[np.where(ok, idx, 0)]).sum(-1)
    return np.where(ok.any(1), (dots * ok).sum(1) / np.maximum(1, ok.sum(1)), -1.0)


# ---------- partidas: contorno oclusal visto de cima ----------
CELL = 1.0  # mm
CAP = 4.0  # mm


def _starts(up: Arch, lo: Arch, keep: int) -> np.ndarray:
    """As `keep` melhores poses (K, 4, 4) pelo contorno oclusal, em todos os giros e deslocamentos."""
    from scipy.ndimage import distance_transform_edt, maximum_filter
    k = -up.up
    e1, e2 = plane_basis(k)
    r0 = Rotation.align_vectors([k], [lo.up])[0].as_matrix()
    U = np.c_[(up.points - up.mid) @ e1, (up.points - up.mid) @ e2]
    L3 = (lo.points - lo.mid) @ r0.T
    L = np.c_[L3 @ e1, L3 @ e2]
    size = int(np.ceil((np.linalg.norm(U, axis=1).max() + np.linalg.norm(L, axis=1).max() + CAP) * 2 / CELL))
    size += size % 2
    half = size // 2

    def maps(P):
        ij = np.round(P / CELL).astype(int) + half
        img = np.zeros((size, size))
        np.add.at(img, (ij[:, 0], ij[:, 1]), 1.0 / len(P))
        near = 1.0 - np.minimum(distance_transform_edt(img == 0) * CELL, CAP) / CAP
        return np.fft.rfft2(img), np.fft.rfft2(near)

    fu, nu = maps(U)
    found = []
    for deg in range(0, 360, 5):
        a = np.radians(deg)
        c, s = np.cos(a), np.sin(a)
        fl, nl = maps(L @ np.array([[c, s], [-s, c]]))
        # nota(t) = quanto dos pontos de cada arcada, deslocados de t, cai perto dos da outra
        sc = np.fft.irfft2(nu * np.conj(fl) + fu * np.conj(nl), (size, size))
        top = (sc == maximum_filter(sc, 5, mode="wrap")) & (sc > 0.35 * 2)
        for i, j in zip(*np.nonzero(top)):
            found.append((sc[i, j], a, (i + half) % size - half, (j + half) % size - half))
    found.sort(key=lambda f: -f[0])
    M = np.empty((min(len(found), 1500), 4, 4))
    for n, (_, a, i, j) in enumerate(found[: len(M)]):
        r = Rotation.from_rotvec(a * k).as_matrix() @ r0
        M[n] = np.eye(4)
        M[n, :3, :3] = r
        M[n, :3, 3] = up.mid + CELL * (i * e1 + j * e2) - r @ lo.mid
    good = _facing(up, lo, M) > 0.5
    if good.any():
        found, M = [f for f, g in zip(found, good) if g], M[good]
    picked = []
    for n, f in enumerate(found[: len(M)]):
        if all(abs((f[1] - g[1] + np.pi) % (2 * np.pi) - np.pi) > np.radians(9)
               or np.hypot(f[2] - g[2], f[3] - g[3]) * CELL > 4 for g in (found[m] for m in picked)):
            picked.append(n)
            if len(picked) >= keep:
                break
    return M[picked]


# ---------- energia e descida ----------
class _Energy:
    """Os pontos de cada arcada medidos no campo da outra, para um lote de poses."""

    def __init__(self, up: Arch, lo: Arch, n: int, seed: int = 0):
        rng = np.random.default_rng(seed)

        def some(p):
            return p if len(p) <= n else p[np.sort(rng.choice(len(p), n, replace=False))]

        self.up, self.lo = up, lo
        self.pu, self.pl = some(up.points), some(lo.points)

    def terms(self, M: np.ndarray, grad: bool = True):
        """(d, n, x): distância, normal no espaço e ponto; os da inferior primeiro, os da superior depois."""
        R, t = M[:, :3, :3], M[:, :3, 3]
        x1 = self.pl @ R.transpose(0, 2, 1) + t[:, None]
        y = (self.pu[None] - t[:, None]) @ R
        d1, g1 = self.up.field.value(x1, grad)
        d2, g2 = self.lo.field.value(y, grad)
        d = np.concatenate([d1, d2], 1)
        if not grad:
            return d, None, None
        g2 = -(g2 @ R.transpose(0, 2, 1))  # mover a inferior é mover o ponto da superior ao contrário
        x2 = np.broadcast_to(self.pu, (len(M),) + self.pu.shape)
        return d, np.concatenate([g1, g2], 1), np.concatenate([x1, x2], 1)


def _rho(d: np.ndarray, sigma: float, soft: float, target: float, cap: float):
    """(energia, peso) de cada ponto. Folga: 1 − exp(−r²/2σ²), longe não puxa. Penetração além do alvo: quadrática,
    com teto `cap` (o que atravessa de vez pesa muito, mas não puxa a mordida para um lado)."""
    r = d + target
    e = np.exp(-0.5 * (r / sigma) ** 2)
    pos = r >= 0
    q = 0.5 * (r / soft) ** 2
    c = np.exp(-q / cap)
    return np.where(pos, 1.0 - e, cap * (1.0 - c)), np.where(pos, e / sigma ** 2, c / soft ** 2), r


def _parallel(fn, M: np.ndarray, least: int = 6):
    """`fn(lote)` em vários núcleos; as saídas são juntadas."""
    parts = np.array_split(M, max(1, min(_WORKERS, len(M) // least)))
    if len(parts) == 1:
        return fn(M)
    out = list(_pool().map(fn, parts))
    return tuple(np.concatenate(o) for o in zip(*out))


_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(_WORKERS, thread_name_prefix="mordida")
    return _POOL


def _descend(en: _Energy, M: np.ndarray, sigma: float, soft: float, target: float = 0.05, cap: float = 12.0,
             iters: int = 25):
    """Levenberg-Marquardt em lote. Devolve (energia média por ponto, poses)."""
    return _parallel(lambda m: _descend_part(en, m, sigma, soft, target, cap, iters), M)


def _descend_part(en, M, sigma, soft, target, cap, iters):
    M = M.copy()
    pivot = en.up.mid
    lam = np.full(len(M), 1e-2)

    def look(M):
        """(energia, H, g) de cada pose."""
        d, n, x = en.terms(M)
        e, w, r = _rho(d, sigma, soft, target, cap)
        J = np.concatenate([np.cross(x - pivot, n) / 20.0, n], -1)  # giro em unidades de 1/20 rad ~ mm
        Jw = (J * w[..., None]).transpose(0, 2, 1)
        return e.mean(1), Jw @ J, (Jw @ r[..., None])[..., 0]

    E, H, g = look(M)
    alive = np.ones(len(M), bool)
    for _ in range(iters):
        a = np.nonzero(alive)[0]
        if not len(a):
            break
        tr = np.einsum("kii->k", H[a])[:, None, None] / 6 + 1e-9
        step = -np.linalg.solve(H[a] + np.eye(6) * (lam[a][:, None, None] * tr), g[a][..., None])[..., 0]
        size = np.abs(step).max(1)
        step *= np.minimum(1.0, max(0.3, 1.5 * sigma) / np.maximum(size, 1e-12))[:, None]
        dR = Rotation.from_rotvec(step[:, :3] / 20.0).as_matrix()
        N = M[a].copy()
        N[:, :3, :3] = dR @ M[a][:, :3, :3]
        N[:, :3, 3] = np.einsum("kij,kj->ki", dR, M[a][:, :3, 3] - pivot) + pivot + step[:, 3:]
        E2, H2, g2 = look(N)
        good = E2 < E[a]
        gain = E[a] - E2
        b = a[good]
        M[b], E[b], H[b], g[b] = N[good], E2[good], H2[good], g2[good]
        lam[b] *= 0.3
        lam[a[~good]] *= 5.0
        alive[a[good & (gain < 1e-5)]] = False
        alive[a[~good & (lam[a] > 1e3)]] = False
    return E, M


def _distinct(E, M, keep: int, at: np.ndarray, mm: float = 0.5):
    """As `keep` melhores poses que põem os pontos `at` em lugares diferentes."""
    out, seen = [], []
    for i in np.argsort(E):
        q = at @ M[i][:3, :3].T + M[i][:3, 3]
        if all(np.abs(q - s).max() > mm for s in seen):
            out.append(i); seen.append(q)
            if len(out) >= keep:
                break
    return E[out], M[out]


def _drop(en: _Energy, M: np.ndarray, axis: np.ndarray):
    """(nota, poses): cada pose na altura em que mais encosta sem atravessar (varredura do eixo de fechamento)."""
    return _parallel(lambda m: _drop_part(en, m, axis), M)


def _drop_part(en, M, axis):
    best, out = np.full(len(M), -np.inf), M.copy()
    for zs in (np.arange(-12.0, 12.1, 1.5), np.array([-0.75, 0.75]), np.array([-0.4, 0.4])):
        base = out.copy()
        for z in zs:
            N = base.copy()
            N[:, :3, 3] += axis * z
            d = en.terms(N, grad=False)[0]
            sc = np.exp(-0.5 * (np.maximum(d, 0) / 0.8) ** 2).mean(1) - 3.0 * np.clip(-d - 0.3, 0, 1.5).mean(1)
            up = sc > best
            best[up], out[up] = sc[up], N[up]
    return best, out


def _nudge(M: np.ndarray, pivot: np.ndarray, axis: np.ndarray, moves) -> np.ndarray:
    """Cada pose com cada mudança (giro em graus em volta do eixo de fechamento e das duas inclinações, mm no plano)."""
    e1, e2 = plane_basis(axis)
    out = []
    for yaw, ta, tb, x, y in moves:
        r = Rotation.from_rotvec(np.radians(yaw * axis + ta * e1 + tb * e2)).as_matrix()
        N = M.copy()
        N[:, :3, :3] = r @ M[:, :3, :3]
        N[:, :3, 3] = (M[:, :3, 3] - pivot) @ r.T + pivot + x * e1 + y * e2
        out.append(N)
    return np.concatenate(out)


KEEP = 300  # candidatos que descem
#        pontos, alcance da folga, dureza da penetração, passos, quantas seguem
STAGES = ((250, 0.7, 0.35, 14, 40), (500, 0.5, 0.25, 12, 14), (1000, 0.35, 0.15, 20, 6))
HOPS = ((300, 0.7, 0.35, 12, 24), (600, 0.45, 0.20, 12, 8), (1000, 0.35, 0.15, 20, 6))
LAST = (4000, 0.20, 0.08, 40, 5)
APART = 1.5  # mm: posições mais perto que isto uma da outra são a mesma mordida


def fit_arches(up: Arch, lo: Arch, extra=(), starts: int = 40, progress=lambda msg: None):
    """(energias, poses) das melhores posições, diferentes entre si, a melhor primeiro."""
    axis = -up.up
    span = lo.points[np.random.default_rng(1).choice(len(lo.points), 24, replace=False)]

    def go(M, stages, apart=0.5):
        for n, sigma, soft, iters, keep in stages:
            E, M = _descend(_Energy(up, lo, n), M, sigma, soft, iters=iters)
            E, M = _distinct(E, M, keep, span, apart)
        return E, M

    # contorno: a superior costuma ser mais larga que a inferior, então o casamento de cima erra alguns mm; cada
    # candidato entra com vizinhos em volta
    M = _starts(up, lo, starts)
    M = _nudge(M, up.mid, axis, [(a, 0, 0, x, y) for a in (-5, 0, 5) for x in (-2.5, 0, 2.5) for y in (-2.5, 0, 2.5)])
    sc, M = _drop(_Energy(up, lo, 120), M, axis)
    _, M = _distinct(-sc, M, KEEP, span, 1.5)
    if len(extra):
        M = np.concatenate([M, np.asarray(extra, float).reshape(-1, 4, 4)])
    progress("bite.step.candidates")
    E, M = go(M, STAGES)
    # em volta dos melhores: sai de um encaixe parecido (uma cúspide ao lado) para o certo
    rng = np.random.default_rng(3)
    for _ in range(3):
        old = E[0]
        moves = [(rng.normal(0, 4), rng.normal(0, 1.5), rng.normal(0, 1.5), rng.normal(0, 2), rng.normal(0, 2))
                 for _ in range(16)]
        _, N = _drop(_Energy(up, lo, 200), _nudge(M[:4], up.mid, axis, moves), axis)
        E2, N = go(N, HOPS)
        E, M = _distinct(np.concatenate([E, E2]), np.concatenate([M, N]), 8, span)
        if E[0] > old - 1e-4:
            break
    E, M = go(M, (LAST,), APART)
    good = _facing(up, lo, M) > 0.5
    return (E[good], M[good]) if good.any() else (E, M)


# ---------- a posição em que os arquivos vieram ----------
NEAR_TIE = 0.03  # diferença de energia em que a posição dos arquivos desempata
SURE_GAP = 0.03  # a melhor posição ganha da segunda por mais que isto: não há dúvida; abaixo, a outra é oferecida
NEAR_FILE = 4.0  # mm: "perto" da posição dos arquivos


SHAKY = 0.8  # mm que a mordida pode andar quando um quarto da arcada sai da conta


def _sway(up: Arch, lo: Arch, m: np.ndarray) -> float:
    """Quanto a mordida anda (mm, o pior caso) se um quarto da arcada não contar: a que depende de um trecho só não
    é segura."""
    n, sigma, soft, iters, _ = LAST
    c = lo.mid
    along = np.linalg.svd(lo.points - c, full_matrices=False)[2][0]
    tl = (lo.points - c) @ along
    tu = ((up.points - m[:3, 3]) @ m[:3, :3] - c) @ along
    cut = np.quantile(tl, [0.25, 0.5, 0.75])
    kl, ku = np.searchsorted(cut, tl), np.searchsorted(cut, tu)

    def without(i):
        en = _Energy(up, lo, n)
        en.pl, en.pu = lo.points[kl != i], up.points[ku != i]
        d = _descend_part(en, m[None], sigma, soft, 0.05, 12.0, iters)[1][0] - m
        return np.linalg.norm(lo.points @ d[:3, :3].T + d[:3, 3], axis=1).mean()
    return float(max(_pool().map(without, range(4))))


def _opposed(up: Arch, lo: Arch) -> bool:
    """Os arquivos já vieram uma arcada de frente para a outra, como na boca?"""
    if lo.up @ -up.up < np.cos(np.radians(25)):
        return False
    d = lo.mid - up.mid
    high = d @ up.up  # a inferior fica do lado para onde os dentes da superior apontam
    if not -4.0 < high < 14.0 or np.linalg.norm(d - high * up.up) > 25.0:
        return False
    return bool(_facing(up, lo, np.eye(4)[None])[0] > 0.7)


def fit_bite(upper: trimesh.Trimesh, lower: trimesh.Trimesh, masks: dict | None = None,
             penetration: float | None = None, progress=lambda msg: None) -> Fit:
    """Encaixa `lower` em `upper`. `masks` ({"upper", "lower"}: vértices): usa só essas áreas (as pintadas)."""
    masks = masks or {}
    penetration = PENETRATION if penetration is None else penetration
    progress("bite.step.prepare")
    up, lo = _pool().map(lambda a: Arch(*a), ((upper, masks.get("upper")), (lower, masks.get("lower"))))
    progress("bite.step.search")
    came = _opposed(up, lo)
    E, M = fit_arches(up, lo, [np.eye(4)] if came else (), progress=progress)
    n_sb = up.scanbodies + lo.scanbodies
    gap = float(E[1] - E[0]) if len(E) > 1 else 1.0
    sure = "yes" if gap > SURE_GAP else "check"
    if came and gap < NEAR_TIE:
        # duas ou mais posições quase iguais: a dos arquivos não manda, mas desempata
        moved = np.array([np.linalg.norm(lo.points @ (m[:3, :3] - np.eye(3)).T + m[:3, 3], axis=1).mean() for m in M])
        near = np.nonzero((moved < NEAR_FILE) & (E < E[0] + NEAR_TIE))[0]
        if len(near):
            k = near[0]
            order = [k] + [i for i in range(len(E)) if i != k]
            E, M = E[order], M[order]  # mas não torna o encaixe seguro
    progress("bite.step.final")
    M = M[E < E.min() + SURE_GAP][:4]  # as que valem a pena mostrar
    options = []
    for m in _pool().map(lambda m: seat(up, lo, m, penetration), M):
        # duas partidas que assentaram no mesmo lugar são uma opção só
        if all(np.linalg.norm(lo.points @ (m - o)[:3, :3].T + (m - o)[:3, 3], axis=1).mean() > 1.0 for o in options):
            options.append(m)
    if len(options) == 1 and sure == "check":
        sure = "yes"
    if sure == "yes" and (up.toothless or lo.toothless or _sway(up, lo, M[0]) > SHAKY):
        sure = "check"
    m = options[0]
    d = np.r_[up.surface.value(lo.points @ m[:3, :3].T + m[:3, 3])[0],
              lo.surface.value((up.points - m[:3, 3]) @ m[:3, :3])[0]]
    area = float(lo.mesh.area_faces[lo.mask[lo.mesh.faces].all(1)].sum())
    k = len(lo.points)
    support = float((np.abs(d[:k]) < 0.3).mean() * area)
    angle = float(np.degrees(np.arccos(np.clip((np.trace(m[:3, :3]) - 1) / 2, -1, 1))))
    went = float(np.linalg.norm(m[:3, :3] @ lo.mid + m[:3, 3] - lo.mid))
    return Fit(m, options, sure, gap, went, angle, float(max(0.0, -d.min())), scanbodies=n_sb, support_area=support,
               axis=-up.up, outside=_outside(up, lo, m), arches={"upper": up, "lower": lo})


def _outside(up: Arch, lo: Arch, m: np.ndarray) -> float:
    """Quanto, em média, a oclusal da inferior fica para fora da superior na pose `m` (mm). Na maioria das bocas a
    superior cobre a inferior: positivo sugere que os dois arquivos estão trocados."""
    e1, e2 = plane_basis(up.up)
    base = np.c_[e1, e2]
    q = lo.points @ m[:3, :3].T + m[:3, 3]
    d, i = cKDTree(up.points @ base).query(q @ base)
    ok = d < 6.0
    return float(((q[ok] - up.points[i[ok]]) * up.out[i[ok]]).sum(1).mean()) if ok.any() else 0.0


# ---------- fechamento final ----------
PENETRATION = 0.05  # mm: profundidade dos contatos no resultado
SKIP = 0.03  # fração das regiões de contato mais fundas que não seguram a altura (artefato, resto de scanbody)
CROSS = 0.6  # mm: região que atravessa mais que isto na altura certa não é contato


def seat(up: Arch, lo: Arch, M: np.ndarray, penetration: float = PENETRATION, points: int = 6000) -> np.ndarray:
    """Assentamento fino com a distância às malhas (não ao volume): a inferior se acomoda (6 graus de liberdade,
    poucos décimos) até os contatos se dividirem pela arcada, e a altura termina com a profundidade pedida."""
    en = _Energy(up, lo, 10 ** 9)
    en.pu, en.pl = _spread(up.mesh, up.mask, points), _spread(lo.mesh, lo.mask, points)
    d = en.terms(M[None], grad=False)[0][0]
    near = np.abs(d) < 0.9
    k = len(en.pl)
    if near.sum() < 50:
        return M
    pl, pu = en.pl[near[:k]], en.pu[near[k:]]
    pivot, axis = up.mid, -up.up
    e1, e2 = plane_basis(axis)

    def close(M):
        q = pl @ M[:3, :3].T + M[:3, 3]
        d1, n1 = up.surface.value(q)
        d2, n2 = lo.surface.value((pu - M[:3, 3]) @ M[:3, :3])
        return np.r_[d1, d2], np.r_[n1, -(n2 @ M[:3, :3].T)], np.r_[q, pu]

    def look(M, sigma, soft, target):
        d, n, x = close(M)
        e, w, r = _rho(d, sigma, soft, target, 30.0)
        J = np.concatenate([np.cross(x - pivot, n) / 20.0, n], -1)
        Jw = J * w[:, None]
        return e.mean(), Jw.T @ J, Jw.T @ r

    for sigma, soft, target in ((0.15, 0.05, 0.03), (0.12, 0.03, 0.0)):
        E, H, g = look(M, sigma, soft, target)
        lam = 1e-2
        for _ in range(15):
            step = -np.linalg.solve(H + np.eye(6) * lam * (np.trace(H) / 6 + 1e-9), g)
            step *= min(1.0, 0.1 / max(1e-12, np.abs(step).max()))
            N = _moved(M, step, pivot)
            E2, H2, g2 = look(N, sigma, soft, target)
            if E2 < E:
                gain, M, E, H, g, lam = E - E2, N, E2, H2, g2, lam * 0.3
                if gain < 1e-5:
                    break
            else:
                lam *= 6.0
                if lam > 1e3:
                    break

    # altura: profundidade por região de 1,5 mm (um pico é uma região; fechar demais afunda muitas)
    x = np.r_[pl @ M[:3, :3].T + M[:3, 3], pu]
    cell = np.floor(np.c_[x @ e1, x @ e2] / 1.5).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()

    def depth(z):
        N = M.copy()
        N[:3, 3] += axis * z
        g = np.full(inv.max() + 1, np.inf)
        np.minimum.at(g, inv, close(N)[0])
        g = np.sort(g[g > -CROSS])
        if not len(g):
            return np.inf
        return -g[min(len(g) - 1, max(1, int(SKIP * (g < 0.5).sum())))]

    lo_z, hi_z = -0.5, 0.5
    for _ in range(11):
        z = 0.5 * (lo_z + hi_z)
        if depth(z) > penetration:
            hi_z = z
        else:
            lo_z = z
    M = M.copy()
    M[:3, 3] += axis * lo_z
    return M


def _moved(M, step, pivot):
    r = Rotation.from_rotvec(step[:3] / 20.0).as_matrix()
    N = M.copy()
    N[:3, :3] = r @ M[:3, :3]
    N[:3, 3] = r @ (M[:3, 3] - pivot) + pivot + step[3:]
    return N


# ---------- medir os contatos ----------
class Contacts:
    """Mapa de contato das duas arcadas em qualquer pose da inferior. O scanbody (que na boca não estaria lá) e o que
    fica atrás da borda do escaneamento não contam como contato."""

    def __init__(self, upper, lower, fit: Fit):
        from .analysis import lateral_axis
        from .meshes import vertex_areas
        self.mesh = {"upper": upper, "lower": lower}
        self.areas = {j: vertex_areas(m) for j, m in self.mesh.items()}
        self.clean = {j: a.keep for j, a in fit.arches.items()}
        self.surface = {j: a.surface for j, a in fit.arches.items()}
        self._frame = _pool().submit(lateral_axis, upper, lower)  # linha média, na posição do arquivo da inferior
        self.border = {j: cKDTree(s.v[s.border]) if s.border.any() else None for j, s in self.surface.items()}

    def fields(self, matrix: np.ndarray, reach: float = 2.0) -> dict:
        """Distância de cada vértice à outra arcada (além de `reach`, inf)."""
        from .analysis import JawField
        from .occlusion import _no_border
        inv = np.linalg.inv(matrix)

        def one(jaw):
            other, m = ("upper", matrix) if jaw == "lower" else ("lower", inv)
            v = np.asarray(self.mesh[jaw].vertices, float)
            ids = self.clean[jaw]
            q = v[ids] @ m[:3, :3].T + m[:3, 3]
            d = np.full(len(q), np.inf)
            dist, i = self.surface[other].tree.query(q, distance_upper_bound=reach, workers=_WORKERS)
            ok = np.nonzero(np.isfinite(dist))[0]
            d[ok] = self.surface[other].signed(q[ok], i[ok], dist[ok])
            d = _no_border(d, q, self.border[other])
            out = np.full(len(v), np.inf)
            out[ids] = np.where(np.isnan(d), np.inf, d)
            return JawField(out, self.areas[jaw])

        return dict(zip(("upper", "lower"), _pool().map(one, ("upper", "lower"))))

    def frame(self, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(centro, eixo para a esquerda do paciente) com a inferior em `matrix`."""
        c, axis = self._frame.result()
        return matrix[:3, :3] @ c + matrix[:3, 3], matrix[:3, :3] @ axis

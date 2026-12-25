"""Registro rígido de superfícies: descritores FPFH, registro global rápido (FGR) e ICP ponto-plano robusto.

Implementação própria dos métodos publicados (Rusu 2009 — FPFH; Zhou, Park & Koltun 2016 — Fast Global
Registration). Usado no registro da mordida vestibular (simples e dupla) e na importação de setups anteriores.
Contrato: ``register(source_pts, target_pts) -> RegistrationResult`` com a matriz 4×4 fonte → alvo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class RegistrationResult:
    matrix: np.ndarray          # 4×4, leva a fonte ao alvo
    rmse: float                 # erro médio quadrático (mm) dos pares aceitos
    inlier_ratio: float         # fração dos pontos da fonte com par a menos de `max_dist`
    iterations: int


# -- utilidades ---------------------------------------------------------------------------------

def voxel_down(P: np.ndarray, voxel: float) -> np.ndarray:
    """Um ponto (a média) por célula de tamanho `voxel`."""
    key = np.floor(P / voxel).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((len(cnt), 3))
    np.add.at(out, inv, P)
    return out / cnt[:, None]


def estimate_normals(P: np.ndarray, k: int = 16, tree: cKDTree | None = None) -> np.ndarray:
    tree = tree or cKDTree(P)
    _, nb = tree.query(P, k=min(k, len(P)))
    Q = P[nb] - P[nb].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Q, Q)
    _, vec = np.linalg.eigh(C)
    N = vec[:, :, 0]
    # orienta para fora do centróide (superfícies dentárias são "convexas" vistas do centro)
    flip = np.einsum("ij,ij->i", N, P - P.mean(0)) < 0
    N[flip] *= -1
    return N


def _rigid(params: np.ndarray) -> np.ndarray:
    """(rx, ry, rz, tx, ty, tz) pequenos → 4×4 (rotação exata por Rodrigues)."""
    w, t = params[:3], params[3:]
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        Rm = np.eye(3) + K
    else:
        Kn = K / th
        Rm = np.eye(3) + np.sin(th) * Kn + (1 - np.cos(th)) * Kn @ Kn
    M = np.eye(4)
    M[:3, :3] = Rm
    M[:3, 3] = t
    return M


def _apply(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ M[:3, :3].T + M[:3, 3]


# -- FPFH ---------------------------------------------------------------------------------------

def fpfh(P: np.ndarray, N: np.ndarray, radius: float, max_nn: int = 64, bins: int = 11) -> np.ndarray:
    """Histograma rápido de características de ponto (3 × `bins` valores por ponto)."""
    tree = cKDTree(P)
    d, nb = tree.query(P, k=min(max_nn + 1, len(P)), distance_upper_bound=radius)
    valid = np.isfinite(d) & (nb < len(P))
    valid[:, 0] = False                                       # o próprio ponto
    nbc = np.where(valid, nb, 0)
    n = len(P)
    pi = np.repeat(np.arange(n)[:, None], nb.shape[1], 1)
    dp = P[nbc] - P[pi]
    dist = np.linalg.norm(dp, axis=2)
    dist[dist == 0] = 1e-12
    u = N[pi]
    nt = N[nbc]
    dn = dp / dist[..., None]
    v = np.cross(u, dn)
    vn = np.linalg.norm(v, axis=2, keepdims=True)
    v = v / np.maximum(vn, 1e-12)
    w = np.cross(u, v)
    alpha = np.einsum("nkc,nkc->nk", v, nt)
    phi = np.einsum("nkc,nkc->nk", u, dn)
    theta = np.arctan2(np.einsum("nkc,nkc->nk", w, nt), np.einsum("nkc,nkc->nk", u, nt))

    def hist(x, lo, hi):
        b = np.clip(((x - lo) / (hi - lo) * bins).astype(int), 0, bins - 1)
        H = np.zeros((n, bins))
        rows = np.repeat(np.arange(n)[:, None], x.shape[1], 1)
        np.add.at(H, (rows[valid], b[valid]), 1.0)
        return H

    spfh = np.hstack([hist(alpha, -1, 1), hist(phi, -1, 1), hist(theta, -np.pi, np.pi)])
    cnt = np.maximum(valid.sum(1, keepdims=True), 1)
    spfh = spfh / cnt * 100.0
    wgt = np.where(valid, 1.0 / dist, 0.0)
    agg = np.einsum("nk,nkf->nf", wgt, spfh[nbc]) / np.maximum(valid.sum(1, keepdims=True), 1)
    F = spfh + agg
    # normaliza cada terço para somar 100 (como no artigo)
    for k in range(3):
        blk = F[:, k * bins:(k + 1) * bins]
        F[:, k * bins:(k + 1) * bins] = blk / np.maximum(blk.sum(1, keepdims=True), 1e-12) * 100
    return F


# -- FGR ----------------------------------------------------------------------------------------

def _correspondences(Fs, Ft, Ps, Pt, tuple_scale=0.95, max_tuples=1000, rng=None):
    rng = rng or np.random.default_rng(0)
    ts, tt = cKDTree(Ft), cKDTree(Fs)
    _, j = ts.query(Fs)                     # fonte → alvo
    _, i = tt.query(Ft)                     # alvo → fonte
    a = np.arange(len(Fs))
    mutual = i[j] == a
    pairs = np.c_[a[mutual], j[mutual]]
    if len(pairs) < 3:
        pairs = np.c_[a, j]
    # teste de tuplas: trios cujos comprimentos combinam nos dois lados
    keep = []
    n = len(pairs)
    trials = min(100 * max_tuples, 100 * n)
    for _ in range(trials):
        k = rng.integers(0, n, 3)
        if len(set(k)) < 3:
            continue
        ps, pt = Ps[pairs[k, 0]], Pt[pairs[k, 1]]
        ls = np.linalg.norm(ps - np.roll(ps, 1, 0), axis=1)
        lt = np.linalg.norm(pt - np.roll(pt, 1, 0), axis=1)
        if np.all((ls * tuple_scale < lt) & (lt < ls / tuple_scale)):
            keep.extend(k.tolist())
            if len(keep) >= 3 * max_tuples:
                break
    if keep:
        pairs = pairs[np.unique(keep)]
    return pairs


def fgr(Ps: np.ndarray, Pt: np.ndarray, Fs: np.ndarray, Ft: np.ndarray, diameter: float,
        div_factor: float = 1.4, max_corr_dist: float = 0.025, iterations: int = 64,
        tuple_scale: float = 0.95, max_tuples: int = 1000) -> np.ndarray:
    """Registro global rápido: minimiza a perda de Geman-McClure com relaxação gradual (μ decrescente)."""
    pairs = _correspondences(Fs, Ft, Ps, Pt, tuple_scale, max_tuples)
    A, B = Ps[pairs[:, 0]], Pt[pairs[:, 1]]
    mu = diameter ** 2
    mu_min = (max_corr_dist * diameter) ** 2
    M = np.eye(4)
    for it in range(iterations):
        if it > 0 and it % 4 == 0 and mu > mu_min:
            mu /= div_factor
        Ap = _apply(M, A)
        r = Ap - B
        l = (mu / (mu + np.einsum("ij,ij->i", r, r))) ** 2       # processo de linha de Geman-McClure
        J = np.zeros((len(A), 3, 6))
        J[:, :, :3] = -_skew(Ap)
        J[:, :, 3:] = np.eye(3)
        H = np.einsum("n,nij,nik->jk", l, J, J)
        g = np.einsum("n,nij,ni->j", l, J, r)
        try:
            dx = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
        except np.linalg.LinAlgError:
            break
        M = _rigid(dx) @ M
    return M


def _skew(P: np.ndarray) -> np.ndarray:
    Z = np.zeros(len(P))
    return np.stack([np.stack([Z, -P[:, 2], P[:, 1]], 1),
                     np.stack([P[:, 2], Z, -P[:, 0]], 1),
                     np.stack([-P[:, 1], P[:, 0], Z], 1)], 1)


# -- ICP ponto-plano robusto --------------------------------------------------------------------

def icp_point_to_plane(Ps: np.ndarray, Pt: np.ndarray, Nt: np.ndarray, M0: np.ndarray | None = None,
                       max_dist: float = 2.0, iterations: int = 60, tol: float = 1e-4,
                       sample: float = 0.5, rng=None) -> RegistrationResult:
    """ICP ponto-plano com pesos de Cauchy e rejeição por distância. Para pela variação ABSOLUTA da
    transformação (mm/rad < `tol`): uma parada relativa termina cedo demais com deslocamentos iniciais grandes."""
    rng = rng or np.random.default_rng(1)
    tree = cKDTree(Pt)
    M = np.eye(4) if M0 is None else M0.copy()
    it = 0
    for it in range(1, iterations + 1):
        sel = rng.random(len(Ps)) < sample if sample < 1 else np.ones(len(Ps), bool)
        A = _apply(M, Ps[sel])
        d, j = tree.query(A, distance_upper_bound=max_dist)
        ok = np.isfinite(d)
        if ok.sum() < 6:
            break
        A, B, Nb = A[ok], Pt[j[ok]], Nt[j[ok]]
        r = np.einsum("ij,ij->i", A - B, Nb)
        s = max(np.median(np.abs(r)) * 1.4826, 1e-3)
        w = 1.0 / (1.0 + (r / (2.0 * s)) ** 2)
        Jr = np.cross(A, Nb)
        J = np.c_[Jr, Nb]
        H = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ r
        try:
            dx = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
        except np.linalg.LinAlgError:
            break
        M = _rigid(dx) @ M
        if np.linalg.norm(dx[:3]) < tol and np.linalg.norm(dx[3:]) < tol:
            break
    A = _apply(M, Ps)
    d, _ = tree.query(A, distance_upper_bound=max_dist)
    ok = np.isfinite(d)
    rmse = float(np.sqrt(np.mean(d[ok] ** 2))) if ok.any() else float("inf")
    return RegistrationResult(M, rmse, float(ok.mean()), it)


# -- fluxo completo -----------------------------------------------------------------------------

def register(source: np.ndarray, target: np.ndarray, voxel: float | None = None, init: np.ndarray | None = None,
             global_search: bool = True, max_dist: float | None = None) -> RegistrationResult:
    """Fonte → alvo (nuvens N×3 em mm): FPFH + FGR (se `global_search`) e refinamento ICP ponto-plano."""
    source = np.asarray(source, float)
    target = np.asarray(target, float)
    diameter = float(np.linalg.norm(target.max(0) - target.min(0)))
    voxel = voxel or max(diameter / 120.0, 0.3)
    Ps, Pt = voxel_down(source, voxel), voxel_down(target, voxel)
    Ns, Nt = estimate_normals(Ps), estimate_normals(Pt)
    M = np.eye(4) if init is None else np.asarray(init, float)
    if global_search and init is None:
        cands = []
        Fs, Ft = fpfh(Ps, Ns, 5 * voxel), fpfh(Pt, Nt, 5 * voxel)
        Mg = fgr(Ps, Pt, Fs, Ft, diameter)
        cands.append(Mg)
        # alternativa: alinhamento dos centróides (resolve casos já próximos onde o FGR erra por simetria)
        Mc = np.eye(4); Mc[:3, 3] = Pt.mean(0) - Ps.mean(0)
        cands.append(Mc)
        best = None
        for C in cands:
            r = icp_point_to_plane(Ps, Pt, Nt, C, max_dist=max_dist or 4 * voxel * 3, iterations=40)
            key = (r.inlier_ratio > 0.15, -r.rmse if r.inlier_ratio > 0.15 else r.inlier_ratio)
            if best is None or key > best[0]:
                best = (key, r)
        M = best[1].matrix
    fine = icp_point_to_plane(Ps, Pt, Nt, M, max_dist=max_dist or 3 * voxel, iterations=80, sample=1.0)
    return fine


def mesh_points(mesh, n: int = 30000) -> np.ndarray:
    V = np.asarray(mesh.vertices)
    if len(V) <= n:
        return V
    return V[np.random.default_rng(2).choice(len(V), n, replace=False)]

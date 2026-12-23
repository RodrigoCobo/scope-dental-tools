"""Distância com sinal de pontos até uma superfície triangular.

Convenção: d > 0 é folga (ponto do lado de fora, para onde apontam as normais da superfície);
d < 0 é penetração. Pontos mais longe que `max_range` recebem +inf.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def closest_points_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Ponto mais próximo de p em cada triângulo (a, b, c); todos com forma (M, 3).

    Usa a decomposição por regiões de Voronoi do triângulo (vértices, arestas, interior).
    """
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2

    out = np.empty_like(p)
    done = np.zeros(len(p), dtype=bool)

    def put(mask, value):
        nonlocal done
        m = mask & ~done
        out[m] = value[m] if value.ndim == 2 else value
        done |= m

    eps = 1e-30
    put((d1 <= 0) & (d2 <= 0), a)
    put((d3 >= 0) & (d4 <= d3), b)
    put((d6 >= 0) & (d5 <= d6), c)
    t_ab = d1 / np.where(np.abs(d1 - d3) < eps, eps, d1 - d3)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * t_ab[:, None])
    t_ac = d2 / np.where(np.abs(d2 - d6) < eps, eps, d2 - d6)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * t_ac[:, None])
    denom_bc = (d4 - d3) + (d5 - d6)
    t_bc = (d4 - d3) / np.where(np.abs(denom_bc) < eps, eps, denom_bc)
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + (c - b) * t_bc[:, None])
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < eps, eps, denom)
    v = vb / denom
    w = vc / denom
    put(np.ones(len(p), dtype=bool), a + ab * v[:, None] + ac * w[:, None])
    return out


_WORKERS = max(1, min(4, (__import__("os").cpu_count() or 2) - 1))  # núcleos para as buscas de vizinho


class SurfaceDistance:
    """Pré-processa uma superfície para consultas repetidas de distância com sinal."""

    def __init__(self, mesh: trimesh.Trimesh, k_vertices: int = 4):
        self.vertices = np.asarray(mesh.vertices, dtype=float)
        self.faces = np.asarray(mesh.faces)
        self.face_normals = np.asarray(mesh.face_normals, dtype=float)
        self.tree = cKDTree(self.vertices)
        self.k = min(k_vertices, len(self.vertices))
        vf = np.asarray(mesh.vertex_faces)  # (V, maxdeg) preenchido com -1
        self.vertex_faces = vf
        self.vertex_normals = np.asarray(mesh.vertex_normals, dtype=float)

    def query_fast(self, points: np.ndarray, max_range: float = 5.0) -> np.ndarray:
        """Aproximação rápida: distância ao plano tangente do vértice mais próximo.

        Boa perto da superfície (é o que importa no refinamento); bem mais barata que `query`.
        """
        dist, idx = self.tree.query(points, k=1, distance_upper_bound=max_range, workers=_WORKERS)
        out = np.full(len(points), np.inf)
        ok = np.isfinite(dist)
        diff = points[ok] - self.vertices[idx[ok]]
        out[ok] = np.einsum("ij,ij->i", diff, self.vertex_normals[idx[ok]])
        return out

    def query(self, points: np.ndarray, max_range: float = 5.0, chunk: int = 20000) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        result = np.full(len(points), np.inf)
        for start in range(0, len(points), chunk):
            sl = slice(start, start + chunk)
            result[sl] = self._query_chunk(points[sl], max_range)
        return result

    def _query_chunk(self, pts: np.ndarray, max_range: float) -> np.ndarray:
        out = np.full(len(pts), np.inf)
        # margem: o vértice mais próximo pode estar até uma aresta além do ponto mais próximo
        dist, idx = self.tree.query(pts, k=self.k, distance_upper_bound=max_range * 2 + 1.0, workers=_WORKERS)
        if self.k == 1:
            dist, idx = dist[:, None], idx[:, None]
        valid = np.isfinite(dist[:, 0])
        if not valid.any():
            return out
        pi = np.nonzero(valid)[0]
        idx = idx[pi]
        idx = np.where(idx >= len(self.vertices), idx[:, :1], idx)  # vizinhos ausentes -> o primeiro
        cand = self.vertex_faces[idx].reshape(len(pi), -1)  # (n, k*deg)
        rows = np.repeat(np.arange(len(pi)), cand.shape[1])
        faces = cand.ravel()
        keep = faces >= 0
        rows, faces = rows[keep], faces[keep]
        # remove pares (ponto, face) duplicados
        pair = np.unique(rows.astype(np.int64) * (len(self.faces) + 1) + faces)
        rows = (pair // (len(self.faces) + 1)).astype(np.intp)
        faces = (pair % (len(self.faces) + 1)).astype(np.intp)

        p = pts[pi][rows]
        tri = self.faces[faces]
        q = closest_points_on_triangles(p, self.vertices[tri[:, 0]], self.vertices[tri[:, 1]],
                                        self.vertices[tri[:, 2]])
        diff = p - q
        d2 = np.einsum("ij,ij->i", diff, diff)
        # menor distância por ponto
        order = np.lexsort((d2, rows))
        rows_s = rows[order]
        first = np.ones(len(rows_s), dtype=bool)
        first[1:] = rows_s[1:] != rows_s[:-1]
        best = order[first]
        dist_best = np.sqrt(d2[best])
        # Quando o ponto mais próximo cai numa aresta ou num vértice, várias faces empatam;
        # somar as normais delas evita o sinal errado em cristas e vales.
        best_d2 = np.empty(len(pi))
        best_d2[rows[best]] = d2[best]
        tie = d2 <= best_d2[rows] * (1 + 1e-6) + 1e-12
        normal_sum = np.zeros((len(pi), 3))
        np.add.at(normal_sum, rows[tie], self.face_normals[faces[tie]])
        side = np.einsum("ij,ij->i", diff[best], normal_sum[rows[best]])
        signed = np.where(side < 0, -dist_best, dist_best)
        signed = np.where(dist_best > max_range, np.inf, signed)
        out[pi[rows[best]]] = signed
        return out

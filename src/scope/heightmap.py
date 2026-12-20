"""Mapas de altura 2,5D para a busca global da mordida.

As duas arcadas são projetadas num plano perpendicular ao eixo de fechamento `k`. A superior vira
um mapa com a altura mais baixa por célula (as cúspides, que apontam para baixo) e a inferior, um
mapa com a altura mais alta. Para uma posição candidata, a folga em cada célula é a diferença
entre os dois mapas.

Uma inclinação pequena da inferior só soma uma função linear (a·x + b·y) à folga. Por isso a
inclinação é resolvida por mínimos quadrados em cada candidato, e a pontuação mede só o encaixe
de forma (quantas células ficam quase encostadas depois de fechar).
"""

from __future__ import annotations

import numpy as np


# `through`: o que atravessa a outra arcada muito além do resto (scanbody, artefato) não segura a mordida. Essa
# nota deixa também uma pose errada, com as arcadas se atravessando, escapar da penalidade: por isso a busca usa as
# duas notas e o critério 3D escolhe entre os candidatos
THROUGH = 1.0  # mm além do grosso das células
THROUGH_SHARE = 0.15  # até esta fração das células


def plane_basis(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(k[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(k, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(k, e1)


class Grid:
    """Grade regular no plano (x, y) com origem (x0, y0) e células de lado `cell`."""

    def __init__(self, x: np.ndarray, y: np.ndarray, cell: float, pad: float = 15.0):
        self.cell = cell
        self.x0, self.y0 = x.min() - pad, y.min() - pad
        self.nx = int((x.max() - self.x0 + pad) / cell) + 1
        self.ny = int((y.max() - self.y0 + pad) / cell) + 1
        self.X, self.Y = np.meshgrid(self.x0 + (np.arange(self.nx) + 0.5) * cell,
                                     self.y0 + (np.arange(self.ny) + 0.5) * cell, indexing="ij")

    def raster(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, top: bool) -> np.ndarray:
        """Maior (top) ou menor altura por célula; células vazias ficam NaN."""
        ix = np.floor((x - self.x0) / self.cell).astype(np.int64)
        iy = np.floor((y - self.y0) / self.cell).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        out = np.full(self.nx * self.ny, -np.inf if top else np.inf)
        (np.maximum if top else np.minimum).at(out, ix[ok] * self.ny + iy[ok], z[ok])
        out[~np.isfinite(out)] = np.nan
        return out.reshape(self.nx, self.ny)


def fit_score(hu: np.ndarray, hl: np.ndarray, grid: Grid, band: float = 0.3, quantile: float = 1.0,
              tilt_iters: int = 3, min_overlap: int = 150, through: bool = False, both: bool = False):
    """Pontua o encaixe de dois mapas sobrepostos.

    Retorna (pontuação, [a, b, c]) onde a folga ≈ a·x + b·y + c foi removida: subir a inferior
    por essa função fecha a mordida, deixando `quantile`% das células penetrando. `through`: a nota que ignora o
    que atravessa (ver THROUGH); `both`: (nota comum, nota `through`, coef da comum), numa conta só.
    """
    m = ~np.isnan(hu) & ~np.isnan(hl)
    n = int(m.sum())
    if n < min_overlap:
        return (-np.inf, -np.inf, None) if both else (-np.inf, None)
    g = (hu - hl)[m]
    A = np.stack([grid.X[m], grid.Y[m], np.ones(n)], 1)
    w = np.ones(n, bool)
    coef = np.zeros(3)
    for _ in range(tilt_iters):
        # o plano é ajustado pelo lado de baixo da nuvem de folgas (as regiões que se tocam)
        coef, *_ = np.linalg.lstsq(A[w], g[w], rcond=None)
        r = g - A @ coef
        w = r <= np.percentile(r, 30)
    r = g - A @ coef

    def closed(keep):
        dz = np.percentile(r[keep], quantile)
        rk = r[keep] - dz
        return float(np.exp(-np.clip(rk, 0, None) / band).sum() - 5.0 * (rk < -0.5).sum()), dz

    plain, dz = closed(np.ones(len(r), bool))
    # o que atravessa a outra arcada muito além do resto (scanbody, artefato, malha remontada) não segura a
    # mordida: fica fora, se for minoria das células
    keep = r >= np.percentile(r, 10) - THROUGH if (through or both) else np.ones(len(r), bool)
    if keep.sum() >= (1.0 - THROUGH_SHARE) * len(r) and not keep.all():
        thr, dz_t = closed(keep)
    else:
        thr, dz_t = plain, dz
    if both:
        return plain, thr, coef + np.array([0.0, 0.0, dz])
    if through:
        plain, dz = thr, dz_t
    coef[2] += dz
    return plain, coef

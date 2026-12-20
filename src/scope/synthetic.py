"""Gerador de arcadas sintéticas (superfícies abertas em forma de ferradura com cúspides).

Serve de dado de exemplo e de base para os testes. Não representa anatomia real.
"""

from __future__ import annotations

import numpy as np
import trimesh


def _arch_surface(n_s: int, n_w: int, height_fn, rx=25.0, ry=22.0, width=9.0) -> trimesh.Trimesh:
    s = np.linspace(0, 1, n_s)
    w = np.linspace(-0.5, 0.5, n_w)
    S, Wn = np.meshgrid(s, w, indexing="ij")
    phi = np.pi * (0.05 + 0.9 * S)  # meia elipse aberta para -y
    cx, cy = rx * np.cos(phi), ry * np.sin(phi)
    # normal horizontal da curva (aponta para fora do arco)
    tx, ty = -rx * np.sin(phi), ry * np.cos(phi)
    tn = np.hypot(tx, ty)
    nx, ny = ty / tn, -tx / tn
    x = cx + Wn * width * nx
    y = cy + Wn * width * ny
    z = height_fn(S, Wn)
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    idx = np.arange(n_s * n_w).reshape(n_s, n_w)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return trimesh.Trimesh(verts, faces, process=False)


def _orient(mesh: trimesh.Trimesh, up: bool) -> trimesh.Trimesh:
    if (mesh.face_normals[:, 2].mean() > 0) != up:
        mesh.faces = mesh.faces[:, ::-1]
    return mesh


def make_arches(n_teeth: int = 7, resolution: float = 0.35, seed: int = 0) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Retorna (superior, inferior) já em oclusão: folga mínima zero e alguns pontos de contato.

    `resolution` é o espaçamento aproximado da malha em mm.
    """
    rng = np.random.default_rng(seed)
    amp = 1.6
    phases = rng.uniform(0, 2 * np.pi, 3)

    def lower_h(S, W):
        cusp = 0.5 + 0.5 * np.cos(2 * np.pi * n_teeth * S)
        return amp * cusp * np.cos(np.pi * W) - 3.0 * (2 * W) ** 4

    def mismatch(S, W):
        # diferença suave entre as arcadas: gera poucos contatos discretos
        return (0.25 + 0.12 * np.sin(2 * np.pi * 2.3 * S + phases[0])
                + 0.08 * np.sin(2 * np.pi * 5.1 * S + phases[1]) + 0.25 * W ** 2)

    def upper_h(S, W):
        cusp = 0.5 - 0.5 * np.cos(2 * np.pi * n_teeth * S)
        return (amp - amp * cusp) * np.cos(np.pi * W) + 3.0 * (2 * W) ** 4 + mismatch(S, W)

    arc_len = np.pi * 23.5
    n_s = max(40, int(arc_len / resolution))
    n_w = max(10, int(9.0 / resolution))
    lower = _orient(_arch_surface(n_s, n_w, lower_h), up=True)
    upper = _orient(_arch_surface(n_s, n_w, upper_h), up=False)
    # Fecha a mordida: desce a superior até a menor folga vertical ser zero.
    gap = (upper.vertices[:, 2] - lower.vertices[:, 2]).min()
    upper.vertices[:, 2] -= gap
    return upper, lower


def displaced(mesh: trimesh.Trimesh, translation=(0.0, 0.0, -2.0), rotvec=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    """Cópia da malha deslocada (rotação em torno do centróide + translação)."""
    from .meshes import rigid_transform

    m = mesh.copy()
    m.apply_transform(rigid_transform(np.asarray(rotvec, float), np.asarray(translation, float),
                                      np.asarray(mesh.vertices).mean(0)))
    return m

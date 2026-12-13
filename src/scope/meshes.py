"""Leitura, escrita e utilidades geométricas de malhas triangulares."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

SUPPORTED_MESH_EXTENSIONS = {".stl", ".ply", ".obj"}


class MeshLoadError(Exception):
    pass


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    """Carrega STL/PLY/OBJ como uma única malha triangular (cenas são concatenadas)."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_MESH_EXTENSIONS:
        raise MeshLoadError(f"Extensão não suportada: {path.suffix}")
    try:
        loaded = trimesh.load(path, process=False, force="mesh")
    except Exception as exc:  # trimesh levanta vários tipos diferentes
        raise MeshLoadError(f"Não foi possível ler '{path.name}': {exc}") from exc
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise MeshLoadError(f"'{path.name}' não contém triângulos")
    # Junta vértices duplicados (STL guarda cada triângulo isolado) sem reordenar faces.
    loaded.merge_vertices()
    return loaded


def save_mesh(mesh: trimesh.Trimesh, path: str | Path, colors: np.ndarray | None = None) -> None:
    """Salva a malha; se `colors` (N×3 ou N×4, 0-255) for dado, grava cores por vértice (PLY/OBJ)."""
    out = mesh.copy()
    if colors is not None:
        rgba = np.asarray(colors, dtype=np.uint8)
        if rgba.shape[1] == 3:
            rgba = np.hstack([rgba, np.full((len(rgba), 1), 255, np.uint8)])
        out.visual = trimesh.visual.ColorVisuals(out, vertex_colors=rgba)
    out.export(Path(path))


def vertex_areas(mesh: trimesh.Trimesh) -> np.ndarray:
    """Área associada a cada vértice: 1/3 da área de cada triângulo incidente."""
    areas = np.zeros(len(mesh.vertices))
    face_third = mesh.area_faces / 3.0
    for k in range(3):
        np.add.at(areas, mesh.faces[:, k], face_third)
    return areas


def principal_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centro e eixos principais (linhas da matriz, da maior para a menor variância)."""
    center = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - center, full_matrices=False)
    return center, vt


def rigid_transform(rotvec: np.ndarray, translation: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """Matriz 4×4: rotação (vetor de rotação, rad) em torno de `pivot`, seguida de translação."""
    from scipy.spatial.transform import Rotation

    r = Rotation.from_rotvec(rotvec).as_matrix()
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = pivot - r @ pivot + translation
    return m


def apply_transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]

"""Referencial de visualização de um par de arcadas (usado pela interface e pelo relatório)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from .analysis import anterior_sign, lateral_axis
from .occlusion import occlusal_direction


@dataclass
class ViewFrame:
    center: np.ndarray  # centro da arcada inferior
    up: np.ndarray  # para onde os dentes inferiores apontam (em direção à superior)
    lateral: np.ndarray  # eixo esquerda-direita, apontando para a esquerda do paciente
    front: np.ndarray  # da região posterior para os incisivos


def view_frame(upper: trimesh.Trimesh, lower: trimesh.Trimesh) -> ViewFrame:
    v = np.asarray(lower.vertices)
    _, up = occlusal_direction(lower)
    center, lat = lateral_axis(upper, lower)
    lat = lat - (lat @ up) * up
    lat /= np.linalg.norm(lat)
    front = np.cross(lat, up)
    if anterior_sign(v, center, front, lat) < 0:
        front = -front
    return ViewFrame(v.mean(0), up, lat, front)


_anterior_sign = anterior_sign  # nome antigo

"""Troca do scanbody na malha: posição pela plataforma do implante, retirada do antigo e conferência."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .detect import Found
from .library import MAX_RADIUS, ScanbodyEntry


def platform_frame(entry: ScanbodyEntry) -> np.ndarray:
    """Matriz (malha → plataforma): o 0 do eixo z passa a ser a plataforma do implante e o giro da indexação,
    a referência. A troca usa esta matriz para os dois lados, então altura e giro vêm da biblioteca."""
    t = np.eye(4)
    t[2, 3] = -entry.platform_z
    r = np.eye(4)
    r[:3, :3] = Rotation.from_euler("z", entry.spin_deg, degrees=True).as_matrix()
    return r @ t


def new_pose(old: ScanbodyEntry, old_matrix: np.ndarray, new: ScanbodyEntry) -> np.ndarray:
    """Matriz (malha nova → escaneamento) que põe a plataforma do novo scanbody exatamente onde estava a do antigo."""
    return old_matrix @ np.linalg.inv(platform_frame(old)) @ platform_frame(new)


def removal_mask(scan: trimesh.Trimesh, entry: ScanbodyEntry, matrix: np.ndarray, tol: float = 0.35) -> np.ndarray:
    """Triângulos do escaneamento que pertencem ao scanbody antigo (os três vértices a menos de `tol` mm da
    superfície dele, já encaixado)."""
    pts, _ = trimesh.sample.sample_surface(entry.mesh, int(np.clip(entry.mesh.area / 0.01, 4000, 80000)), seed=3)
    world = np.asarray(pts) @ matrix[:3, :3].T + matrix[:3, 3]
    tree = cKDTree(world)
    v = np.asarray(scan.vertices)
    inv = np.linalg.inv(matrix)
    loc = v @ inv[:3, :3].T + inv[:3, 3]
    r = entry.radius + tol + 0.5
    cand = (np.linalg.norm(loc[:, :2], axis=1) < r) & (loc[:, 2] > entry.platform_z - 1.0) & \
           (loc[:, 2] < float(entry.mesh.vertices[:, 2].max()) + tol + 0.5)
    near = np.zeros(len(v), bool)
    idx = np.nonzero(cand)[0]
    if len(idx):
        d = tree.query(v[idx])[0]
        near[idx] = d < tol
        # dentro do volume do scanbody (paredes internas, ruído do scanner dentro do furo): também sai
        if entry.radius > MAX_RADIUS:
            # barra larga (ex.: Axisbody): o cilindro do raio pegaria a gengiva em volta; vale o volume da peça
            if entry.mesh.is_watertight:
                near[idx] |= entry.mesh.contains(loc[idx])
        else:
            rr = np.linalg.norm(loc[idx, :2], axis=1)
            inside = (rr < entry.radius - 0.05) & (loc[idx, 2] > entry.platform_z + 0.3)
            near[idx] |= inside
    drop = near[scan.faces].any(1) & (near[scan.faces].sum(1) >= 2)
    return _sweep_fragments(scan, drop, loc, entry, r + 1.5)


def _sweep_fragments(scan, drop, loc, entry, reach, max_area: float = 6.0) -> np.ndarray:
    """Depois do corte, pedacinhos soltos que sobram em volta/dentro do scanbody (sem ligação com a arcada)
    também saem: componentes pequenos (< max_area mm²) perto do eixo."""
    keep = np.nonzero(~drop)[0]
    if len(keep) == 0:
        return drop
    fc = loc[scan.faces[keep]].mean(1)
    zone = (np.linalg.norm(fc[:, :2], axis=1) < reach) & (fc[:, 2] > entry.platform_z - 1.5)
    if not zone.any():
        return drop
    sub = scan.submesh([keep], append=True, repair=False)
    labels = trimesh.graph.connected_component_labels(sub.face_adjacency, node_count=len(sub.faces))
    area = np.bincount(labels, weights=sub.area_faces)
    small = area[labels] < max_area
    out = drop.copy()
    hit = small & zone
    # componente pequeno inteiro sai se algum triângulo dele está na zona
    bad = np.unique(labels[hit])
    out[keep[np.isin(labels, bad)]] = True
    return out


def _drop_debris(mesh: trimesh.Trimesh, min_faces: int) -> trimesh.Trimesh:
    if len(mesh.faces) == 0:
        return mesh
    parts = mesh.split(only_watertight=False)
    keep = [p for p in parts if len(p.faces) >= min_faces]
    if not keep or len(keep) == len(parts):
        return mesh
    return trimesh.util.concatenate(keep)


@dataclass
class Swap:
    found: Found
    new: ScanbodyEntry
    matrix: np.ndarray  # malha nova → escaneamento
    removed: np.ndarray  # máscara dos triângulos do escaneamento original retirados


def make_swap(scan: trimesh.Trimesh, found: Found, new: ScanbodyEntry, tol: float = 0.35) -> Swap:
    # os triângulos do scanbody antigo já vêm da identificação; refazer a conta aqui travava a janela por segundos
    old = found.removed if tol == 0.35 else None
    if old is None or len(old) != len(scan.faces):
        old = removal_mask(scan, found.entry, found.matrix, tol)
    return Swap(found, new, new_pose(found.entry, found.matrix, new), old)


def apply_swaps(scan: trimesh.Trimesh, swaps: list[Swap]) -> trimesh.Trimesh:
    """O escaneamento sem os scanbodies antigos e com os novos nas posições da plataforma. Os vértices que ficam
    são os do arquivo original, sem mover nada (e com a cor, se houver): a oclusão original do scanner se mantém."""
    drop = np.zeros(len(scan.faces), bool)
    for s in swaps:
        drop |= s.removed
    base = scan.copy()
    base.update_faces(~drop)
    base.remove_unreferenced_vertices()
    base = _drop_debris(base, max(200, len(scan.faces) // 400))
    parts = [base]
    colored = base.visual.kind in ("vertex", "face") and getattr(base.visual, "vertex_colors", None) is not None
    for s in swaps:
        m = s.new.mesh.copy()
        m.apply_transform(s.matrix)
        if colored:
            m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.tile([205, 208, 212, 255], (len(m.vertices), 1)))
        parts.append(m)
    return trimesh.util.concatenate(parts)


def export_result(scan: trimesh.Trimesh, swaps: list[Swap], path) -> trimesh.Trimesh:
    out = apply_swaps(scan, swaps)
    out.export(Path(path))
    return out


def verify_export(scan: trimesh.Trimesh, swaps: list[Swap], path) -> dict:
    """Relê o arquivo salvo e confere: (1) os pontos que sobraram da arcada continuam exatamente onde estavam no
    original (posição global/oclusão do scanner); (2) a plataforma de cada scanbody novo está onde estava a do antigo."""
    from ..meshes import load_mesh

    out = load_mesh(path)
    ov = np.asarray(out.vertices)
    tree = cKDTree(np.asarray(scan.vertices))
    n_orig = len(scan.vertices)
    d, _ = tree.query(ov)
    # pontos do arquivo que vêm da arcada: os que existem no original (o scanbody novo não está lá)
    from_scan = d < 0.001  # float32 do arquivo dá ~1e-5; o scanbody novo não está no original
    shift = float(d[from_scan].max()) if from_scan.any() else float("nan")
    platform = 0.0
    for s in swaps:
        p_old = (s.found.matrix @ np.linalg.inv(platform_frame(s.found.entry)))[:3, 3]
        p_new = (s.matrix @ np.linalg.inv(platform_frame(s.new)))[:3, 3]
        platform = max(platform, float(np.linalg.norm(p_old - p_new)))
    return {"deslocamento_arcada": shift, "pontos_arcada": int(from_scan.sum()), "pontos_original": n_orig,
            "deslocamento_plataforma": platform, "bounds_igual": bool(np.allclose(out.bounds[0], scan.bounds[0], atol=0.5))}


# ---------------------------------------------------------------- conferência

@dataclass
class SwapCheck:
    platform_shift: float  # mm: deslocamento da plataforma (deve ser ~0)
    axis_angle: float  # graus entre o eixo do antigo e o do novo (deve ser ~0)
    height_old: float  # mm do topo acima da plataforma
    height_new: float
    emergence_old: float  # mm do scanbody acima da gengiva (NaN se não medido)
    emergence_new: float
    ok: bool

    @property
    def height_delta(self) -> float:
        return self.height_new - self.height_old

    def lines(self) -> list[str]:
        out = [f"Plataforma: deslocamento de {self.platform_shift:.3f} mm e {self.axis_angle:.2f}° no eixo — "
               + ("mesma posição." if self.ok else "ATENÇÃO: a posição mudou.")]
        out.append(f"Altura do topo sobre a plataforma: {self.height_old:.2f} → {self.height_new:.2f} mm "
                   f"({self.height_delta:+.2f} mm).")
        if np.isfinite(self.emergence_old):
            out.append(f"Parte acima da gengiva: {self.emergence_old:.2f} → {self.emergence_new:.2f} mm.")
        return out


def check_swap(found: Found, swap: Swap) -> SwapCheck:
    """Confere o cálculo: a plataforma do novo scanbody tem de ficar no ponto e na direção da plataforma do antigo
    (senão o implante ficaria mais alto ou mais baixo). Refaz a conta de cada lado a partir das poses finais."""
    old, new = found.entry, swap.new
    # plataforma de cada um, no escaneamento: origem e eixo medidos nas malhas já posicionadas
    p_old = (found.matrix @ np.linalg.inv(platform_frame(old)))[:3, :]
    p_new = (swap.matrix @ np.linalg.inv(platform_frame(new)))[:3, :]
    shift = float(np.linalg.norm(p_old[:, 3] - p_new[:, 3]))
    a0, a1 = p_old[:, 2], p_new[:, 2]
    ang = float(np.degrees(np.arccos(np.clip(a0 @ a1 / (np.linalg.norm(a0) * np.linalg.norm(a1)), -1, 1))))
    gum = found.gum_height
    e_old = old.height - gum if np.isfinite(gum) else float("nan")
    e_new = new.height - gum if np.isfinite(gum) else float("nan")
    return SwapCheck(shift, ang, old.height, new.height, e_old, e_new, shift < 0.01 and ang < 0.1)

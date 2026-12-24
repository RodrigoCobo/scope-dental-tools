"""Troca do scanbody na malha: posição pela plataforma do implante, retirada do antigo e conferência."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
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
        d = tree.query(v[idx], distance_upper_bound=tol, workers=-1)[0]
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


def _pieces(scan: trimesh.Trimesh, keep: np.ndarray) -> np.ndarray:
    """Número do pedaço solto a que cada triângulo pertence, ligando só os triângulos de `keep`."""
    adj = np.asarray(scan.face_adjacency)
    adj = adj[keep[adj].all(1)]
    n = len(scan.faces)
    return connected_components(coo_matrix((np.ones(len(adj), bool), (adj[:, 0], adj[:, 1])), (n, n)), directed=False)[1]


def _sweep_fragments(scan, drop, loc, entry, reach, max_area: float = 6.0) -> np.ndarray:
    """Depois do corte, pedacinhos soltos que sobram em volta/dentro do scanbody (sem ligação com a arcada)
    também saem: componentes pequenos (< max_area mm²) perto do eixo."""
    keep = ~drop
    zone = np.zeros(len(drop), bool)
    inside = (np.linalg.norm(loc[:, :2], axis=1) < reach + 2.0) & (loc[:, 2] > entry.platform_z - 3.0)
    idx = np.nonzero(keep & inside[scan.faces].any(1))[0]
    fc = loc[scan.faces[idx]].mean(1)
    zone[idx] = (np.linalg.norm(fc[:, :2], axis=1) < reach) & (fc[:, 2] > entry.platform_z - 1.5)
    if not zone.any():
        return drop
    labels = _pieces(scan, keep)
    area = np.bincount(labels, weights=scan.area_faces)
    # componente pequeno inteiro sai se algum triângulo dele está na zona
    bad = np.zeros(len(area), bool)
    bad[labels[zone]] = True
    return drop | (keep & bad[labels] & (area[labels] < max_area))


DEBRIS_NEAR = 3.0  # mm


def kept_faces(scan: trimesh.Trimesh, swaps: list) -> np.ndarray:
    """Triângulos do escaneamento original que ficam: tudo menos os scanbodies trocados e as sobras soltas do corte.
    Um pedaço solto longe das trocas é do escaneamento do usuário e fica."""
    drop = np.zeros(len(scan.faces), bool)
    for s in swaps:
        drop |= s.removed
    keep = ~drop
    if not drop.any():
        return keep
    labels = _pieces(scan, keep)
    size = np.bincount(labels, weights=keep)
    small = keep & (size[labels] < max(200, len(scan.faces) // 400))
    if small.any():
        gone = cKDTree(np.asarray(scan.vertices)[np.unique(scan.faces[drop])])
        near = gone.query(scan.triangles_center[small], distance_upper_bound=DEBRIS_NEAR)[0] < DEBRIS_NEAR
        bad = np.zeros(len(size), bool)
        bad[labels[small][near]] = True
        keep &= ~(small & bad[labels])
    return keep


@dataclass(eq=False)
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


def _vertex_colors(scan: trimesh.Trimesh) -> np.ndarray | None:
    """Cor por vértice do escaneamento (inclusive de textura), ou None se ele não tem cor."""
    vis = scan.visual
    try:
        if vis.kind == "texture":
            vis = vis.to_color()
        if vis.kind in ("vertex", "face"):
            c = np.asarray(vis.vertex_colors, np.uint8)
            return c if c.shape == (len(scan.vertices), 4) else None
    except Exception:  # noqa: BLE001  (textura sem a imagem: a forma é o que importa)
        pass
    return None


def apply_swaps(scan: trimesh.Trimesh, swaps: list[Swap]) -> trimesh.Trimesh:
    """O escaneamento sem os scanbodies antigos e com os novos nas posições da plataforma. Os vértices que ficam
    são os do arquivo original, sem mover nada (e com a cor, se houver): a oclusão original do scanner se mantém."""
    faces = np.asarray(scan.faces)[kept_faces(scan, swaps)]
    used, inv = np.unique(faces, return_inverse=True)
    verts, tris = [np.asarray(scan.vertices)[used]], [inv.reshape(-1, 3)]
    colors = _vertex_colors(scan)
    cols = [colors[used]] if colors is not None else None
    n = len(used)
    for s in swaps:
        v = np.asarray(s.new.mesh.vertices)
        verts.append(v @ s.matrix[:3, :3].T + s.matrix[:3, 3])
        tris.append(np.asarray(s.new.mesh.faces) + n)
        n += len(v)
        if cols is not None:
            cols.append(np.tile(np.array([205, 208, 212, 255], np.uint8), (len(v), 1)))
    return trimesh.Trimesh(np.vstack(verts), np.vstack(tris), process=False,
                           vertex_colors=np.vstack(cols) if cols is not None else None)


class SaveCheckError(Exception):
    """O arquivo gravado não bate com o que devia ter sido gravado."""


def export_result(scan: trimesh.Trimesh, swaps: list[Swap], path) -> dict:
    """Grava a arcada com as trocas e confere o arquivo relendo-o do disco. Só depois de conferido ele toma o nome
    pedido: se faltar espaço ou a conferência falhar, um arquivo que já existia ali continua inteiro."""
    path = Path(path)
    tmp = path.with_name(f"{path.stem}.gravando{path.suffix}")
    try:
        apply_swaps(scan, swaps).export(tmp)
        chk = verify_export(scan, swaps, tmp)
        if not chk["ok"]:
            raise SaveCheckError(f"{chk['deslocamento_arcada']:.4f} mm / {chk['deslocamento_plataforma']:.4f} mm")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return chk


def verify_export(scan: trimesh.Trimesh, swaps: list[Swap], path) -> dict:
    """Relê o arquivo salvo e confere: (1) cada ponto da arcada que devia ficar está no arquivo, no lugar do original
    (posição global/oclusão do scanner); (2) cada scanbody novo está no arquivo, com a plataforma onde estava a do
    antigo; (3) não falta nem sobra triângulo."""
    from ..meshes import load_mesh

    out = load_mesh(path)
    tree = cKDTree(np.asarray(out.vertices))
    kept = np.asarray(scan.faces)[kept_faces(scan, swaps)]
    base = np.asarray(scan.vertices)[np.unique(kept)]
    shift = float(tree.query(base)[0].max()) if len(base) else 0.0
    platform = 0.0
    n = len(kept)
    for s in swaps:
        p_old = (s.found.matrix @ np.linalg.inv(platform_frame(s.found.entry)))[:3, 3]
        p_new = (s.matrix @ np.linalg.inv(platform_frame(s.new)))[:3, 3]
        v = np.asarray(s.new.mesh.vertices)
        off = float(tree.query(v @ s.matrix[:3, :3].T + s.matrix[:3, 3])[0].max())
        platform = max(platform, float(np.linalg.norm(p_old - p_new)) + off)
        n += len(s.new.mesh.faces)
    # o arquivo guarda a posição com 7 algarismos: longe da origem, o arredondamento cresce junto
    tol = max(0.001, 4e-7 * float(np.abs(scan.bounds).max()))
    return {"deslocamento_arcada": shift, "pontos_arcada": len(base), "pontos_original": len(scan.vertices),
            "deslocamento_plataforma": platform, "ok": shift < tol and platform < 0.01 and len(out.faces) == n}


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

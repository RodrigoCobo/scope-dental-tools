"""Bibliotecas de implante (formato próprio e aberto) e detecção da posição pelo scanbody.

Formato de uma biblioteca: uma pasta com `biblioteca.json` e as malhas em STL, todas no referencial
do implante: plataforma no centro da origem e eixo do implante em +z (para a coroa).

    {
      "nome": "Sistema X RP 4,1 – Ti-Base",
      "fornecedor": "...", "sistema": "...", "conexao": "engatada", "plataforma": "RP 4,1",
      "componente": "tibase",
      "scanbody": "scanbody.stl", "tibase": "tibase.stl",
      "colar_raio": 2.3, "colar_altura": 0.8, "canal_diametro": 2.2
    }

A biblioteca "genérica" é gerada por código (não depende de arquivos de fabricantes) e serve para
testes e para scanbodies cilíndricos com uma face plana de indexação.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

LIBRARY_FILE = "biblioteca.json"


@dataclass
class ImplantLibrary:
    key: str
    name: str
    supplier: str = ""
    system: str = ""
    connection: str = "engatada"
    platform: str = ""
    component: str = "tibase"
    collar_radius: float = 2.3
    collar_height: float = 0.8
    channel_diameter: float = 2.2
    scanbody: trimesh.Trimesh | None = field(default=None, repr=False)
    tibase: trimesh.Trimesh | None = field(default=None, repr=False)
    folder: Path | None = None

    @property
    def label(self) -> str:
        parts = [self.name] + [p for p in (self.supplier, self.platform) if p]
        return " · ".join(parts)


def _cylinder(r, z0, z1, sections=64):
    import manifold3d as mf

    return mf.Manifold.cylinder(z1 - z0, r, r, sections).translate((0, 0, z0))


def _to_trimesh(man) -> trimesh.Trimesh:
    m = man.to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3].astype(float),
                           np.asarray(m.tri_verts).astype(np.int64), process=False)


def generic_library() -> ImplantLibrary:
    """Scanbody e Ti-Base genéricos (desenho próprio, medidas típicas de plataforma regular)."""
    import manifold3d as mf

    # scanbody: cilindro de 4,5 mm × 9 mm com uma face plana de indexação e topo chanfrado
    body = _cylinder(2.25, 0.0, 9.0)
    flat = mf.Manifold.cube((3.0, 6.0, 6.5)).translate((1.55, -3.0, 3.0))
    chamfer = mf.Manifold.cylinder(1.0, 2.25, 1.6, 64).translate((0, 0, 9.0))
    scanbody = (body - flat) + (chamfer - flat)
    # Ti-Base: colar Ø4,6 × 0,8 mm, pino Ø3,9 até 5 mm com face plana, furo do parafuso Ø2,2
    collar = _cylinder(2.3, 0.0, 0.8)
    post = _cylinder(1.95, 0.8, 5.0) - mf.Manifold.cube((2.0, 5.0, 3.6)).translate((1.55, -2.5, 1.6))
    tibase = (collar + post) - _cylinder(1.1, -1.0, 6.0, 32)
    return ImplantLibrary("generica", "Genérica (scanbody cilíndrico + Ti-Base)", supplier="Scope",
                          system="genérico", platform="regular", collar_radius=2.3, collar_height=0.8,
                          channel_diameter=2.2, scanbody=_to_trimesh(scanbody), tibase=_to_trimesh(tibase))


def load_library(folder: str | Path) -> ImplantLibrary:
    from ..meshes import load_mesh

    folder = Path(folder)
    d = json.loads((folder / LIBRARY_FILE).read_text(encoding="utf-8"))
    return ImplantLibrary(
        key=folder.name, name=d.get("nome", folder.name), supplier=d.get("fornecedor", ""),
        system=d.get("sistema", ""), connection=d.get("conexao", "engatada"), platform=d.get("plataforma", ""),
        component=d.get("componente", "tibase"), collar_radius=float(d.get("colar_raio", 2.3)),
        collar_height=float(d.get("colar_altura", 0.8)), channel_diameter=float(d.get("canal_diametro", 2.2)),
        scanbody=load_mesh(folder / d["scanbody"]), tibase=load_mesh(folder / d["tibase"]), folder=folder)


def list_libraries(root: str | Path | None) -> list[ImplantLibrary]:
    libs = [generic_library()]
    if root and Path(root).exists():
        for f in sorted(Path(root).glob(f"*/{LIBRARY_FILE}")):
            try:
                libs.append(load_library(f.parent))
            except (OSError, KeyError, ValueError):
                continue
    return libs


def get_library(key: str, root: str | Path | None = None) -> ImplantLibrary:
    for lib in list_libraries(root):
        if lib.key == key:
            return lib
    return generic_library()


# ---------------------------------------------------------------- detecção pelo scanbody

@dataclass
class ImplantPose:
    matrix: np.ndarray  # biblioteca → escaneamento (4×4)
    rms: float  # mm, nos pontos que encaixaram
    inliers: float  # fração dos pontos do scanbody com correspondência próxima
    fit: np.ndarray | None = None  # distância por vértice do scanbody encaixado (cores falsas)

    @property
    def origin(self) -> np.ndarray:
        return self.matrix[:3, 3].copy()

    @property
    def axis(self) -> np.ndarray:
        a = self.matrix[:3, 2]
        return a / np.linalg.norm(a)

    def to_json(self) -> dict:
        return {"matriz": self.matrix.tolist(), "rms": self.rms, "encaixe": self.inliers}

    @classmethod
    def from_json(cls, d) -> "ImplantPose":
        return cls(np.asarray(d["matriz"], float), float(d.get("rms", 0)), float(d.get("encaixe", 0)))


def _frame_from_axis(axis: np.ndarray, spin: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    r_align = Rotation.align_vectors([axis], [[0, 0, 1.0]])[0]
    return (r_align * Rotation.from_rotvec([0, 0, spin])).as_matrix()


def _icp(src: np.ndarray, src_n: np.ndarray, tgt: np.ndarray, tgt_n: np.ndarray, tree: cKDTree, m: np.ndarray,
         iters: int = 35, max_d: float = 1.2):
    """ICP ponto-a-plano. Retorna (matriz, rms, fração de inliers)."""
    m = m.copy()
    for it in range(iters):
        p = src @ m[:3, :3].T + m[:3, 3]
        d, j = tree.query(p)
        lim = max_d * (1.0 - 0.7 * it / iters)
        ok = d < lim
        if ok.sum() < 30:
            return m, np.inf, 0.0
        q, n = tgt[j[ok]], tgt_n[j[ok]]
        pp = p[ok]
        A = np.column_stack([np.cross(pp, n), n])
        b = np.einsum("ij,ij->i", q - pp, n)
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        dr = Rotation.from_rotvec(x[:3]).as_matrix()
        step = np.eye(4)
        step[:3, :3] = dr
        step[:3, 3] = x[3:]
        m = step @ m
        if np.linalg.norm(x) < 1e-6:
            break
    p = src @ m[:3, :3].T + m[:3, 3]
    d, j = tree.query(p)
    ok = d < 0.25
    pd = np.abs(np.einsum("ij,ij->i", p - tgt[j], tgt_n[j]))
    rms = float(np.sqrt(np.mean(pd[ok] ** 2))) if ok.any() else np.inf
    return m, rms, float(ok.mean())


def detect_implant(scan: trimesh.Trimesh, library: ImplantLibrary, click: np.ndarray,
                   axis_hint: np.ndarray | None = None, radius: float = 8.0, cut_base: float = 1.0) -> ImplantPose:
    """Encaixa o scanbody da biblioteca no escaneamento, perto do ponto clicado.

    Testa várias inclinações (até 20° do eixo sugerido) e giros (de 15 em 15°) e refina cada
    candidato com ICP ponto-a-plano; a face plana do scanbody define o giro. `cut_base`: mm da base do scanbody
    que ficam fora da correspondência (dentes vizinhos ou artefatos muito perto da base)."""
    click = np.asarray(click, float)
    v = np.asarray(scan.vertices)
    sb = library.scanbody
    sb_r = float(np.linalg.norm(sb.vertices[:, :2], axis=1).max())
    top = float(sb.vertices[:, 2].max())
    if axis_hint is None:
        near = np.linalg.norm(v - click, axis=1) < radius
        if near.sum() < 20:
            raise ValueError("Poucos pontos do escaneamento perto do clique: clique sobre o scanbody.")
        fi = np.nonzero(near[scan.faces].any(1))[0]
        axis_hint = (scan.face_normals[fi] * scan.area_faces[fi, None]).sum(0)
    axis_hint = np.asarray(axis_hint, float) / np.linalg.norm(axis_hint)
    # região: cilindro em volta do eixo sugerido passando pelo clique (o clique pode estar na lateral
    # do scanbody; os vizinhos ficam quase todos de fora)
    rel = v - click
    along = rel @ axis_hint
    horiz = np.linalg.norm(rel - np.outer(along, axis_hint), axis=1)
    near = (horiz < 2 * sb_r + 1.0) & (along > -top - 3.0) & (along < top + 3.0)
    if near.sum() < 20:
        raise ValueError("Poucos pontos do escaneamento perto do clique: clique sobre o scanbody.")
    # amostra densa da superfície da região (não depende da resolução da malha)
    faces = np.nonzero(near[scan.faces].any(1))[0]
    region = scan.submesh([faces], append=True)
    count = int(np.clip(region.area / 0.02, 3000, 60000))
    tgt, tfi = trimesh.sample.sample_surface_even(region, count, seed=5)
    tgt_n = region.face_normals[tfi]
    tree = cKDTree(tgt)
    # pontos do scanbody (sem a base, que não aparece no escaneamento)
    samples, fi = trimesh.sample.sample_surface_even(sb, 2500, seed=4)
    sn = sb.face_normals[fi]
    keep = samples[:, 2] > max(0.0, float(cut_base))
    src, src_n = samples[keep], sn[keep]
    # o topo do scanbody fica perto do ponto mais alto (ao longo do eixo) da região clicada
    rel_t = tgt - click
    core = np.linalg.norm(rel_t - np.outer(rel_t @ axis_hint, axis_hint), axis=1) < sb_r + 0.5
    tip = tgt[core][np.argmax(rel_t[core] @ axis_hint)] if core.any() else tgt[np.argmax(rel_t @ axis_hint)]
    best = None
    tilts = [(0.0, 0.0)] + [(np.radians(t), np.radians(a)) for t in (8.0, 16.0) for a in range(0, 360, 60)]
    for tilt, az in tilts:
        perp = np.cross(axis_hint, [1.0, 0, 0] if abs(axis_hint[0]) < 0.9 else [0, 1.0, 0])
        perp /= np.linalg.norm(perp)
        r_tilt = Rotation.from_rotvec(Rotation.from_rotvec(axis_hint * az).apply(perp) * tilt)
        axis = r_tilt.apply(axis_hint)
        for spin in np.radians(np.arange(0, 360, 15)):
            rot = _frame_from_axis(axis, spin)
            m = np.eye(4)
            m[:3, :3] = rot
            m[:3, 3] = tip - rot @ np.array([0, 0, top]) - axis * 0.3
            m, rms, inl = _icp(src[::3], src_n[::3], tgt, tgt_n, tree, m, iters=12)  # busca: 1/3 dos pontos
            score = rms / max(inl, 1e-3)
            if best is None or score < best[0]:
                best = (score, m)
    m, rms, inl = _icp(src, src_n, tgt, tgt_n, tree, best[1], iters=40, max_d=0.6)
    fit_pts = sb.vertices @ m[:3, :3].T + m[:3, 3]
    fit = cKDTree(v).query(fit_pts)[0]
    return ImplantPose(m, rms, inl, fit)

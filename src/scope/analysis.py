"""Análise de contatos oclusais entre arcada superior e inferior já posicionadas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .distance import SurfaceDistance
from .meshes import principal_axes, vertex_areas


@dataclass
class AnalysisSettings:
    target_penetration: float = 0.10  # mm: penetração "ideal" de um contato (100 µm)
    contact_threshold: float = 0.05  # mm: folga máxima para considerar contato
    proximity_range: float = 0.5  # mm: até onde o mapa de proximidade colore
    min_contact_area: float = 0.02  # mm²: contatos menores são ignorados
    ideal_contact_count: int = 5  # contatos para cobertura completa no índice


@dataclass
class Contact:
    jaw: str
    area: float  # mm²
    max_penetration: float  # mm (>= 0; 0 = só toca)
    centroid: list[float]
    side: str  # "esquerdo" ou "direito" (lado do paciente) em relação ao plano médio da arcada
    load_share: float = 0.0
    vertex_ids: np.ndarray = field(default=None, repr=False)


@dataclass
class OcclusionReport:
    max_penetration: float
    contact_area: float
    contact_area_left: float
    contact_area_right: float
    contact_count: int
    load_balance_left: float  # fração da carga no lado esquerdo do paciente
    penetration_accuracy: float
    contact_coverage: float
    quality_score: float  # 0-100
    quality_band: str
    contacts: list[Contact]

    def summary(self) -> dict:
        d = asdict(self)
        d["contacts"] = [{k: v for k, v in asdict(c).items() if k != "vertex_ids"} for c in self.contacts]
        return d


@dataclass
class JawField:
    """Distâncias com sinal de cada vértice de uma arcada até a outra."""

    signed: np.ndarray
    areas: np.ndarray


def signed_fields(upper: trimesh.Trimesh, lower: trimesh.Trimesh, max_range: float = 5.0) -> dict[str, JawField]:
    return {
        "upper": JawField(SurfaceDistance(lower).query(upper.vertices, max_range), vertex_areas(upper)),
        "lower": JawField(SurfaceDistance(upper).query(lower.vertices, max_range), vertex_areas(lower)),
    }


def lateral_axis(upper: trimesh.Trimesh, lower: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """Eixo esquerda-direita: a direção do plano oclusal com a melhor simetria especular da arcada.

    Usa a arcada inferior (a superior costuma trazer palato parcial, que é assimétrico). Procura a
    direção a cada 2° e estima o centro de simetria pela mediana. Retorna (centro, eixo), com o eixo
    apontando para a **esquerda do paciente**: com "superior" saindo dos dentes inferiores para os
    superiores e "frente" para os incisivos, a esquerda é superior × frente (vale para escaneamentos
    não espelhados, que é como os scanners entregam).
    """
    from .occlusion import occlusal_direction

    center, axis = symmetry_axis(lower)
    up = occlusal_direction(lower)[1]  # os dentes inferiores apontam para cima (superior)
    lat = axis - (axis @ up) * up
    lat /= np.linalg.norm(lat)
    front = np.cross(lat, up)
    if anterior_sign(np.asarray(lower.vertices), center, front, lat) < 0:
        front = -front
    left = np.cross(up, front)
    return center, (axis if axis @ left >= 0 else -axis)


def anterior_sign(v: np.ndarray, center: np.ndarray, front: np.ndarray, lat: np.ndarray) -> float:
    """+1 se `front` aponta para os incisivos. Na ferradura, a ponta fechada (anterior) tem os
    pontos perto da linha média; a ponta aberta (posterior) tem dois ramos afastados dela."""
    ap = (v - center) @ front
    la = np.abs((v - center) @ lat)
    lo_cut, hi_cut = np.quantile(ap, [0.15, 0.85])
    near_hi = la[ap >= hi_cut].mean()
    near_lo = la[ap <= lo_cut].mean()
    return 1.0 if near_hi < near_lo else -1.0


def symmetry_axis(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """Centro e eixo esquerda-direita de uma única arcada (veja `lateral_axis`)."""
    rng = np.random.default_rng(0)
    v = np.asarray(mesh.vertices)
    pts = v[rng.choice(len(v), min(6000, len(v)), replace=False)]
    center, axes = principal_axes(pts)
    e1, e2 = axes[0], axes[1]
    q = np.stack([(pts - center) @ e1, (pts - center) @ e2], 1)
    tree = cKDTree(q)
    best, best_err, best_off = np.array([1.0, 0.0]), np.inf, 0.0
    for ang in np.radians(np.arange(0, 180, 2)):
        d = np.array([np.cos(ang), np.sin(ang)])
        proj = q @ d
        off = float(np.median(proj))
        err = tree.query(q - 2 * np.outer(proj - off, d))[0].mean()
        if err < best_err:
            best, best_err, best_off = d, err, off
    axis = best[0] * e1 + best[1] * e2
    center = center + best_off * axis
    if axis[0] < 0:
        axis = -axis
    return center, axis


def _clusters(mesh: trimesh.Trimesh, mask: np.ndarray) -> list[np.ndarray]:
    ids = np.nonzero(mask)[0]
    if len(ids) == 0:
        return []
    edges = mesh.edges_unique
    keep = mask[edges[:, 0]] & mask[edges[:, 1]]
    e = edges[keep]
    n = len(mesh.vertices)
    graph = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    lab = labels[ids]
    order = np.argsort(lab, kind="stable")
    lab_sorted = lab[order]
    splits = np.nonzero(np.diff(lab_sorted))[0] + 1
    return [ids[order][s] for s in np.split(np.arange(len(ids)), splits)]


def find_contacts(jaw: str, mesh: trimesh.Trimesh, fld: JawField, settings: AnalysisSettings,
                  center: np.ndarray, axis: np.ndarray) -> list[Contact]:
    mask = fld.signed <= settings.contact_threshold
    contacts = []
    for vids in _clusters(mesh, mask):
        area = float(fld.areas[vids].sum())
        if area < settings.min_contact_area:
            continue
        pen = float(max(0.0, -fld.signed[vids].min()))
        w = fld.areas[vids]
        c = (mesh.vertices[vids] * w[:, None]).sum(0) / max(w.sum(), 1e-12)
        side = "esquerdo" if (c - center) @ axis >= 0 else "direito"
        contacts.append(Contact(jaw, area, pen, c.tolist(), side, vertex_ids=vids))
    return contacts


def penetration_accuracy(max_pen: float, target: float) -> float:
    """1 quando a penetração máxima é igual ao alvo; cai para 0,5 a 1,5× o alvo de distância."""
    if target <= 0:
        return 1.0 if max_pen <= 0 else 0.0
    x = (max_pen - target) / (1.5 * target)
    return float(np.exp(-np.log(2) * x * x))


def quality_band(score: float) -> str:
    if score >= 80:
        return "Excelente"
    if score >= 50:
        return "Boa"
    return "Precisa de ajuste"


def analyze(upper: trimesh.Trimesh, lower: trimesh.Trimesh, settings: AnalysisSettings | None = None,
            fields: dict[str, JawField] | None = None, frame: tuple | None = None
            ) -> tuple[OcclusionReport, dict[str, JawField]]:
    """Calcula contatos e métricas. Os contatos são medidos na arcada inferior
    (cada contato aparece nas duas arcadas; contar em uma evita duplicar). `frame`: o resultado de `lateral_axis`,
    se já for conhecido."""
    settings = settings or AnalysisSettings()
    fields = fields or signed_fields(upper, lower, max(5.0, settings.proximity_range * 2))
    center, axis = frame or lateral_axis(upper, lower)
    contacts = find_contacts("lower", lower, fields["lower"], settings, center, axis)

    loads = np.array([c.area * max(c.max_penetration, settings.contact_threshold) for c in contacts])
    if loads.sum() > 0:
        for c, l in zip(contacts, loads / loads.sum()):
            c.load_share = float(l)

    max_pen = max((c.max_penetration for c in contacts), default=0.0)
    area_left = sum(c.area for c in contacts if c.side == "esquerdo")
    area_right = sum(c.area for c in contacts if c.side == "direito")
    acc = penetration_accuracy(max_pen, settings.target_penetration) if contacts else 0.0
    cov = min(len(contacts), settings.ideal_contact_count) / settings.ideal_contact_count
    score = 100.0 * acc * cov
    report = OcclusionReport(
        max_penetration=max_pen,
        contact_area=area_left + area_right,
        contact_area_left=area_left,
        contact_area_right=area_right,
        contact_count=len(contacts),
        load_balance_left=float(sum(c.load_share for c in contacts if c.side == "esquerdo")),
        penetration_accuracy=acc,
        contact_coverage=cov,
        quality_score=score,
        quality_band=quality_band(score),
        contacts=sorted(contacts, key=lambda c: -c.max_penetration),
    )
    return report, fields


def load_density(mesh: trimesh.Trimesh, contacts: list[Contact], settings: AnalysisSettings,
                 spread: float = 1.0) -> np.ndarray:
    """Carga por área (relativa) em cada vértice.

    Cada contato distribui sua fração de carga por um núcleo gaussiano em volta do centróide.
    O raio parte do raio equivalente da área do contato e cresce com a raiz cúbica da
    profundidade e com `spread` (o "quanto da força" aplicada). A integral de cada núcleo é
    igual à fração de carga, então contatos sobrepostos somam.
    """
    areas = vertex_areas(mesh)
    density = np.zeros(len(mesh.vertices))
    tree = cKDTree(mesh.vertices)
    for c in contacts:
        if c.load_share <= 0:
            continue
        depth = max(c.max_penetration, settings.contact_threshold)
        base_r = max(0.3, np.sqrt(c.area / np.pi) * 0.6)
        r = base_r * spread * np.cbrt(depth / max(settings.target_penetration, 1e-6))
        near = tree.query_ball_point(c.centroid, 3 * r)
        if not near:
            continue
        near = np.asarray(near)
        d = np.linalg.norm(mesh.vertices[near] - c.centroid, axis=1)
        k = np.exp(-(d / r) ** 2)
        mass = (k * areas[near]).sum()
        if mass > 0:
            density[near] += c.load_share * k / mass
    return density

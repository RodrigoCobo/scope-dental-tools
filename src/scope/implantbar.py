"""Barra sobre implantes: separa uma prótese fixa em barra e supraestrutura.

São duas fases: `design` faz o desenho da barra (uma malha que pode ser esculpida) e `separate` corta a prótese por ele.
O desenho é um campo de distância numa grade, no referencial do eixo de inserção (Z = para a oclusal). Um ponto é da
barra quando está dentro da margem (afinando para cima), abaixo da altura pedida e a pelo menos a espessura mínima
da superfície de fora; em volta de cada implante, um cone garante parede e conexão intacta. No corte, o
desenho é preenchido para baixo ao longo do eixo, então a supraestrutura sempre sai da barra sem retenção. As peças saem de um corte exato da malha
original: as conexões e os dentes ficam como vieram, só as paredes novas são criadas."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import trimesh

UNDERSIDE = -0.6  # componente Z da normal: abaixo disto a face olha para a gengiva
MAX_CELLS = 9_000_000
COLLAR = 1.0  # mm da conexão que ficam com a barra; a supraestrutura acaba logo acima
MILL_BAR = 0.7  # mm: corpo mais fino que isto é arriscado de fresar; o usuário pode baixar, com aviso
MILL_COPING = 0.4  # mm: o mesmo para a coifa sobre um preparo
MILL_EDGE = 0.3  # mm: o mesmo para a borda fina na margem
EDGE_TIP = 0.05  # mm da borda na própria margem: some à vista, mas o contorno sai inteiro
FADE = 0.6  # mm em que a ponta de uma ranhura vai a zero
LENS = 0.15  # mm acima da parede em que a covinha ainda corta
MARGIN_RAMP = 1.0  # mm acima da margem em que o espaço de cimento vai do valor da margem ao valor cheio


class BarError(ValueError):
    """Problema que o usuário pode resolver; `key` é a chave do texto da tela."""

    def __init__(self, key: str, **values):
        super().__init__(key)
        self.key, self.values = key, values


@dataclass
class Implant:
    base: np.ndarray  # centro da conexão, no lado da gengiva
    axis: np.ndarray  # unitário, para a oclusal
    base_radius: float  # raio que cobre a conexão
    top_radius: float  # raio no alto do cone
    height: float = 4.0
    tooth: int = 0  # número do dente (FDI); 0: não informado


@dataclass
class Settings:
    height: float = 4.0
    taper: float = 6.0  # graus por lado: quanto a barra afina para cima
    edge_width: float = 0.5  # borda fina junto da margem
    edge_height: float = 0.3
    rounding: float = 0.4  # raio do canto de cima
    heights: tuple = ()  # altura a mais em pontos da barra: (ponto, mm); com `flat`, os pontos por onde o plano passa
    flat: bool = False  # topo num plano só; senão, ele acompanha o relevo da gengiva
    min_thickness: float = 0.7
    coping: float = 0.5  # sobre dentes: espessura da coifa da barra por cima de cada preparo
    bar_thickness: float = 0.7  # menor espessura do corpo da barra, também em volta do parafuso e no fundo das ranhuras
    respect: bool = True  # a barra recua para manter a parede; senão, a prótese é engrossada (`thicken`)
    cement: float = 0.10
    margin_cement: float = 0.03
    grooves: bool = False  # retenção para o cimento, cavada na barra: ranhuras em volta dela…
    dots: bool = False  # …ou covinhas redondas
    dot_size: float = 0.8  # diâmetro de cada uma
    groove_depth: float = 0.15
    groove_step: float = 1.2
    voxel: float = 0.15


@dataclass
class Result:
    bar: trimesh.Trimesh
    top: trimesh.Trimesh
    cutter: trimesh.Trimesh
    thickness: float  # menor parede da supraestrutura em volta da barra (mm); nan sem parede medida
    implant_thickness: float  # a mesma parede junto dos implantes, onde o cone manda
    bar_parts: int
    top_parts: int
    warnings: list = field(default_factory=list)
    design: trimesh.Trimesh | None = None
    retention: float = 0.0  # mm³ que ainda prendem ao tirar a supraestrutura pelo eixo (conferido nas peças prontas)
    bar_thickness: float = float("nan")  # menor espessura da barra pronta, acima da borda fina (mm)
    coping: float = float("nan")  # sobre dentes: menor espessura da coifa sobre os preparos (mm)
    cache: object = None  # campo do corte, para refazer a retenção e o cimento sem recomeçar (`refinish`)
    plain: trimesh.Trimesh | None = None  # a barra sem a retenção, com a malha densa (`Retention`)


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def frame(axis) -> np.ndarray:
    """Rotação 3×3 que leva `axis` para +Z."""
    return trimesh.geometry.align_vectors(unit(axis), [0, 0, 1])[:3, :3]


def prepare(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Malha fechada e orientada, pronta para o corte exato."""
    m = mesh.copy()
    m.merge_vertices()
    if not m.is_watertight:  # antes de limpar: tirar um triângulo sem área abriria a malha
        m = _stitch(m)
    if not m.is_watertight:
        lines = finish_lines(m)
        m.update_faces(m.nondegenerate_faces())
        m.update_faces(m.unique_faces())
        m.remove_unreferenced_vertices()
        m = set_finish(m if m.is_watertight else _stitch(m), lines)
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
    if not m.is_watertight:
        m = set_finish(_cap(m), finish_lines(m))
    trimesh.repair.fix_normals(m)
    if not m.is_watertight:
        raise BarError("implantbar.err.open")
    if m.volume < 0:
        m.invert()
    return set_finish(_refine(m), finish_lines(m))


def finish_lines(mesh) -> list[np.ndarray]:
    """Término de cada preparo, exato: a borda das cascas soltas que o CAD salvou, ou a do constructionInfo."""
    q = mesh.metadata.get("finish")
    return [] if q is None else [q[q[:, 3] == i, :3] for i in np.unique(q[:, 3])]


def set_finish(mesh, lines):
    """Guarda os términos na malha: uma tabela x, y, z, número da linha."""
    if len(lines):
        mesh.metadata["finish"] = np.vstack([np.column_stack([q, np.full(len(q), i)]) for i, q in enumerate(lines)])
    return mesh


def _loops(m) -> list[np.ndarray]:
    """Contornos abertos da malha, no sentido em que as faces percorrem a borda."""
    e = m.edges
    key = np.sort(e, axis=1)
    _, inv, n = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    free = e[n[inv.ravel()] == 1]
    after = {}
    for a, b in free:
        after.setdefault(int(a), []).append(int(b))
    out = []
    while after:
        first = next(iter(after))
        ring, at = [first], first
        while at in after:
            nxt = after[at].pop()
            if not after[at]:
                del after[at]
            if nxt == first:
                break
            ring.append(nxt)
            at = nxt
        if len(ring) >= 3:
            out.append(np.array(ring))
    return out


def _stitch(m, reach=0.6):
    """Costura cascas soltas: o CAD salva a face de fora e o interior de cada coroa separados, encostados na margem."""
    from scipy.spatial import cKDTree
    rings = _loops(m)
    v = m.vertices
    new, used, lines = [], set(), []
    for i, a in enumerate(rings):
        if i in used:
            continue
        best = (reach, -1)
        for j, b in enumerate(rings):
            if j > i and j not in used:
                d = max(np.percentile(cKDTree(v[b]).query(v[a])[0], 95), np.percentile(cKDTree(v[a]).query(v[b])[0], 95))
                best = min(best, (d, j))
        if best[1] < 0:
            continue
        used |= {i, best[1]}
        lines.append(np.array(v[min(a, rings[best[1]], key=len)]))  # a casca encostada na margem: é o término do dente
        b = rings[best[1]][::-1]  # as duas bordas correm em sentidos contrários
        k = int(cKDTree(v[b]).query(v[a[0]])[1])
        b = np.roll(b, -k)
        x, y, na, nb = 0, 0, len(a), len(b)
        while x < na or y < nb:  # avança do lado da diagonal mais curta
            a0, b0, a1, b1 = a[x % na], b[y % nb], a[(x + 1) % na], b[(y + 1) % nb]
            if y >= nb or (x < na and np.linalg.norm(v[a1] - v[b0]) <= np.linalg.norm(v[b1] - v[a0])):
                new.append([a1, a0, b0]); x += 1
            else:
                new.append([a0, b0, b1]); y += 1
    if not new:
        return m
    return set_finish(trimesh.Trimesh(v, np.vstack([m.faces, new]), process=False), lines)


def _cap(m):
    """Fecha o que sobrou aberto: tira faces de arestas com mais de duas faces e tampa cada furo com um leque."""
    k = np.sort(m.edges, axis=1)
    _, inv, n = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    bad = (n[inv.ravel()] > 2).reshape(-1, 3).any(axis=1)
    m = trimesh.Trimesh(m.vertices, m.faces[~bad], process=False, metadata=m.metadata)
    m.remove_unreferenced_vertices()
    v, f = [m.vertices], [m.faces]
    at = len(m.vertices)
    for ring in _loops(m):
        c = m.vertices[ring].mean(axis=0)
        v.append(c[None]); nxt = np.roll(ring, -1)
        f.append(np.column_stack([nxt, ring, np.full(len(ring), at)]))
        at += 1
    out = trimesh.Trimesh(np.vstack(v), np.vstack(f), process=False, metadata=m.metadata)
    out.merge_vertices()
    return out


def _refine(m, edge=0.6, most=900_000):
    """Divide os triângulos grandes, sem mudar a forma: os pincéis e o engrossar precisam de vértices para mover."""
    if np.percentile(m.edges_unique_length, 98) <= edge * 1.5 and m.edges_unique_length.max() < 4 * edge:
        return m
    r = _solid(m).refine_to_length(edge).to_mesh64()
    f = np.asarray(r.tri_verts)
    if not 0 < len(f) <= most:
        return m
    out = trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], f, process=False)
    return out if out.is_watertight else m


# ---------- implantes ----------
def _holes(xy, z, faces, h) -> list[tuple[np.ndarray, float]]:
    """Furos redondos da seção na altura `h`: (centro xy, raio). `xy`, `z`: vértices no referencial girado."""
    import shapely
    up = z[faces] > h
    n = up.sum(1)
    cut = (n == 1) | (n == 2)
    if cut.sum() < 8:
        return []
    f, u = faces[cut], up[cut]
    odd = np.where(n[cut] == 1, u.argmax(1), (~u).argmax(1))  # o vértice sozinho de um lado do plano
    k = np.arange(len(f))
    ends = []
    for o in (1, 2):
        # mesma ordem dos vértices nos dois triângulos da aresta: as pontas saem idênticas e as linhas fecham
        e = np.sort(np.column_stack([f[k, odd], f[k, (odd + o) % 3]]), axis=1)
        w = ((h - z[e[:, 0]]) / (z[e[:, 1]] - z[e[:, 0]]))[:, None]
        ends.append(xy[e[:, 0]] * (1 - w) + xy[e[:, 1]] * w)
    seg = np.stack(ends, axis=1)
    seg = seg[np.any(seg[:, 0] != seg[:, 1], axis=1)]
    polys = shapely.get_parts(shapely.polygonize(shapely.linestrings(seg)))
    rings = shapely.get_rings(polys[shapely.get_num_interior_rings(polys) > 0])
    if not len(rings):
        return []
    p = shapely.polygons(rings)
    area, length = shapely.area(p), shapely.length(p)
    r = np.sqrt(area / np.pi)
    ok = (r >= 0.7) & (r <= 4.0) & (4 * np.pi * area / length ** 2 > 0.72)
    c = shapely.get_coordinates(shapely.centroid(p[ok]))
    return list(zip(c, r[ok].tolist()))


def _channels(mesh, axis, step=0.4) -> list[np.ndarray]:
    """Canais de parafuso que atravessam a peça: linhas (x, y, z, raio) no referencial girado, de baixo para cima."""
    v = mesh.vertices @ frame(axis).T
    xy, z = v[:, :2], v[:, 2]
    open_, done = [], []
    for h in np.arange(z.min() + 0.2, z.max(), step):
        used = set()
        for c, r in _holes(xy, z, mesh.faces, h):
            best = min(((np.linalg.norm(ch[-1][:2] - c), i) for i, ch in enumerate(open_)
                        if i not in used and h - ch[-1][2] < 3 * step), default=(9, -1))
            if best[0] < 0.9:
                used.add(best[1])
                open_[best[1]].append(np.array([*c, h, r]))
            else:
                open_.append([np.array([*c, h, r])])
                used.add(len(open_) - 1)
    for ch in open_:
        ch = np.array(ch)
        if ch[-1, 2] - ch[0, 2] >= 1.8:
            # largo e com teto em cima: é o interior de uma coroa, não um canal de parafuso
            over = z[np.linalg.norm(xy - ch[-1, :2], axis=1) < 0.7]
            if np.median(ch[len(ch) // 2:, 3]) > 1.6 and len(over) and over.max() > ch[-1, 2] + 0.2:
                continue
            done.append(ch)
    return done


def _bores(mesh, axis, implants) -> list[tuple]:
    """Canais de parafuso como retas: (centro, direção para a oclusal, alturas nela, raios). São procurados na direção dos
    implantes, porque o eixo de inserção pode estar inclinado; cada um segue o próprio rumo até sair da peça."""
    look = [unit(np.mean([im.axis for im in implants], axis=0))] if implants else []
    look += [im.axis for im in implants if im.axis @ look[0] < 0.985] + [unit(axis)]
    out = []
    for a in look:
        R = frame(a)
        for ch in _channels(mesh, a):
            p = ch[:, :3] @ R
            top = p[len(p) // 3:] if len(p) >= 9 else p  # embaixo é a conexão; o rumo é o do canal
            c = top.mean(0)
            d = np.linalg.svd(top - c)[2][0]
            d = d if d @ a > 0 else -d
            if d @ a < 0.8:
                d = a
            if any(np.linalg.norm(np.cross(c - q, u)) < 1.0 and d @ u > 0.95 for q, u, _s, _r in out):
                continue
            s = (p - c) @ d
            k = np.argsort(s)
            out.append((c, d, s[k], ch[k, 3]))
    return out


def find_axis(mesh: trimesh.Trimesh) -> np.ndarray:
    """Eixo oclusal provável: a direção com mais canais; a conexão (mais larga) fica embaixo."""
    _, vecs = np.linalg.eigh(np.cov(mesh.vertices.T))
    best, axis = -1.0, np.array([0.0, 0.0, 1.0])
    for a in (np.array([0.0, 0, 1]), np.array([0.0, 1, 0]), np.array([1.0, 0, 0]), *vecs.T):
        chans = _channels(mesh, a, 0.6)
        score = sum(c[-1, 2] - c[0, 2] for c in chans)
        if score > best * 1.15 + 0.1:
            flare = sum(c[:3, 3].mean() - c[-3:, 3].mean() for c in chans)
            best, axis = score, (a if flare >= -0.05 * len(chans) else -a)
    if best <= 0:  # sobre dentes: o lado por onde se veem os interiores mais fundos
        for a in (np.array([0.0, 0, 1]), vecs[:, 0]):
            for d in (a, -a):
                R = frame(d)
                v = mesh.vertices @ R.T
                xs, ys = _grid(v[:, :2], 0.4, 1.0)
                zb, _ = _underside(v, mesh.faces, mesh.face_normals @ R.T, xs, ys)
                pit, low, _l = _preps(zb, xs, ys, finish_lines(mesh), R)
                score = float((zb - low)[pit].sum())
                if score > best * 1.15 + 0.1:
                    best, axis = score, d
    return unit(axis)


def _implant(mesh, R, ch) -> Implant:
    low = ch[ch[:, 2] <= ch[0, 2] + 4.5]
    c = low[:, :3].mean(0)
    d = np.linalg.svd(low[:, :3] - c)[2][0] if len(low) >= 4 else np.array([0, 0, 1.0])
    d = d if d[2] > 0 else -d
    if d[2] < 0.75:
        d = np.array([0, 0, 1.0])
    base = c + d * ((ch[0, 2] - c[2]) / d[2])
    # a borda de fora da conexão: o material em volta do furo, logo na base
    v = mesh.vertices @ R.T - base
    s = v @ d
    r = np.linalg.norm(v - s[:, None] * d, axis=1)
    r0 = float(ch[:4, 3].max())
    rim = r[(s > -0.6) & (s < 0.5) & (r > r0 * 0.9) & (r < r0 + 0.6)]
    chan = float(np.median(ch[len(ch) // 2:, 3]))
    return Implant(R.T @ base, unit(R.T @ d), round(max(r0, float(rim.max()) if len(rim) else 0) + 0.3, 2),
                   round(chan + 0.7, 2))


def find_implants(mesh: trimesh.Trimesh, axis) -> list[Implant]:
    R = frame(axis)
    return [_implant(mesh, R, ch) for ch in _channels(mesh, axis)]


def implant_at(mesh: trimesh.Trimesh, axis, point) -> Implant:
    """Implante perto do ponto clicado: o canal achado ali ou, sem canal, um cone vertical a partir da base."""
    R = frame(axis)
    p = R @ np.asarray(point, float)
    near = [(np.linalg.norm(ch[:, :2] - p[:2], axis=1).min(), i, ch) for i, ch in enumerate(_channels(mesh, axis))]
    if near and min(near)[0] < 3.0:
        return _implant(mesh, R, min(near)[2])
    v = mesh.vertices @ R.T
    col = v[np.linalg.norm(v[:, :2] - p[:2], axis=1) < 2.5]
    z = col[:, 2].min() if len(col) else p[2]
    return Implant(R.T @ np.array([p[0], p[1], z]), unit(axis), 2.4, 1.8)


def mean_axis(implants, fallback) -> np.ndarray:
    """Eixo com a menor inclinação máxima até os implantes (centro do menor cone que contém todos)."""
    if not implants:
        return unit(fallback)
    a = np.array([i.axis for i in implants])
    c = unit(a.sum(0))
    for k in range(1, 200):
        c = unit(c + (a[np.argmin(a @ c)] - c) / (k + 1))
    return c


def blocked(im: Implant, axis) -> float:
    """Graus de retenção da conexão para este eixo, que o corte preenche: inclinação além da conicidade do cone."""
    half = np.degrees(np.arctan2(im.base_radius - im.top_radius, max(im.height, 0.1)))
    return max(0.0, float(np.degrees(np.arccos(np.clip(im.axis @ unit(axis), -1, 1))) - half))


# ---------- margem ----------
def _sample_faces(tri, step) -> tuple[np.ndarray, np.ndarray]:
    """Pontos que cobrem os triângulos a cada `step` mm, e o triângulo de cada ponto."""
    out, who = [tri.mean(1)], [np.arange(len(tri))]
    size = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(1)
    n = np.clip(np.ceil(size / step).astype(int), 1, 60)
    for k in np.unique(n):
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        ok = a + b <= k
        w = np.column_stack([k - a[ok] - b[ok], a[ok], b[ok]]) / k
        i = np.nonzero(n == k)[0]
        out.append(np.einsum("pk,tkd->tpd", w, tri[i]).reshape(-1, 3))
        who.append(np.repeat(i, len(w)))
    return np.vstack(out), np.concatenate(who)


def _underside(verts, faces, normals, xs, ys):
    """Altura da primeira superfície vista de baixo, em cada coluna da grade (nan: sem material), e Z da normal."""
    n = np.full((len(xs), len(ys)), np.nan)
    zb = np.full_like(n, np.nan)
    down = np.nonzero(normals[:, 2] < 0)[0]
    if len(down):
        h = xs[1] - xs[0]
        p, who = _sample_faces(verts[faces[down]], h * 0.6)
        ij = np.clip(np.rint((p[:, :2] - [xs[0], ys[0]]) / h).astype(int), 0, [len(xs) - 1, len(ys) - 1])
        order = np.argsort(-p[:, 2])  # a mais baixa escreve por último
        ij = tuple(ij[order].T)
        zb[ij] = p[order, 2]
        n[ij] = normals[down[who[order]], 2]
    return zb, n


def _preps(zb, xs, ys, lines, R):
    """Interior de cada coroa na grade: dentro da linha de término, quando ela é conhecida; senão, pela forma."""
    import shapely
    h = xs[1] - xs[0]
    if not lines:
        return _pits(zb, h)
    lab, low = np.zeros(zb.shape, int), np.array(zb)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    for i, line in enumerate(lines, 1):
        q = line @ R.T
        poly = shapely.Polygon(q[:, :2]).buffer(0)
        if poly.area < 4:
            continue
        k = shapely.contains_xy(poly, X, Y) & np.isfinite(zb)
        lab[k], low[k] = i, np.median(q[:, 2])
    return lab > 0, low, lab


def _pits(zb, h, deep=1.5):
    """Interior das coroas (prótese sobre dentes): cavidades cercadas pela borda, vistas de baixo. Devolve a máscara, a
    altura de baixo sem elas (o ponto mais alto da borda em volta) e o número de cada uma."""
    import heapq
    from scipy.ndimage import binary_opening, label
    k = max(1, round(0.25 / h))
    q = np.where(np.isfinite(zb), zb, np.inf)
    c = np.pad(q[::k, ::k], 1, constant_values=np.inf)
    low = np.where(np.isinf(c), np.inf, -np.inf)
    n, m = c.shape
    heap = [(-np.inf, a * m + b) for a, b in zip(*np.nonzero(np.isinf(c)))]
    flat, lv = c.ravel().tolist(), low.ravel().tolist()
    while heap:  # inunda de fora para dentro: cada coluna guarda a passagem mais alta até lá
        z, a = heapq.heappop(heap)
        z = -z
        if z < lv[a]:
            continue
        x, y = divmod(a, m)
        for b in ((a - m) if x else -1, (a + m) if x < n - 1 else -1, a - 1 if y else -1, a + 1 if y < m - 1 else -1):
            if b >= 0:
                w = min(z, flat[b])
                if w > lv[b]:
                    lv[b] = w
                    heapq.heappush(heap, (-w, b))
    low = np.array(lv).reshape(c.shape)[1:-1, 1:-1]
    low = np.repeat(np.repeat(low, k, 0), k, 1)[:q.shape[0], :q.shape[1]]
    ok = np.isfinite(zb)
    # o fundo passa de `deep`; a parede inclinada em volta dele também é interior
    lab, m = label(binary_opening(ok & (np.where(ok, zb, 0) - np.where(ok, low, 0) > 0.4)))
    keep = [i for i in range(1, m + 1) if (lab == i).sum() * h * h > 6 and np.max((zb - low)[lab == i]) > deep]
    lab = np.where(np.isin(lab, keep), lab, 0)
    return lab > 0, low, lab


def abutments(mesh, axis) -> list[np.ndarray]:
    """Centro do teto de cada preparo: o interior das coroas de uma prótese sobre dentes."""
    R = frame(axis)
    v = mesh.vertices @ R.T
    xs, ys = _grid(v[:, :2], 0.25, 1.0)
    zb, _ = _underside(v, mesh.faces, mesh.face_normals @ R.T, xs, ys)
    pit, _low, lab = _preps(zb, xs, ys, finish_lines(mesh), R)
    out = []
    for i in np.unique(lab[pit]):
        a, b = np.nonzero(lab == i)
        out.append(np.array([xs[a].mean(), ys[b].mean(), np.nanmedian(zb[a, b])]) @ R)
    return out


def tooth_axis(mesh, axis, most=20) -> np.ndarray:
    """Eixo de inserção sobre os dentes: perto do oclusal, o que menos prende nas paredes dos preparos."""
    R = frame(axis)
    v, n = mesh.vertices @ R.T, mesh.face_normals @ R.T
    f = _inner_faces(v, mesh.faces, n, finish_lines(mesh), R)
    if not f.any():
        return unit(axis)
    n, area = n[f], mesh.area_faces[f]
    cost = lambda a: float((area * np.maximum(n @ a, 0)).sum())  # parede virada para cima: retenção  # noqa: E731
    best, bc = np.array([0, 0, 1.0]), cost(np.array([0, 0, 1.0]))
    for step in (4.0, 1.0):
        mid = best
        k = np.arange(-most, most + 1, step) if step > 1 else np.arange(-3, 4, step)
        for a in k:
            for b in k:
                d = unit(mid + [np.tan(np.radians(a)), np.tan(np.radians(b)), 0])
                if d[2] > np.cos(np.radians(most)) and cost(d) + 1e-3 * area.sum() * (1 - d[2]) < bc - 1e-6:
                    best, bc = d, cost(d) + 1e-3 * area.sum() * (1 - d[2])
    return unit(best @ R)


def _fitting(c, n, zb, pit, xs, ys):
    """Faces (centro `c`, normal `n`) do interior das coroas: na frente delas há o vazio do preparo."""
    h = xs[1] - xs[0]
    q = c + 0.4 * n
    i = np.clip(np.rint((q[:, 0] - xs[0]) / h).astype(int), 0, len(xs) - 1)
    j = np.clip(np.rint((q[:, 1] - ys[0]) / h).astype(int), 0, len(ys) - 1)
    return pit[i, j] & (q[:, 2] < zb[i, j] + 0.1)


def _inner_faces(v, faces, normals, lines, R, h=0.25):
    xs, ys = _grid(v[:, :2], h, 1.0)
    zb, _ = _underside(v, faces, normals, xs, ys)
    return _fitting(v[faces].mean(1), normals, zb, _preps(zb, xs, ys, lines, R)[0], xs, ys)


def _grid(v, h, pad):
    lo, hi = v.min(0) - pad, v.max(0) + pad
    return [lo[k] + h * np.arange(int(np.ceil((hi[k] - lo[k]) / h)) + 1) for k in range(len(lo))]


def open_curve(points, spacing=0.25) -> np.ndarray:
    """Curva suave pelos pontos, do primeiro ao último, sem fechar."""
    from scipy.interpolate import CubicSpline
    p = np.asarray(points, float)
    if len(p) < 3:
        return p
    s = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(p, axis=0), axis=1), 1e-6) ** 0.5)]
    n = max(24, int(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / spacing))
    return CubicSpline(s, p, bc_type="natural")(np.linspace(0, s[-1], n))


def closed_curve(points, spacing=0.25) -> np.ndarray:
    """Curva fechada e suave pelos pontos de controle."""
    from scipy.interpolate import CubicSpline
    p = np.asarray(points, float)
    if len(p) < 3:
        return p
    q = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(q, axis=0), axis=1), 1e-6) ** 0.5)]
    dense = CubicSpline(s, q, bc_type="periodic")(np.linspace(0, s[-1], 40 * len(p)))
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    n = max(24, int(d[-1] / spacing))
    t = np.linspace(0, d[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, d, dense[:, k]) for k in range(3)])


def _tooth_margin(mesh, axis, preps, spacing, wall, half=1.9):
    """Margem sobre dentes: uma faixa pelo lado de dentro do arco, que liga os preparos cobrindo parte de cada um; a
    face vestibular fica inteira na supraestrutura."""
    import shapely
    from scipy.ndimage import gaussian_filter
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    R = frame(axis)
    v, h = mesh.vertices @ R.T, 0.25
    n = mesh.face_normals @ R.T
    xs, ys = _grid(v[:, :2], h, 1.0)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    zb, _ = _underside(v, mesh.faces, n, xs, ys)
    pit, _low, lab = _preps(zb, xs, ys, finish_lines(mesh), R)
    ok = np.isfinite(zb)
    out = _outer_faces(v, mesh.faces, n, [], finish_lines(mesh), R)
    room = np.zeros(X.shape)  # distância até a face de fora, na altura em que a barra já tem corpo
    q = np.column_stack([X[ok], Y[ok], zb[ok] + np.where(pit[ok], 0.5, 1.0)])
    tree = cKDTree(_sample_faces(v[mesh.faces[out]], 0.4)[0])
    room[ok] = np.minimum(tree.query(q)[0], np.where(pit[ok], 9, tree.query(q + [0, 0, 1.5])[0]))
    c = np.array([p @ R.T for p in preps])[:, :2]
    # o centro do arco diz qual é o lado de dentro e a ordem dos dentes
    if len(c) > 2:
        mid = np.linalg.lstsq(np.column_stack([2 * c, np.ones(len(c))]), (c ** 2).sum(1), rcond=None)[0][:2]
        far = c.mean(0) - mid
        if np.linalg.norm(far) > 1e-6 and np.linalg.norm(far) < 60:
            ang = np.arctan2(*((c - mid) @ np.array([[-far[1], far[0]], [far[0], far[1]]]).T).T)
        else:
            mid, ang = None, (c - c.mean(0)) @ np.linalg.svd(c - c.mean(0))[2][0]
    else:
        mid, ang = None, (c - c.mean(0)) @ np.linalg.svd(c - c.mean(0))[2][0]
    stops = []
    for k in np.argsort(ang):
        i, j = np.nonzero(lab == lab[tuple(np.rint((c[k] - [xs[0], ys[0]]) / h).astype(int))])
        g = np.column_stack([xs[i], ys[j]])
        d = (mid - c[k]) / np.linalg.norm(mid - c[k]) if mid is not None else np.zeros(2)
        s = (g - c[k]) @ d
        goal = c[k] + d * 0.55 * s.max()
        good = room[i, j] > wall
        g, i, j = (g[good], i[good], j[good]) if good.any() else (g, i, j)
        m = np.argmin(((g - goal) ** 2).sum(1))
        stops.append(i[m] * len(ys) + j[m])
    cost = np.where(ok, 1 + np.where(pit, 12 * np.maximum(1.4 - room, 0) ** 2 + 1, 16 * np.maximum(2.8 - room, 0) ** 2), 200.0)
    if mid is not None:  # puxa para o lado de dentro do arco, deixando a vestibular livre
        r = np.hypot(X - mid[0], Y - mid[1])
        a = np.rint(np.degrees(np.arctan2(Y - mid[1], X - mid[0]))).astype(int) % 360
        near = np.full(360, np.inf)
        np.minimum.at(near, a[ok], r[ok])
        near = np.minimum.reduce([np.roll(near, k) for k in (-2, -1, 0, 1, 2)])
        cost += np.where(ok & ~pit, 0.5 * np.clip(r - np.where(np.isfinite(near[a]), near[a], 0) - half - 1.0, 0, 6), 0)
    idx = np.arange(X.size).reshape(X.shape)
    rows, cols, w = [], [], []
    for a, b, l in ((idx[1:], idx[:-1], 1), (idx[:, 1:], idx[:, :-1], 1), (idx[1:, 1:], idx[:-1, :-1], 2 ** .5),
                    (idx[1:, :-1], idx[:-1, 1:], 2 ** .5)):
        a, b = a.ravel(), b.ravel()
        rows.append(a); cols.append(b); w.append((cost.ravel()[a] + cost.ravel()[b]) * 0.5 * l * h)
    G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(X.size,) * 2).tocsr()
    path = [stops[0]]
    for a, b in zip(stops[:-1], stops[1:]):
        prev = dijkstra(G, directed=False, indices=a, return_predecessors=True)[1]
        leg = [b]
        while leg[-1] != a and prev[leg[-1]] >= 0:
            leg.append(prev[leg[-1]])
        path += leg[::-1][1:]
    line = np.column_stack([X.ravel()[path], Y.ravel()[path]])
    from scipy.ndimage import gaussian_filter1d
    line = gaussian_filter1d(line, 1.0 / h, axis=0, mode="nearest")
    gx, gy = np.gradient(gaussian_filter(np.where(ok, np.minimum(room, 2.6), 0), 0.5 / h), h)
    for _ in range(12):  # onde a prótese é estreita, a linha vai para o meio do material
        a, b = (np.clip(np.rint((line[:, k] - o[0]) / h).astype(int), 0, len(o) - 1) for k, o in ((0, xs), (1, ys)))
        go = np.column_stack([gx[a, b], gy[a, b]]) * (~pit[a, b] & (room[a, b] < 2.4))[:, None]
        line = gaussian_filter1d(line + 0.15 * go, 0.4 / h, axis=0, mode="nearest")
    band = shapely.LineString(line).buffer(half)
    free = _region(gaussian_filter(np.where(room > wall, 1.0, 0.0), 0.3 / h) > 0.5, xs, ys, h)
    shape = band if free is None else shapely.unary_union([band & free, shapely.LineString(line).buffer(0.9)])
    shape = shape.buffer(0.8).buffer(-1.4).buffer(0.6)
    if shape.geom_type != "Polygon":
        shape = max(shape.geoms, key=lambda g: g.area)
    ring = shape.exterior
    k = max(12, int(round(ring.length / spacing)))
    pts = np.array([ring.interpolate(i / k, normalized=True).coords[0] for i in range(k)])
    return snap(mesh, axis, np.column_stack([pts, np.zeros(k)]) @ R, [])


def auto_margin(mesh: trimesh.Trimesh, axis, implants, inset=0.9, spacing=3.0, wall=0.8) -> np.ndarray:
    """Pontos da margem: o contorno do lado da gengiva, recuado para dentro e sem cortar as conexões."""
    import shapely
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    if not implants and len(preps := abutments(mesh, axis)) > 1:
        return _tooth_margin(mesh, axis, preps, spacing, wall)
    R = frame(axis)
    v = mesh.vertices @ R.T
    h = 0.2
    xs, ys = _grid(v[:, :2], h, 1.0)
    zb, nz = _underside(v, mesh.faces, mesh.face_normals @ R.T, xs, ys)
    low = np.isfinite(zb) & (nz < UNDERSIDE)
    pit = np.zeros(low.shape, bool) if implants else _preps(zb, xs, ys, finish_lines(mesh), R)[0]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    for im in implants:
        b = R @ im.base
        low |= np.hypot(X - b[0], Y - b[1]) < im.base_radius
    # logo acima da margem precisa caber a parede da supraestrutura
    from scipy.spatial import cKDTree
    keep = _outer_faces(v, mesh.faces, mesh.face_normals @ R.T, _turned(implants, R), finish_lines(mesh), R)
    near = np.isfinite(zb) & low
    q = np.column_stack([X[near], Y[near], zb[near] + np.where(pit[near], 0.5, 1.2)])
    low[near] &= cKDTree(_sample_faces(v[mesh.faces[keep]], 0.4)[0]).query(q)[0] > wall
    for im in implants:
        b = R @ im.base
        low |= np.hypot(X - b[0], Y - b[1]) < im.base_radius
    d = distance_transform_edt(low) * h - distance_transform_edt(~low) * h
    shape = None
    for k in (inset, inset * 0.6, inset * 0.3):  # peça estreita: recua menos
        poly = _region(gaussian_filter(d, 1.5) > k, xs, ys, h)
        if poly is not None:
            shape = poly
            break
    if shape is None:
        raise BarError("implantbar.err.margin")
    disks = [shapely.Point((R @ im.base)[:2]).buffer(im.base_radius + 0.1) for im in implants]
    # um pedaço só: a barra liga os implantes
    parts = shapely.unary_union([shape, *disks]).buffer(1.4).buffer(-1.4)
    if parts.geom_type != "Polygon":
        parts = max(parts.geoms, key=lambda g: g.area)
    ring = parts.exterior.simplify(0.05)
    n = max(10, int(round(ring.length / spacing)))
    pts = np.array([ring.interpolate(i / n, normalized=True).coords[0] for i in range(n)])
    return snap(mesh, axis, np.column_stack([pts, np.zeros(n)]) @ R, implants)


def _turned(implants, R):
    """Implantes no referencial girado: (base, eixo, implante, raio do canal)."""
    return [(R @ i.base, unit(R @ i.axis), i, max(0.8, i.top_radius - 0.6)) for i in implants]


def _region(mask, xs, ys, h):
    import shapely
    if mask.sum() < 20:
        return None
    ii, jj = np.nonzero(mask)
    boxes = shapely.box(xs[ii] - h * .51, ys[jj] - h * .51, xs[ii] + h * .51, ys[jj] + h * .51)
    u = shapely.unary_union(boxes)
    if u.geom_type != "Polygon":
        u = max(u.geoms, key=lambda g: g.area)
    return u.buffer(0.3).buffer(-0.3)


def snap(mesh, axis, points, implants=()) -> np.ndarray:
    """Assenta os pontos na superfície vista da gengiva, sem mudar a posição vista pelo eixo."""
    R = frame(axis)
    p = np.asarray(points, float) @ R.T
    v = mesh.vertices @ R.T
    down = (mesh.face_normals @ R.T)[:, 2] < -0.1
    c = v[mesh.faces[down]].mean(1)
    from scipy.spatial import cKDTree
    tree = cKDTree(c[:, :2])
    out = p.copy()
    for i, q in enumerate(p):
        near = tree.query_ball_point(q[:2], 0.6) or [int(tree.query(q[:2])[1])]
        out[i, 2] = c[near, 2].min()
    return out @ R


# ---------- corte ----------
def _signed_polygon(poly, X, Y):
    """Distância com sinal até o contorno (positiva dentro)."""
    import shapely
    pts = shapely.points(X.ravel(), Y.ravel())
    d = shapely.distance(pts, poly.exterior)
    return np.where(shapely.contains_xy(poly, X.ravel(), Y.ravel()), d, -d).reshape(X.shape)


def _outer_faces(verts, faces, normals, implants, lines=(), R=np.eye(3)) -> np.ndarray:
    """Faces da superfície de fora: sem o lado da gengiva e sem as paredes dos canais e conexões."""
    c = verts[faces].mean(1)
    keep = normals[:, 2] > UNDERSIDE
    if not implants:
        from scipy.ndimage import distance_transform_edt
        h = 0.25
        xs, ys = _grid(verts[:, :2], h, 1.0)
        zb, _ = _underside(verts, faces, normals, xs, ys)
        keep &= ~_fitting(c, normals, zb, _preps(zb, xs, ys, lines, R)[0], xs, ys)
        # a rampa íngreme de um pôntico também é lado da gengiva: vista de baixo e longe do contorno da peça
        i, j = (np.clip(np.rint((c[:, k] - o[0]) / h).astype(int), 0, len(o) - 1) for k, o in ((0, xs), (1, ys)))
        deep = distance_transform_edt(np.isfinite(zb)) * h
        keep &= ~((normals[:, 2] < 0.1) & (deep[i, j] > 1.2) & (np.abs(c[:, 2] - zb[i, j]) < 0.8))
    for base, d, im, rc in implants:
        q = c - base
        s = q @ d
        r = np.linalg.norm(q - s[:, None] * d, axis=1)
        nd = normals @ d
        radial = np.einsum("ij,ij->i", normals, q - s[:, None] * d) / np.maximum(r, 1e-6)
        keep &= ~((r < rc + 0.3) | ((r < im.base_radius) & (s < 1.0)) | ((r < rc + 1.6) & (radial < -0.5) & (abs(nd) < .8)))
    if not keep.any():
        raise BarError("implantbar.err.margin")
    return keep


def _distance(samples, xs, ys, zs, h) -> np.ndarray:
    """Distância de cada ponto da grade à amostra mais próxima (exata até a amostra, não até o voxel)."""
    from scipy.ndimage import distance_transform_edt
    shape = (len(xs), len(ys), len(zs))
    o = np.array([xs[0], ys[0], zs[0]])
    ijk = np.rint((samples - o) / h).astype(int)
    ok = np.all((ijk >= 0) & (ijk < shape), axis=1)
    ijk, s = ijk[ok], samples[ok]
    off = np.linalg.norm(o + ijk * h - s, axis=1)
    order = np.argsort(-off)  # fica no voxel a amostra mais perto do centro
    empty = np.ones(shape, bool)
    owner = np.zeros(shape, np.int32)
    empty[tuple(ijk[order].T)] = False
    owner[tuple(ijk[order].T)] = order
    idx = distance_transform_edt(empty, return_distances=False, return_indices=True)
    who = owner[idx[0], idx[1], idx[2]]
    d = np.zeros(shape, np.float32)
    for k, ax in enumerate((xs, ys, zs)):
        sh = [1, 1, 1]
        sh[k] = -1
        d += (ax.reshape(sh).astype(np.float32) - s[:, k].astype(np.float32)[who]) ** 2
    return np.sqrt(d)


def _surface(field_, xs, ys, zs, h) -> trimesh.Trimesh:
    """Isosuperfície zero (negativo = dentro), fechada nas bordas da grade."""
    import pyvista as pv
    f = np.pad(field_, 1, constant_values=float(h))
    g = pv.ImageData(dimensions=f.shape, spacing=(h, h, h), origin=(xs[0] - h, ys[0] - h, zs[0] - h))
    s = g.contour([0.0], scalars=f.ravel(order="F"), method="flying_edges", compute_normals=False).triangulate()
    if s.n_cells == 0:
        raise BarError("implantbar.err.empty")
    m = trimesh.Trimesh(np.asarray(s.points, float), s.faces.reshape(-1, 4)[:, 1:], process=True)
    m.update_faces(m.nondegenerate_faces())
    trimesh.repair.fix_normals(m)
    if m.volume < 0:
        m.invert()
    return m


def _solid(m: trimesh.Trimesh):
    import manifold3d as mf
    s = mf.Manifold(mf.Mesh64(np.array(m.vertices, np.float64, order="C"), np.array(m.faces, np.uint64, order="C")))
    if s.status() != mf.Error.NoError or s.is_empty():
        raise BarError("implantbar.err.open")
    return s


def _pieces(solid, min_volume=0.3) -> tuple[trimesh.Trimesh, int]:
    parts = [p for p in solid.decompose() if p.volume() > min_volume]
    if not parts:
        raise BarError("implantbar.err.empty")
    ms = []
    for p in parts:
        r = p.to_mesh64()
        ms.append(trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=False))
    return trimesh.util.concatenate(ms) if len(ms) > 1 else ms[0], len(ms)


def _for_file(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Peça que continua fechada no STL: ele grava em precisão simples, e vértices quase iguais virariam um só e
    abririam furos. Os que coincidem se afastam um décimo de mícron por vez; o resto, como a conexão, não se move."""
    r = _solid(m).simplify(1e-3).to_mesh64()
    v, f = np.array(r.vert_properties, float)[:, :3], np.asarray(r.tri_verts)
    rng = np.random.default_rng(0)
    for k in range(20):
        _u, first, inv = np.unique(v.astype(np.float32), axis=0, return_index=True, return_inverse=True)
        same = first[inv.ravel()] != np.arange(len(v))
        if not same.any():
            break
        v[same] += rng.uniform(-1e-4, 1e-4, (int(same.sum()), 3))
    return trimesh.Trimesh(v, f, process=False)


class _Case:
    """Tudo o que o desenho e o corte medem na prótese: grade, altura da gengiva, superfície de fora e implantes."""

    def __init__(self, mesh, axis, implants, margin, st: Settings, shape=None):
        import shapely
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        if len(margin) < 3:
            raise BarError("implantbar.err.margin")
        self.R = R = frame(axis)
        self.v = v = mesh.vertices @ R.T
        self.faces, self.normals = mesh.faces, mesh.face_normals @ R.T
        poly = shapely.Polygon((closed_curve(margin) @ R.T)[:, :2])
        if not poly.is_valid:
            raise BarError("implantbar.err.cross")
        self.line = closed_curve(margin, 0.1) @ R.T
        self.imps = _turned(implants, R)
        self.channels = _channels(mesh, axis)
        self.h = h = max(st.voxel, float((np.prod(np.ptp(v, axis=0) + 2.0) / MAX_CELLS) ** (1 / 3)))
        if shape is None:
            self.xs, self.ys, self.zs = _grid(v, h, 1.0)
        else:  # corte: basta a região da barra, até embaixo da peça
            w = shape.vertices @ R.T
            self.xs, self.ys, self.zs = _grid(np.vstack([w, [*w.mean(0)[:2], v[:, 2].min()]]), h, 1.0)
        self.X, self.Y = X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.inside = _signed_polygon(poly, X, Y)
        # altura da gengiva dentro da margem, suave e sem as conexões
        zb, _ = _underside(v, self.faces, self.normals, self.xs, self.ys)
        ok = np.isfinite(zb) & (self.inside > -0.3)
        for b, _d, im, _rc in self.imps:
            ok &= np.hypot(X - b[0], Y - b[1]) > im.base_radius + 0.2
        if ok.sum() < 10:
            raise BarError("implantbar.err.margin")
        self.pit = np.zeros(X.shape, bool)
        self.zb = zb
        if not implants:
            from scipy.ndimage import binary_dilation
            full = _preps(zb, self.xs, self.ys, finish_lines(mesh), R)[0]
            self.pit = full.copy()
            self.pit &= self.inside > -1.0
            if self.pit.any():
                self.near_pit = binary_dilation(self.pit, iterations=max(1, round(0.5 / h)))
                self.around = binary_dilation(self.pit, iterations=max(1, round(1.0 / h)))  # filete com a coifa
                ok &= ~self.near_pit
                f = self.faces[_fitting(v[self.faces].mean(1), self.normals, zb, full, self.xs, self.ys)]
                self.fit = _distance(_sample_faces(v[f], h * 0.6)[0], *_grid(v, h, 1.0), h) if shape is None else None
                if shape is None:
                    self.fit = np.where(self.inside[:, :, None] > 0, self.fit, 9).astype(np.float32)
        if ok.sum() < 10:
            raise BarError("implantbar.err.margin")
        idx = distance_transform_edt(~ok, return_distances=False, return_indices=True)
        self.zm = gaussian_filter(zb[idx[0], idx[1]], 0.8 / h)
        self.up = (self.zs[None, None, :] - self.zm[:, :, None]).astype(np.float32)
        keep = _outer_faces(v, self.faces, self.normals, self.imps, finish_lines(mesh), R)
        self.outer = _sample_faces(v[self.faces[keep]], h * 0.6)[0]

    _FLAT = ("X", "Y", "inside", "zb", "zm", "pit", "near_pit", "around", "_half", "_away")
    _DEEP = ("up", "fit", "_gum")

    def part(self, i, j, k):
        """O mesmo caso só no pedaço [i, j, k] da grade (sem copiar)."""
        from copy import copy
        p = copy(self)
        p.xs, p.ys, p.zs = self.xs[i], self.ys[j], self.zs[k]
        for name in self._FLAT + self._DEEP:
            a = getattr(self, name, None)
            if a is not None:
                setattr(p, name, a[i, j] if name in self._FLAT else a[i, j, k])
        p._cones = None
        return p

    def edge(self, st: Settings):
        """Altura da borda em cada coluna: quase nada na margem, `edge_height` onde a parede começa. A barra morre em
        ponta na gengiva, sem degrau."""
        tip = min(EDGE_TIP, st.edge_height)
        return tip + (st.edge_height - tip) * np.clip(self.inside / max(st.edge_width, 0.1), -0.3, 1)

    def lip(self, st: Settings):
        """Borda fina: o que está dentro da margem e perto da gengiva (medido da superfície, não da grade)."""
        if getattr(self, "_gum", None) is None:
            c = self.v[self.faces].mean(1)
            i, j = (np.clip(np.rint((c[:, k] - a[0]) / self.h).astype(int), 0, len(a) - 1)
                    for k, a in ((0, self.xs), (1, self.ys)))
            ok = (self.normals[:, 2] < -0.3) & (self.inside[i, j] > -1) & (np.abs(c[:, 2] - self.zm[i, j]) < 1.5)
            for b, d, im, _rc in self.imps:  # as conexões já são da barra
                q = c - b
                ok &= np.linalg.norm(q - (q @ d)[:, None] * d, axis=1) > im.base_radius
            f = self.faces[ok]
            self._gum = _distance(_sample_faces(self.v[f], self.h * 0.5)[0], *self.grid)
        return _smax(-self.inside[:, :, None].astype(np.float32), self._gum - self.edge(st)[:, :, None].astype(np.float32), 0.12)

    def slope(self):
        """Quanto a altura pelo eixo cresce onde a gengiva é inclinada, para a cinta ter a mesma espessura."""
        from scipy.ndimage import gaussian_filter
        gx, gy = np.gradient(gaussian_filter(self.zm, 0.4 / self.h), self.h)
        return np.clip(np.sqrt(1 + gaussian_filter(gx * gx + gy * gy, 0.6 / self.h)), 1, 2.5)

    def foot(self, st: Settings):
        """Campo da borda junto da margem: segue a gengiva na altura de `edge` e passa da margem, porque quem dá o
        contorno é `wall`. Sem quinas a grade não a serrilha. (campo, raio do filete com o corpo)"""
        from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
        from scipy.spatial import cKDTree
        h, line = self.h, self.line
        zm = gaussian_filter(self.zm, 0.4 / h)
        k = np.column_stack([(line[:, 0] - self.xs[0]) / h, (line[:, 1] - self.ys[0]) / h]).T
        # a altura média da gengiva não passa bem pela margem: ali vale a linha, alisada
        off = gaussian_filter1d(line[:, 2] - map_coordinates(zm, k, order=1, mode="nearest"), 8, mode="wrap")
        d, i = cKDTree(line[:, :2]).query(np.column_stack([self.X.ravel(), self.Y.ravel()]), workers=-1)
        near = (off[i] * np.exp(-(d / 1.0) ** 2)).reshape(zm.shape)
        slope = self.slope()
        top = zm + gaussian_filter(near, 0.25 / h) + self.edge(st) * slope
        f = (self.zs[None, None, :] - top[:, :, None]) / slope[:, :, None]
        return np.maximum(f, -self.inside[:, :, None] - 0.8).astype(np.float32), min(0.7, st.edge_width * 1.4)

    def wall(self, grow=0.0):
        """Sólido reto pelo eixo com o contorno exato da margem (`grow`: folga para fora)."""
        import manifold3d as mf
        import shapely
        poly = shapely.Polygon(self.line[:, :2]).buffer(grow)
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        low, high = float(self.zs[0]) - 1, float(self.zs[-1]) + 1
        ring = np.array(poly.exterior.coords)[:-1]
        return mf.Manifold.extrude(mf.CrossSection([ring], mf.FillRule.NonZero), high - low).translate([0, 0, low])

    def cutter(self, body, full, grow=0.0):
        """Sólido do corte: `full` (corpo com a borda) dentro da margem; fora dela, só o que o corpo tem ali (cones)."""
        out = _solid(self.surface(full)) ^ self.wall(grow)
        rest = _solid(self.surface(body)) - self.wall(grow - 0.03)
        return out + rest if rest.volume() > 1e-3 else out

    def add_copings(self, f, st: Settings, blend=0.6):
        """Sobre dentes: coifa de espessura `coping` por cima de cada preparo; o corpo alto fica só entre eles."""
        if not self.pit.any() or getattr(self, "fit", None) is None:
            return f
        f = _smax(f, self.away()[:, :, None] - np.float32(st.coping), 0.3)
        return _smin(f, self.shell(st.coping), blend)

    def away(self):
        """Distância até a borda dos preparos em cada coluna (positiva dentro deles)."""
        if getattr(self, "_away", None) is None:
            from scipy.ndimage import distance_transform_edt
            out = distance_transform_edt(~self.pit) - distance_transform_edt(self.pit)
            self._away = (-out * self.h).astype(np.float32)
        return self._away

    def shell(self, wall):
        """Casca de `wall` mm sobre o interior das coroas, até a margem."""
        return _smax(self.fit - np.float32(wall), np.float32(0.1) - self.inside[:, :, None].astype(np.float32), 0.2)

    def half(self):
        """Meia largura da barra em cada coluna: o raio do maior círculo dentro da margem perto dali (os cantos
        seguem o corpo ao lado; senão a parede não inclinaria neles e sobraria um bico)."""
        if getattr(self, "_half", None) is None:
            from scipy.ndimage import gaussian_filter, maximum_filter
            d, h = self.inside, self.h
            out = np.maximum(d, 0).copy()
            I, J = np.nonzero((d > 0.3) & (d >= maximum_filter(d, 3) - 0.3 * h))
            for i, j in zip(I, J):
                n = int(1.6 * d[i, j] / h)
                a, b = max(i - n, 0), max(j - n, 0)
                w = out[a:i + n + 1, b:j + n + 1]
                y, x = np.ogrid[a - i:a - i + w.shape[0], b - j:b - j + w.shape[1]]
                np.maximum(w, np.where(x * x + y * y <= n * n, d[i, j], 0), out=w)
            self._half = gaussian_filter(out, 0.5 / h).astype(np.float32)
        return self._half

    def inset(self, st: Settings):
        """Quanto a parede entra em cada altura: a borda mais a inclinação, sem deixar o corpo mais fino que o mínimo."""
        lean = np.float32(np.tan(np.radians(st.taper)))
        most = np.maximum(self.half() - np.float32(st.bar_thickness / 2 + 0.1), 0)[:, :, None]
        return _smin(np.float32(st.edge_width) + np.maximum(self.up, 0) * lean, most, 0.1)

    def rings(self):
        """Canal do parafuso em cada cone: (base, eixo, altura do cone, raio do canal)."""
        if getattr(self, "_rings", None) is None:
            self._rings = []
            for ch in self.channels:
                for b, d, im, _rc in self.imps:
                    q = ch[:, :3] - b
                    s = q @ d
                    near = (np.linalg.norm(q - s[:, None] * d, axis=1) < 1.0) & (s > -1) & (s < im.height + 0.5)
                    top = near & (s > COLLAR)
                    r = float(np.percentile(ch[top][:, 3], 80)) if near.sum() >= 2 and top.any() else 0.0
                    if r and r <= im.base_radius:
                        self._rings.append((b, d, im.height, r))
        return self._rings

    def _window(self, b, d, r, height):
        """Colunas que um cilindro de raio `r` alcança, dali para baixo: (fatias, distância ao eixo, posição nele)."""
        r = r + abs(d[:2]).max() * (height + np.ptp(self.zs)) + 1.0
        i = slice(*np.searchsorted(self.xs, [b[0] - r, b[0] + r]))
        j = slice(*np.searchsorted(self.ys, [b[1] - r, b[1] + r]))
        if i.start >= i.stop or j.start >= j.stop:
            return None
        x, y = (self.X[i, j] - b[0]).astype(np.float32)[:, :, None], (self.Y[i, j] - b[1]).astype(np.float32)[:, :, None]
        z = (self.zs - b[2]).astype(np.float32)[None, None, :]
        d = d.astype(np.float32)
        s = x * d[0] + y * d[1] + z * d[2]
        return (i, j), np.sqrt(np.maximum(x * x + y * y + z * z - s * s, 0)), s

    def add_rings(self, f, wall):
        """Material em volta do canal do parafuso, até a altura de cada cone: `wall` mm do furo para fora."""
        for b, d, height, r in self.rings():
            w = self._window(b, d, r + wall + 0.12, height)
            if w is not None:
                at, away, s = w
                ring = np.maximum(away - np.float32(r + wall + 0.12), s - np.float32(height))
                f[at] = np.minimum(f[at], _fill_down(ring))
        return f

    @property
    def grid(self):
        return self.xs, self.ys, self.zs, self.h

    def surface(self, f):
        return _surface(f, *self.grid)

    def add_cones(self, f, blend=0.0):
        """Une os cones, preenchidos para baixo: a conexão inteira fica com a barra e um implante inclinado não prende."""
        if getattr(self, "_cones", None) is None:  # não dependem das medidas da barra
            self._cones = []
            for b, d, im, _rc in self.imps:
                w = self._window(b, d, max(im.base_radius, im.top_radius), im.height)
                if w is None:
                    continue
                at, r, s = w
                k = np.float32((im.top_radius - im.base_radius) / max(im.height, 0.5))
                high = np.float32(im.height)
                cone = np.maximum(r - (np.float32(im.base_radius) + k * np.clip(s, 0, high)), s - high)
                self._cones.append((at, _fill_down(cone)))
        for at, cone in self._cones:
            f[at] = _smin(f[at], cone, blend)
        return f

    def ground(self) -> np.ndarray:
        """Plano médio da gengiva dentro da margem (altura em cada coluna): de onde se mede o topo plano."""
        ok = (self.inside > min(0.5, self.inside.max() * 0.5)) & ~self.pit
        if not ok.any():
            ok = self.inside > 0
        return _plane(self.X[ok], self.Y[ok], self.zm[ok])(self.X, self.Y)

    def heights(self, st: Settings) -> np.ndarray:
        """Altura do topo em cada coluna: a geral mais os ajustes locais, interpolados. Com `flat`, a que leva todas as
        colunas ao mesmo plano, que passa pelos pontos de `heights`."""
        if st.flat:
            if getattr(self, "_level", None) is None:
                self._level = self.ground() - self.zm
            q = np.array([[*(self.R @ np.asarray(p, float))[:2], m] for p, m in st.heights]).reshape(-1, 3)
            more = _plane(*q.T, 0.03)(self.X, self.Y) if len(q) else 0.0
            return np.maximum(self._level + st.height + more, 0.5)
        if not any(abs(m) > 1e-6 for _p, m in st.heights):
            return np.full(self.X.shape, st.height)
        from scipy.interpolate import RBFInterpolator
        from scipy.ndimage import gaussian_filter, map_coordinates
        q = np.array([self.R @ np.asarray(p, float) for p, _m in st.heights])[:, :2]
        m = np.array([m for _p, m in st.heights], float)
        one = [i for i in range(len(q)) if (np.linalg.norm(q[:i] - q[i], axis=1) > 0.05).all()]  # sem repetidos
        q, m = q[one], m[one]
        k = max(1, round(0.6 / self.h))
        at = np.column_stack([self.X[::k, ::k].ravel(), self.Y[::k, ::k].ravel()])
        if len(q) > 1:
            more = RBFInterpolator(q, m, kernel="linear", degree=0)(at)
        else:
            more = np.full(len(at), m[0])
        more = np.clip(more, m.min(), m.max()).reshape(self.X[::k, ::k].shape)
        i, j = (np.clip(np.arange(n) / k, 0, more.shape[a] - 1) for a, n in enumerate(self.X.shape))
        more = map_coordinates(gaussian_filter(more, 0.8 / (k * self.h)), np.meshgrid(i, j, indexing="ij"), order=1)
        return np.maximum(st.height + more, 0.5)

    def signed(self, m: trimesh.Trimesh):
        """Campo de distância (negativo dentro) de uma malha fechada, já no referencial girado."""
        import pyvista as pv
        from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil
        from vtkmodules.util.numpy_support import vtk_to_numpy
        xs, ys, zs, h = self.grid
        st = vtkPolyDataToImageStencil()
        st.SetInputData(pv.wrap(m))
        st.SetOutputOrigin(xs[0], ys[0], zs[0]); st.SetOutputSpacing(h, h, h)
        st.SetOutputWholeExtent(0, len(xs) - 1, 0, len(ys) - 1, 0, len(zs) - 1)
        im = vtkImageStencilToImage()
        im.SetInputConnection(st.GetOutputPort())
        im.SetInsideValue(1); im.SetOutsideValue(0); im.SetOutputScalarTypeToUnsignedChar()
        im.Update()
        ins = vtk_to_numpy(im.GetOutput().GetPointData().GetScalars()).reshape(len(zs), len(ys), len(xs)).T > 0
        d = _distance(_sample_faces(m.vertices[m.faces], h * 0.6)[0], *self.grid)
        return np.where(ins, -d, d).astype(np.float32)


def _fill_down(f):
    return np.minimum.accumulate(f[:, :, ::-1], axis=2)[:, :, ::-1]


def _plane(x, y, z, flat=0.35):
    """Plano z(x, y) pelos pontos. Na direção em que eles quase não se espalham (menos que `flat` da outra) ele não
    inclina: uma barra reta e estreita não decide a inclinação para os lados."""
    c = np.array([np.mean(x), np.mean(y)])
    A = np.column_stack([x, y]) - c
    k = np.linalg.pinv(A, rcond=flat) @ (np.asarray(z) - np.mean(z))
    o = float(np.mean(z))
    return lambda X, Y: o + (X - c[0]) * k[0] + (Y - c[1]) * k[1]


def _smin(a, b, k):
    """União com um filete de raio `k`; k = 0: união seca."""
    m = np.minimum(a, b)
    if np.max(k) <= 1e-6:
        return m
    q = np.maximum(k - np.abs(a - b), 0) / k
    return m - q * q * k * 0.25


def _smax(a, b, k):
    return -_smin(-a, -b, k)


def _near(mask, n):
    """Distância (em voxels) até `mask`, exata até `n`; mais longe, um valor maior que `n`. Só olha a vizinhança: bem mais
    rápida que a transformada inteira, e deixa os outros blocos trabalharem ao mesmo tempo."""
    far = (n + 1) ** 2
    d = np.where(mask, 0, far).astype(np.uint16)
    for ax in range(3):
        a = np.moveaxis(d, ax, 0)
        b = a.copy()
        for k in range(1, min(n, len(a) - 1) + 1):
            np.minimum(b[k:], a[:-k] + np.uint16(k * k), out=b[k:])
            np.minimum(b[:-k], a[k:] + np.uint16(k * k), out=b[:-k])
        d = np.moveaxis(b, 0, ax)
    return np.sqrt(d, dtype=np.float32)


def _thin(f, c, st: Settings):
    """Onde o corpo ficou mais fino que o mínimo (a parede da prótese o apertou), o topo desce até a altura em que ele
    ainda tem a espessura: campo positivo nas lascas. A parte de baixo fica, para a barra não se partir."""
    if st.bar_thickness <= 1.4 * c.h:
        return np.full((1, 1, 1), -9, np.float32)
    r = st.bar_thickness / 2
    core = f < -(r - 0.6 * c.h)
    if not core.any():
        return np.full((1, 1, 1), -9, np.float32)
    open_ = _near(core, math.ceil((r + 0.5) / c.h + 0.3)) * np.float32(c.h) - np.float32(r)
    body = c.up > st.edge_height + st.bar_thickness
    if c.pit.any():  # a coifa tem a sua própria espessura
        body = body & ~c.near_pit[:, :, None]
    return np.where(body, np.clip(open_ - 0.3 * c.h, -9, 0.5), -9)


def _through(f, c, p, n, st: Settings, reach=3.0, coping=False, step=0.05, rise=None) -> np.ndarray:
    """Espessura de material sob cada ponto: anda para dentro, contra a normal, até sair (até `reach`). Só vale com a
    face do outro lado mais ou menos de frente: numa quina não há espessura a medir (nan)."""
    from scipy.ndimage import map_coordinates
    out = np.full(len(p), np.nan)
    at = lambda q: map_coordinates(f, ((q - o) / c.h).T, order=1, cval=9.0)  # noqa: E731
    o = np.array([c.xs[0], c.ys[0], c.zs[0]])
    if rise is None:
        rise = _rise(_sample(c.up, p, *c.grid), p, c.imps)
    ok = rise > st.edge_height + 0.6
    if c.pit.any():
        flat = np.column_stack([p[:, :2], np.full(len(p), c.zs[0])])
        if coping:
            ok = _sample((c.pit & (c.inside > 0.5))[:, :, None], flat, *c.grid) & (n[:, 2] > 0.2)
        else:
            ok &= ~_sample(c.around[:, :, None], flat, *c.grid)
    ok &= at(p) < 0.6 * c.h  # a tampa do furo do parafuso não é barra
    p, n = p[ok], n[ok]
    s = np.arange(0.15, reach + 0.01, step)
    got = np.full(len(p), reach)
    left = np.arange(len(p))
    last = np.full(len(p), -0.15)
    for t in s:
        val = at(p[left] - n[left] * t)
        hit = val > 0
        k = left[hit]
        got[k] = t - step * np.clip(val[hit] / np.maximum(val[hit] - last[k], 1e-6), 0, 1)
        last[left] = val
        left = left[~hit]
        if not len(left):
            break
    k = np.nonzero(got < reach)[0]
    q = p[k] - n[k] * got[k, None]
    g = np.column_stack([at(q + e) - at(q - e) for e in np.eye(3) * c.h])
    face = -(g * n[k]).sum(1) / np.maximum(np.linalg.norm(g, axis=1), 1e-6)
    got[k[face < 0.8]] = np.nan
    out[ok] = got
    return out


def _pool():
    """Trabalhadores para os blocos do desenho: mais que isto só disputam o interpretador."""
    if not hasattr(_pool, "it"):
        import os
        from concurrent.futures import ThreadPoolExecutor
        _pool.it = ThreadPoolExecutor(max(1, min(3, (os.cpu_count() or 2) - 1)), "implantbar")
    return _pool.it


def _quick_surface(f, xs, ys, zs, h, least=0.3):
    """Isosuperfície zero de `f` (z, y, x), sem as conferências de `_surface`: (pontos, normais para fora, faces), sem
    pedaços soltos menores que `least` mm³."""
    import pyvista as pv
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = pv.ImageData(dimensions=f.shape[::-1], spacing=(h, h, h), origin=(xs[0], ys[0], zs[0]))
    s = g.contour([0.0], scalars=f.ravel(), method="flying_edges", compute_normals=True)
    if s.n_cells == 0:
        raise BarError("implantbar.err.empty")
    v, n = np.asarray(s.points, float), np.asarray(s.point_data["Normals"], float)
    F = s.faces.reshape(-1, 4)[:, 1:]
    a, b, c = v[F[:, 0]], v[F[:, 1]], v[F[:, 2]]
    cross = np.cross(b - a, c - a)
    link = coo_matrix((np.ones(2 * len(F), np.int8), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), shape=(len(v),) * 2)
    lab = connected_components(link, directed=False)[1]
    size = np.bincount(lab[F[:, 0]], np.einsum("ij,ij->i", a, cross) / 6, lab.max() + 1)
    if size.sum() < 0:
        size, F, cross = -size, F[:, ::-1], -cross
    if np.einsum("ij,ij->", n[F[:, 0]], cross) < 0:
        n = -n
    keep = np.abs(size) > least
    if not keep.any():
        raise BarError("implantbar.err.empty")
    if not keep.all():
        on = keep[lab]
        new = np.cumsum(on) - 1
        v, n, F = v[on], n[on], new[F[on[F[:, 0]]]]
    return v, n, F


def _resample(a, k, c):
    """Campo na grade de `c`, `k` vezes mais grossa que a dele."""
    for ax, n in enumerate((len(c.xs), len(c.ys), len(c.zs))):
        t = np.arange(n) * k
        i = np.minimum(t.astype(int), a.shape[ax] - 1)
        w = (t - i).astype(np.float32).reshape([-1 if q == ax else 1 for q in range(3)])
        a = np.take(a, i, ax) * (1 - w) + np.take(a, np.minimum(i + 1, a.shape[ax] - 1), ax) * w
    return a.astype(np.float32)


class Studio:
    """Desenho da barra para uma prótese, um eixo e uma margem: o demorado fica pronto e `shape` é rápido, para
    mostrar a barra ao vivo enquanto as medidas mudam."""

    def __init__(self, mesh, axis, implants, margin, voxel=0.15, progress=None):
        say = progress or (lambda _k: None)
        say("implantbar.step.grid")
        self.c = _Case(mesh, axis, implants, margin, Settings(voxel=voxel))
        say("implantbar.step.distance")
        self.dist = _distance(self.c.outer, *self.c.grid)

        c = self.c
        c.half(), c.lip(Settings()), c.rings()
        if c.pit.any():
            c.away()
        self._start()

    def _start(self):
        # a barra só ocupa uma faixa da grade: ela é calculada em blocos, só onde pode haver barra
        c = self.c
        reach = c.inside > -1.0
        for b, d, im, _rc in c.imps:
            r = max(im.base_radius, im.top_radius) + abs(d[:2]).max() * (im.height + 3) + 1.0
            reach |= np.hypot(c.X - b[0], c.Y - b[1]) < r
        self._reach, self._tiles, self._solid = reach, {}, None
        self._tops = [b[2] + im.height * abs(d[2]) + im.base_radius for b, d, im, _rc in c.imps]

    def coarser(self, h) -> Studio:
        """O mesmo caso numa grade mais grossa, tirada desta: o desenho fica rápido para acompanhar um arrasto."""
        from copy import copy
        from scipy.ndimage import map_coordinates
        c = self.c
        out, p = copy(self), copy(c)
        p.h, k = h, h / c.h
        p.xs, p.ys, p.zs = (np.arange(a[0], a[-1] + 1e-6, h) for a in (c.xs, c.ys, c.zs))
        p.X, p.Y = np.meshgrid(p.xs, p.ys, indexing="ij")
        flat = np.meshgrid(*(np.arange(len(a)) * k for a in (p.xs, p.ys)), indexing="ij")
        for name in set(c._FLAT) - {"X", "Y"}:
            a = getattr(c, name, None)
            if a is not None:
                near = a.dtype == bool or name == "zb"  # sem misturar o que há com o que falta
                setattr(p, name, map_coordinates(a, flat, order=0 if near else 1, mode="nearest"))
        for name in c._DEEP:
            a = getattr(c, name, None)
            if a is not None:
                setattr(p, name, _resample(a, k, p))
        p.up = (p.zs[None, None, :] - p.zm[:, :, None]).astype(np.float32)
        p._level = None
        out.c, out.dist = p, _resample(self.dist, k, p)
        out._start()
        out._from = self
        return out

    def solid(self):
        """A prótese como campo (negativo dentro), para medir a espessura da barra (`body`); demora na primeira vez."""
        if self._solid is None:
            if getattr(self, "_from", None) is not None:
                self._solid = _resample(self._from.solid(), self.c.h / self._from.c.h, self.c)
            else:
                self._solid = self.c.signed(trimesh.Trimesh(self.c.v, self.c.faces, process=False))
        return self._solid

    TILE = 16.0  # mm, lado de cada bloco

    def _blocks(self, high):
        """[(caso do bloco, distâncias, onde ele entra no campo, miolo do bloco)] para uma barra até a altura `high`."""
        c, h = self.c, self.c.h
        key = min(len(c.zs), int(np.searchsorted(c.zs, high)) + 1)
        key = min(len(c.zs), -(-key // 8) * 8)  # a altura muda sem refazer os blocos a cada passo
        if key not in self._tiles:
            n, halo = max(8, round(self.TILE / h)), round(1.5 / h)
            size = c.inside.shape
            out = []
            for i in range(0, size[0], n):
                for j in range(0, size[1], n):
                    on = self._reach[i:i + n, j:j + n]
                    if not on.any():
                        continue
                    a, b = (np.nonzero(on.any(1 - x))[0] for x in (0, 1))
                    a0, a1, b0, b1 = i + a[0], i + a[-1] + 1, j + b[0], j + b[-1] + 1
                    I, J = slice(max(a0 - halo, 0), a1 + halo), slice(max(b0 - halo, 0), b1 + halo)
                    low = c.zm[I, J].min()
                    if c.pit[I, J].any():
                        low = min(low, c.zb[I, J][c.pit[I, J]].min())
                    k0 = max(0, int(np.searchsorted(c.zs, low - 1.5)))
                    if k0 >= key:
                        continue
                    K = slice(k0, key)
                    core = slice(a0 - I.start, a1 - I.start), slice(b0 - J.start, b1 - J.start)
                    out.append((c.part(I, J, K), self.dist[I, J, K], (I, J), (slice(a0, a1), slice(b0, b1), K), core))
            low = min(b[3][2].start for b in out)
            self._tiles = {key: (out, c.part(slice(None), slice(None), slice(low, key)), low)}
        return self._tiles[key]

    def field(self, st: Settings):
        """(campo da barra, negativo dentro; caso na mesma grade, sem as alturas em que não há barra)."""
        c = self.c
        high = c.heights(st).astype(np.float32)
        on = c.inside > -1.0
        tops = [*self._tops, float((c.zm + high)[on].max())]
        if c.pit.any():
            tops.append(float(c.zb[c.pit].max()) + st.coping + 1.0)
        blocks, whole, low = self._blocks(max(tops) + 1.2)
        # z, y, x: a ordem em que a superfície é lida
        out = np.full((len(whole.zs), len(c.ys), len(c.xs)), 1.0, np.float32)

        def one(b):
            part, dist, at, (i, j, k), core = b
            f = self._block(part, dist, high[at], st)
            out[k.start - low:k.stop - low, j, i] = f[core].T
        if c.h > 0.4:  # contas pequenas: dividir em threads atrasa
            for b in blocks:
                one(b)
        else:
            list(_pool().map(one, blocks))
        return out, whole

    def _block(self, c, dist, high, st: Settings):
        """Perfil: borda fina na margem, parede que sobe afinando, canto de cima redondo; os cones se unem com filete."""
        from scipy.ndimage import gaussian_filter
        h = c.h
        key = st.taper, st.edge_width, st.bar_thickness  # arrastando um controle, os outros não mudam
        if getattr(c, "_wall", (None,))[0] != key:
            c._wall = key, c.inset(st) - c.inside[:, :, None].astype(np.float32)
        key = st.edge_height, st.edge_width
        if getattr(c, "_edge", (None,))[0] != key:
            c._edge = key, c.lip(st)
        f = _smax(c._wall[1], c.up - high[:, :, None], st.rounding)
        f = c.add_copings(f, st)
        f = _smin(f, c._edge[1], min(0.5, st.edge_width))
        if st.respect:
            # na margem a supraestrutura acaba em zero; a parede inteira é pedida 1,2 mm acima
            wall = st.min_thickness + st.cement
            if getattr(c, "_lim", (None,))[0] != wall:
                lim = np.float32(wall) * np.clip((c.up - 0.1) / 1.1, 0, 1) - dist
                lim[c.up < 0.1] = -3
                c._lim = wall, gaussian_filter(np.maximum(lim, -3), 0.4 / h)
            f = _smax(f, c._lim[1], 0.3)
        f = np.maximum(f, _thin(f, c, st))
        if st.respect and c.pit.any():  # coroa fina: a coifa mantém o mínimo para fresar e a parede que falta é avisada
            f = _smin(f, c.shell(min(st.coping, MILL_COPING)), 0.2)
        # varredura pelo eixo: acima de um ponto fora da barra, nada mais é barra
        floor = np.where(c.pit, c.zb, c.zm)  # num preparo, o que há embaixo do teto é o vazio do dente
        f = np.where(c.zs[None, None, :] < floor[:, :, None], -np.inf, f).astype(np.float32)
        start = np.clip(np.searchsorted(c.zs, floor), 0, len(c.zs) - 1)[:, :, None]
        f = np.maximum.accumulate(np.maximum(f, np.take_along_axis(f, start, axis=2)), axis=2)
        f = gaussian_filter(np.clip(c.add_rings(c.add_cones(f, 0.3), st.bar_thickness), -6, 6), 0.8)
        return np.maximum(f, -c.up - np.float32(0.5))  # a base passa um pouco da gengiva: a borda não some

    def shape(self, st: Settings) -> trimesh.Trimesh:
        """Desenho da barra: malha fechada."""
        f, c = self.field(st)
        m = c.surface(f.T)
        parts = [p for p in m.split(only_watertight=False) if abs(p.volume) > 0.3]
        if not parts:
            raise BarError("implantbar.err.empty")
        m = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
        m.vertices = m.vertices @ c.R
        return m

    def quick(self, st: Settings, reach=3.0) -> dict:
        """O mesmo desenho, para acompanhar um controle que se arrasta: pontos, normais e faces, quanto falta de parede
        (mm) em cada ponto (`lack`), a menor parede (`thin`) e a espessura da barra (`body`, nan na borda fina, medida até
        `reach`; só depois de `solid`)."""
        from scipy.ndimage import map_coordinates
        f, c = self.field(st)
        v, n, faces = _quick_surface(f, *c.grid)
        o = np.array([c.xs[0], c.ys[0], c.zs[0]])
        at = ((v - o) / c.h).T
        rise = _rise(v[:, 2] - map_coordinates(c.zm, at[:2], order=1, mode="nearest"), v, c.imps)
        low = int(np.searchsorted(self.c.zs, c.zs[0]))
        K = slice(low, low + len(c.zs))
        d = map_coordinates(self.dist[:, :, K], at, order=1, mode="nearest")
        wall = st.min_thickness + st.cement
        lack = np.maximum(wall * np.clip((rise - 0.2) / 1.0, 0, 1) - d, 0)
        high = rise > 1.2
        thin = float(np.percentile(np.minimum(d[high], 4.0), 0.5)) - st.cement if high.any() else float("nan")
        body = np.full(len(v), np.nan)
        if self._solid is not None:  # sem ela pronta (`solid`), só a forma
            body = _through(np.maximum(f.T, self._solid[:, :, K]), c, v, n, st, reach, step=0.15, rise=rise)
        return dict(points=(v @ c.R).astype(np.float32), normals=(n @ c.R).astype(np.float32), faces=faces,
                    lack=lack, thin=thin, body=body)

    def handles(self, points) -> list[int]:
        """Até três dos pontos, os mais afastados entre si: por eles se inclina e se sobe o topo plano. Numa barra reta, só
        as duas pontas: um terceiro em linha com elas brigaria com as outras."""
        q = (np.asarray(points) @ self.c.R.T)[:, :2]
        if len(q) < 3:
            return list(range(len(q)))
        d = np.linalg.norm(q[:, None] - q[None], axis=2)
        i, j = np.unravel_index(np.argmax(d), d.shape)
        u = q[j] - q[i]
        side = np.abs(u[0] * (q[:, 1] - q[i, 1]) - u[1] * (q[:, 0] - q[i, 0])) / np.linalg.norm(u)
        k = int(np.argmax(side))
        return sorted({int(i), int(j), k} if side[k] > 2.0 else {int(i), int(j)})

    def level(self, points, more) -> tuple[list, list[float]]:
        """Pontos do topo plano na altura da gengiva média, e o ajuste em cada um que melhor segue `more`."""
        c = self.c
        q = np.asarray(points) @ c.R.T
        g = _plane(c.X.ravel(), c.Y.ravel(), c.ground().ravel())
        fit = _plane(q[:, 0], q[:, 1], np.asarray(more, float))
        k = self.handles(points)
        return [np.array([*q[i, :2], g(*q[i, :2])]) @ c.R for i in k], [float(fit(*q[i, :2])) for i in k]

    def suggest(self, points, height, part=0.7) -> list[float]:
        """Altura a mais em cada ponto para a barra ocupar `part` da espessura da prótese ali (sobre dentes)."""
        c = self.c
        v = c.outer
        out = []
        for p in np.asarray(points) @ c.R.T:
            near = v[np.linalg.norm(v[:, :2] - p[:2], axis=1) < 0.8]
            room = near[:, 2].max() - p[2] if len(near) else height / part
            out.append(float(np.clip(room * part, 1.0, 12.0) - height))
        return out

    def stations(self) -> np.ndarray:
        """Pontos ao longo do meio da barra, na gengiva, onde dá para ajustar a altura."""
        from scipy.cluster.vq import kmeans2
        c = self.c
        teeth = c.pit.any()
        i, j = np.nonzero((c.inside > min(0.6 if teeth else 1.0, c.inside.max() * 0.6)) & ~c.pit)
        xy = np.column_stack([c.xs[i], c.ys[j]])
        n = int(np.clip(len(xy) * c.h ** 2 / (4 if teeth else 45), 3, 9))
        mid = kmeans2(xy, n, seed=1, minit="++")[0]
        out = []
        for m in mid:
            near = np.nonzero(np.linalg.norm(xy - m, axis=1) < 2.5)[0]
            k = near[np.argmax(c.inside[i[near], j[near]])] if len(near) else np.argmin(np.linalg.norm(xy - m, axis=1))
            if all(np.hypot(*(xy[k] - o[:2])) > 1.0 for o in out):
                out.append([*xy[k], c.zm[i[k], j[k]]])
        return np.array(out) @ c.R


def design(mesh: trimesh.Trimesh, axis, implants, margin, st: Settings | None = None, progress=None) -> trimesh.Trimesh:
    """Desenho da barra: malha fechada, pronta para `separate` ou para ser esculpida."""
    st = st or Settings()
    studio = Studio(mesh, axis, implants, margin, st.voxel, progress)
    if progress:
        progress("implantbar.step.bar")
    return studio.shape(st)


def offset(m: trimesh.Trimesh, d: float, voxel=0.15) -> trimesh.Trimesh:
    """O desenho inteiro crescido (d > 0) ou encolhido (d < 0) em `d` mm; refaz a malha."""
    c = _Case.__new__(_Case)
    c.h = voxel
    c.xs, c.ys, c.zs = _grid(m.vertices, voxel, max(d, 0) + 1.0)
    return c.surface(c.signed(m) - np.float32(d))


def separate(mesh: trimesh.Trimesh, axis, implants, margin, st: Settings | None = None, progress=None,
             shape: trimesh.Trimesh | None = None) -> Result:
    """Barra e supraestrutura de `mesh` (malha de `prepare`). `margin`: pontos de controle da linha fechada; `shape`:
    desenho da barra (de `design`, esculpido ou não); sem ele, usa o desenho automático."""
    from scipy.ndimage import gaussian_filter
    st = st or Settings()
    say = progress or (lambda _k: None)
    if shape is None:
        shape = design(mesh, axis, implants, margin, st, progress)
    say("implantbar.step.block")
    c = _Case(mesh, axis, implants, margin, st, shape)
    f = c.add_cones(_fill_down(c.signed(trimesh.Trimesh(shape.vertices @ c.R.T, shape.faces, process=False))))
    f = gaussian_filter(np.clip(c.add_rings(f, st.bar_thickness), -6, 6), 0.6)
    # o desenho traz a borda feita na grade: ela sai daqui e volta em `foot`, unida ao corpo por um filete
    low = np.minimum(st.edge_width * 0.9 - c.inside[:, :, None], (st.edge_height + 0.1) * c.slope()[:, :, None] + 0.15 - c.up)
    f = np.clip(_fill_down(_smax(f, low.astype(np.float32), 0.15)), -2, 2)
    c.body = _fill_down(gaussian_filter(f, 0.15 / c.h))
    c.full = _fill_down(_smin(c.body, *c.foot(st)))
    c.field = np.minimum(c.body, np.maximum(c.full, -c.inside[:, :, None].astype(np.float32)))  # para medir
    say("implantbar.step.cut")
    c.turned = trimesh.Trimesh(c.v, mesh.faces, process=False)
    c.solid = _solid(c.turned)
    return _finish(c, st, shape, say)


def refinish(r: Result, st: Settings, progress=None) -> Result:
    """Refaz só o acabamento (retenção e espaço de cimento) de uma separação já feita."""
    say = progress or (lambda _k: None)
    say("implantbar.step.cut")
    return _finish(r.cache, st, r.design, say)


def _finish(c: _Case, st: Settings, shape, say) -> Result:
    up, R = c.up, c.R
    f = c.field
    gap = st.margin_cement + (st.cement - st.margin_cement) * np.clip((up - st.edge_height) / MARGIN_RAMP, 0, 1)
    if getattr(c, "top", (None,))[0] != (st.cement, st.margin_cement):  # a retenção não muda a supraestrutura
        c.top = ((st.cement, st.margin_cement), *_pieces(c.solid - c.cutter(c.body - gap, c.full - gap, st.margin_cement)))
    top, nt = c.top[1].copy(), c.top[2]
    if getattr(c, "plain", None) is None:
        cutter = c.cutter(c.body, c.full)
        c.plain = (*_pieces(c.solid ^ cutter), cutter)
    bar, nb, cutter = c.plain
    plain = bar.copy()
    if st.grooves or st.dots:
        f, balls = _carve(c, f, st, plain)
        if balls is not None:
            cutter = cutter - balls
            bar, nb = _pieces(c.solid ^ cutter)
        else:
            bar = _grooved(c, st, plain)
    bar = bar.copy()
    raw = cutter.to_mesh64()
    cutter = trimesh.Trimesh(np.asarray(raw.vert_properties)[:, :3], np.asarray(raw.tri_verts), process=False)

    say("implantbar.step.check")
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    a, b_ = _solid(bar), _solid(top)
    keep = max((a ^ b_.translate([0, 0, z])).volume() for z in (0.0, 0.15, 0.5, 1.5, 4.0))
    # parede: das faces novas da supraestrutura (as que não são da malha original) até a superfície de fora
    p = top.triangles_center
    p = p[_rise(_sample(up, p, *c.grid), p, c.imps) > 1.2]
    thick = thick_imp = float("nan")
    if len(p):
        at = ((p - [c.xs[0], c.ys[0], c.zs[0]]) / c.h).T
        p = p[np.abs(map_coordinates(c.field, at, order=1, cval=9.0) - st.cement) < 0.04]
        p = p[np.random.default_rng(0).permutation(len(p))[:20000]]
    if len(p):
        wall = cKDTree(c.outer).query(p)[0]
        near = np.zeros(len(p), bool)
        for b, d, im, _rc in c.imps:
            q = p - b
            near |= np.linalg.norm(q - (q @ d)[:, None] * d, axis=1) < im.base_radius + st.cement + 0.4
        if (~near).any():
            thick = float(np.percentile(wall[~near], 0.5))
        if near.any():
            thick_imp = float(np.percentile(wall[near], 0.5))
    if getattr(c, "prosthesis", None) is None:
        c.prosthesis = c.signed(c.turned)
    solid = np.maximum(f, c.prosthesis)
    # só as faces do desenho: o assento do parafuso e a conexão já vêm assim no arquivo
    q = bar.triangles_center
    at = ((q - [c.xs[0], c.ys[0], c.zs[0]]) / c.h).T
    k = np.nonzero(np.abs(map_coordinates(f, at, order=1, cval=9.0)) < 0.04)[0]
    k = k[np.random.default_rng(0).permutation(len(k))[:20000]]
    q, n = q[k], bar.face_normals[k]
    body = _through(solid, c, q, n, st)
    body = body[np.isfinite(body)]
    body = float(np.percentile(body, 0.5)) if len(body) else float("nan")
    coping = float("nan")
    if c.pit.any():
        t = _through(solid, c, q, n, st, coping=True)
        t = t[np.isfinite(t)]
        coping = float(np.percentile(t, 1)) if len(t) else coping
    warn = []
    if np.isfinite(coping) and coping < MILL_COPING - 0.1:
        warn.append("implantbar.warn.coping")
    if np.isfinite(body) and body < st.bar_thickness - 0.1:
        warn.append("implantbar.warn.thin_bar")
    if st.edge_height < MILL_EDGE - 1e-6 or (np.isfinite(body) and body < MILL_BAR - 0.1):
        warn.append("implantbar.warn.mill")
    if nb > 1:
        warn.append("implantbar.warn.bar_parts")
    if nt > 1:
        warn.append("implantbar.warn.top_parts")
    if np.isfinite(thick) and thick < st.min_thickness - 0.1:
        warn.append("implantbar.warn.thin")
    if np.isfinite(thick_imp) and thick_imp < st.min_thickness - 0.1:
        warn.append("implantbar.warn.thin_implant")
    if keep > 0.05:
        warn.append("implantbar.warn.retention")
    for m in (bar, top, cutter, plain):
        m.vertices = m.vertices @ R
    bar, top = _for_file(bar), _for_file(top)
    return Result(bar, top, cutter, thick, thick_imp, nb, nt, warn, shape, float(keep), body, coping, c, plain)


def _room(c, st: Settings):
    """Quanto dá para cavar em cada ponto da grade sem o corpo passar da espessura mínima: das duas faces, ele sobra."""
    return c.half()[:, :, None] - c.inset(st) - np.float32(st.bar_thickness / 2)


def _wall_part(c, p, up, high, st: Settings, edge=0.0):
    """Onde a parede leva retenção: longe da cinta, do topo, dos cones e dos preparos (`edge`: folga a mais)."""
    ok = (up > max(0.8, st.edge_height + 0.4) + edge) & (up < high - 0.6 - edge)
    for b, d, im, _rc in c.imps:
        ok &= np.hypot(p[:, 0] - b[0], p[:, 1] - b[1]) > im.base_radius + abs(d[:2]).max() * im.height + 0.3 + edge
    if c.pit.any():
        flat = np.column_stack([p[:, :2], np.full(len(p), c.zs[0])])
        ok &= ~_sample(c.near_pit[:, :, None], flat, *c.grid)
    return ok


def _fade(c, x, y, up, high, st: Settings):
    """Força da ranhura em cada ponto: 1 no meio da parede, morrendo aos poucos junto da cinta, do topo, dos cones e
    dos preparos, para ela não acabar num corte seco."""
    from scipy.ndimage import distance_transform_edt, map_coordinates
    free = np.minimum((up - max(0.8, st.edge_height + 0.4)) / 0.15, (high - 0.6 - up) / 0.15)
    for b, d, im, _rc in c.imps:
        away = np.hypot(x - b[0], y - b[1]) - (im.base_radius + abs(d[:2]).max() * im.height + 0.3)
        free = np.minimum(free, away / FADE)
    if c.pit.any():
        far = distance_transform_edt(~c.near_pit) * c.h
        at = np.array([((x - c.xs[0]) / c.h).ravel(), ((y - c.ys[0]) / c.h).ravel()])
        free = np.minimum(free, map_coordinates(far, at, order=1, mode="nearest").reshape(np.shape(x)) / FADE)
    k = np.clip(free, 0, 1)
    return k * k * (3 - 2 * k)


def _wave(up, st: Settings):
    """Perfil das ranhuras pela altura: 1 no fundo, 0 entre elas."""
    step = max(st.groove_step, 0.5)
    k = np.clip(1 - np.abs((up - 1.0) % step - step / 4) / (step / 4), 0, 1)
    return k * k * (3 - 2 * k)  # fundo e bordas arredondados


class Retention:
    """Retenção na barra pronta, na hora e só para a tela: só a parede dela muda, sem refazer o corte. Mostra o que
    `refinish` depois corta de verdade."""

    def __init__(self, r: Result, st: Settings):
        from scipy.ndimage import map_coordinates
        c = self.c = r.cache
        self.mesh = r.plain
        self.v = v = r.plain.vertices @ c.R.T
        o = np.array([c.xs[0], c.ys[0], c.zs[0]])
        at = ((v - o) / c.h).T
        val = lambda a, q=at: map_coordinates(a, q, order=1, mode="nearest")  # noqa: E731
        self.up = v[:, 2] - val(c.zm, at[:2])
        self.high = val(c.heights(st).astype(np.float32), at[:2])
        g = np.column_stack([val(c.field, at + e[:, None]) - val(c.field, at - e[:, None]) for e in np.eye(3)])
        self.n = g / np.maximum(np.linalg.norm(g, axis=1), 1e-6)[:, None]
        self.on = (np.abs(val(c.field)) < 0.05) & (np.abs(self.n[:, 2]) < 0.7)  # só a parede do corte
        self.on &= _wall_part(c, v, self.up, self.high, st)
        self.room = val(_room(c, st).astype(np.float32))
        import pyvista as pv
        F = np.asarray(self.mesh.faces)
        wall = self.on[F].any(1)
        full = pv.PolyData(v, np.column_stack([np.full(len(F), 3), F]).ravel())
        full.point_data["id"] = np.arange(len(v))
        full = full.compute_normals(cell_normals=False, split_vertices=True, feature_angle=50, consistent_normals=False,
                                    auto_orient_normals=False)
        self._wall, self._rest = (full.extract_cells(np.nonzero(k)[0]).extract_surface(algorithm="dataset_surface")
                                  for k in (wall, ~wall))
        weight = self.on[np.asarray(self._wall.point_data["id"])].astype(np.float32)
        for pd in (self._wall, self._rest):
            for name in [k for k in pd.point_data.keys() if k != "Normals"]:
                del pd.point_data[name]
            pd.cell_data.clear()
        self._weight = weight
        self._fine = None

    def _finer(self, st: Settings):
        """A parede em triângulos pequenos: nos do corte (0,2 a 0,4 mm) uma ranhura fica dentada e sem fundo."""
        from scipy.ndimage import map_coordinates
        if self._fine is None:
            c = self.c
            pd = self._wall.copy()
            pd.point_data["weight"] = self._weight
            pd = pd.subdivide_adaptive(max_edge_len=0.1, max_n_passes=4)
            p = np.asarray(pd.points, float)
            at = ((p - [c.xs[0], c.ys[0], c.zs[0]]) / c.h).T
            val = lambda a, q=at: map_coordinates(a, q, order=1, mode="nearest")  # noqa: E731
            n = np.array(pd.point_data["Normals"], float)
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-6)[:, None]
            up = p[:, 2] - val(c.zm, at[:2])
            force = _fade(c, p[:, 0], p[:, 1], up, val(c.heights(st).astype(np.float32), at[:2]), st)
            force = force * np.asarray(pd.point_data["weight"], float)
            del pd.point_data["weight"]
            self._fine = pd, p, n, up, force, val(_room(c, st).astype(np.float32))
        return self._fine

    def dots(self, st: Settings):
        """Centros das covinhas na parede (posição, normal, fundo): fileiras na altura da gengiva, uma no vão da outra."""
        import pyvista as pv
        from scipy.spatial import cKDTree
        step = max(st.groove_step, st.dot_size + 0.2)
        ok = self.on & _wall_part(self.c, self.v, self.up, self.high, st, st.dot_size / 2 - 0.1)
        if not ok.any():
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        lo, hi = np.percentile(self.up[ok], [0.5, 99.5])
        F = np.asarray(self.mesh.faces)
        F = F[self.on[F].any(1)]
        pd = pv.PolyData(self.v, np.column_stack([np.full(len(F), 3), F]).ravel())
        out = []
        for k, z in enumerate(np.arange(lo + 0.05, hi + 1e-6, step * 0.87)):
            lines = pd.contour([float(z)], scalars=self.up).strip(max_length=100000)
            for i in range(lines.n_cells):
                q = np.asarray(lines.get_cell(i).points)
                s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
                if s[-1] < step:
                    continue
                n = max(1, int(s[-1] / step))  # por igual na volta inteira
                t = (np.arange(n) + 0.5 * (k % 2)) * s[-1] / n
                out.append(np.column_stack([np.interp(t, s, q[:, a]) for a in range(3)]))
        if not out:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        p = np.vstack(out)
        tree = cKDTree(self.v)
        d, i = tree.query(p)
        deep = np.clip(self.room[i], 0, st.groove_depth)
        keep = ok[i] & (d < 0.6) & (deep > 0.04)
        p, i, deep = p[keep], i[keep], deep[keep]
        close = cKDTree(p).query_pairs(step * 0.8) if len(p) else ()  # fileiras que se juntam numa parede deitada
        out = set()
        for a, b in sorted(close):
            if a not in out:
                out.add(b)
        k = [q for q in range(len(p)) if q not in out]
        # só onde a parede é lisa no tamanho da covinha: num canto apertado ela pegaria também a parede vizinha
        a, flat = st.dot_size / 2, []
        for q, near in zip(k, tree.query_ball_point(p[k], a * 1.25)):
            n = self.n[i[q]]
            if (self.n[near] @ n).min(initial=1) > 0.5 and np.abs((self.v[near] - p[q]) @ n).max(initial=0) < 0.3 * a + 0.08:
                flat.append(q)
        k = flat
        return p[k], self.n[i[k]], deep[k]

    def solid(self, st: Settings):
        """A barra com as covinhas cortadas de verdade: uma malha só, soldada e fechada. Mais lenta que `bar`."""
        import pyvista as pv
        if getattr(self, "_whole", None) is None:
            self._whole = _solid(trimesh.Trimesh(self.v, self.mesh.faces, process=False))
        spots = self.dots(st)
        m = (self._whole - _balls(*spots, st.dot_size / 2)).to_mesh64()
        f = np.asarray(m.tri_verts).astype(np.int64)
        pd = pv.PolyData((np.asarray(m.vert_properties)[:, :3] @ self.c.R).astype(np.float32),
                         np.column_stack([np.full(len(f), 3), f]).ravel())
        pd = pd.compute_normals(cell_normals=False, split_vertices=True, feature_angle=40, consistent_normals=False,
                                auto_orient_normals=False)
        deep = np.zeros(pd.n_points, np.float32)
        p, n, most = spots
        if len(p):
            from scipy.spatial import cKDTree
            q = np.asarray(pd.points, float) @ self.c.R.T
            d, i = cKDTree(p).query(q, distance_upper_bound=st.dot_size / 2 + 0.02)
            k = np.nonzero(np.isfinite(d))[0]
            deep[k] = np.clip(-np.einsum("ij,ij->i", q[k] - p[i[k]], n[i[k]]), 0, most[i[k]])
        pd.point_data["deep"] = deep
        return pd

    def bar(self, st: Settings):
        """A barra com a retenção de `st`, como `pyvista.PolyData` com as normais."""
        import pyvista as pv
        wall = self._wall.copy()
        extra = []
        if st.grooves:
            pd, p, n, up, force, room = self._finer(st)
            wall = pd.copy()
            most = np.clip(room, 0, st.groove_depth) * force
            wave = _wave(up, st)
            wall.points = p - n * (wave * most)[:, None]
            # a luz segue o perfil da ranhura, não os triângulos: sem serrilhado
            slope = (_wave(up + 0.02, st) - _wave(up - 0.02, st)) / 0.04 * most
            tilt = n + slope[:, None] * (np.array([0, 0, 1.0]) - n[:, 2:] * n)
            wall.point_data["Normals"] = (tilt / np.linalg.norm(tilt, axis=1)[:, None]).astype(np.float32)
            wall.point_data["deep"] = (wave * most).astype(np.float32)
        elif st.dots:
            p, n, deep = self.dots(st)
            if len(p):
                from scipy.spatial import cKDTree
                a = st.dot_size / 2
                away = cKDTree(p).query(wall.points, distance_upper_bound=3 * a)[0]
                wall.point_data["away"] = np.minimum(away, 3 * a)
                wall = wall.clip_scalar(scalars="away", value=a * 0.98, invert=False)
                del wall.point_data["away"]
                extra = [_caps(p, n, deep, a)]
        from vtkmodules.vtkFiltersCore import vtkAppendPolyData
        join = vtkAppendPolyData()
        if st.grooves:
            self._rest.point_data["deep"] = np.zeros(self._rest.n_points, np.float32)
        elif "deep" in self._rest.point_data:
            del self._rest.point_data["deep"]
        for pd in (self._rest, wall if isinstance(wall, pv.PolyData) else wall.extract_surface(algorithm="dataset_surface"), *extra):
            join.AddInputData(pd)
        join.Update()
        out = pv.wrap(join.GetOutput())
        out.points = (np.asarray(out.points, float) @ self.c.R).astype(np.float32)
        out.point_data["Normals"] = (np.asarray(out.point_data["Normals"]) @ self.c.R).astype(np.float32)
        out.GetPointData().SetActiveNormals("Normals")
        return out


def _caps(p, n, deep, a, rings=6, sides=20):
    """O fundo redondo de cada covinha, com as normais."""
    import pyvista as pv
    ref = np.eye(3)[np.argmin(np.abs(n), axis=1)]
    u = np.cross(n, ref)
    u /= np.linalg.norm(u, axis=1)[:, None]
    w = np.cross(n, u)
    r = np.linspace(0, a, rings + 1)[1:]
    t = np.arange(sides) * 2 * np.pi / sides
    x, y = np.r_[0, np.outer(r, np.cos(t)).ravel()], np.r_[0, np.outer(r, np.sin(t)).ravel()]
    R = ((a * a + deep * deep) / (2 * deep))[:, None]
    z = np.sqrt(np.maximum(R * R - (x * x + y * y)[None], 0))  # abaixo do centro da esfera
    side = x[None, :, None] * u[:, None] + y[None, :, None] * w[:, None]
    pts = p[:, None] + side - (z - (R - deep[:, None]))[:, :, None] * n[:, None]
    normals = (z[:, :, None] * n[:, None] - side) / R[:, :, None]
    k = np.arange(sides)
    nxt = (k + 1) % sides
    f = [np.column_stack([np.zeros(sides, int), 1 + k, 1 + nxt])]
    for q in range(rings - 1):
        i, j = 1 + q * sides, 1 + (q + 1) * sides
        f += [np.column_stack([i + k, j + k, j + nxt]), np.column_stack([i + k, j + nxt, i + nxt])]
    f = np.vstack(f)
    m = len(x)
    F = (f[None] + (np.arange(len(p)) * m)[:, None, None]).reshape(-1, 3)
    pd = pv.PolyData(pts.reshape(-1, 3).astype(np.float32), np.column_stack([np.full(len(F), 3), F]).ravel())
    pd.point_data["Normals"] = normals.reshape(-1, 3).astype(np.float32)  # o mesmo tipo da parede, senão a junção as perde
    return pd


def _halve(v, f, at, longest=0.1, passes=4):
    """Divide as arestas compridas que tocam os vértices `at`, sem abrir a malha: as duas faces de cada aresta
    recebem o mesmo ponto novo. (vértices, faces, peso 0..1 de cada vértice em `at`)"""
    w = np.asarray(at, float)
    for _ in range(passes):
        e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        _, first, inv = np.unique(e[:, 0] * len(v) + e[:, 1], return_index=True, return_inverse=True)
        u = e[first]
        cut = (np.linalg.norm(v[u[:, 0]] - v[u[:, 1]], axis=1) > longest) & (w[u] > 0).any(1)
        if not cut.any():
            break
        new = np.full(len(u), -1)
        new[cut] = len(v) + np.arange(cut.sum())
        m = new[inv.reshape(-1)].reshape(-1, 3)  # ponto novo de cada lado da face
        v, w = np.vstack([v, v[u[cut]].mean(1)]), np.r_[w, w[u[cut]].mean(1)]
        n = (m >= 0).sum(1)
        out = [f[n == 0]]
        k = n == 3
        (a, b, c), (x, y, z) = f[k].T, m[k].T
        out += [np.column_stack(q) for q in ((a, x, z), (x, b, y), (z, y, c), (x, y, z))]
        for count, lead in ((1, lambda q: q >= 0), (2, lambda q: q < 0)):
            k = n == count
            turn = (np.argmax(lead(m[k]), axis=1)[:, None] + np.arange(3)) % 3  # o lado diferente vem primeiro
            (a, b, c), (x, y, z) = np.take_along_axis(f[k], turn, 1).T, np.take_along_axis(m[k], turn, 1).T
            out += [np.column_stack(q) for q in (((a, x, c), (x, b, c)) if count == 1 else ((c, z, y), (a, b, y), (a, y, z)))]
        f = np.vstack(out)
    return v, f, w


def _grooved(c, st: Settings, plain):
    """A barra com as ranhuras cavadas na própria parede, com triângulos pequenos: lisas, e a malha segue fechada."""
    from scipy.ndimage import map_coordinates
    turned = trimesh.Trimesh(plain.vertices @ c.R, plain.faces, process=False)
    on = Retention(Result(None, None, None, 0, 0, 1, 1, cache=c, plain=turned), st).on
    v, f, w = _halve(np.asarray(plain.vertices, float), np.asarray(plain.faces, np.int64), on)
    k = np.nonzero(w > 0)[0]
    p = v[k]
    at = ((p - [c.xs[0], c.ys[0], c.zs[0]]) / c.h).T
    val = lambda a, q=at: map_coordinates(a, q, order=1, mode="nearest")  # noqa: E731
    n = np.column_stack([val(c.field, at + e[:, None]) - val(c.field, at - e[:, None]) for e in np.eye(3)])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-6)[:, None]
    up = p[:, 2] - val(c.zm, at[:2])
    most = np.clip(val(_room(c, st).astype(np.float32)), 0, st.groove_depth)
    force = _fade(c, p[:, 0], p[:, 1], up, val(c.heights(st).astype(np.float32), at[:2]), st) * w[k]
    v[k] = p - n * (_wave(up, st) * most * force)[:, None]
    return trimesh.Trimesh(v, f, process=False)


def _carve(c, f, st: Settings, plain):
    """(campo da barra com a retenção cavada, esferas das covinhas: elas são cortadas direto, redondas de verdade)."""
    if st.grooves:
        up = c.up
        wave = _wave(up, st)
        wave = wave * _fade(c, c.X[:, :, None], c.Y[:, :, None], up, c.heights(st)[:, :, None], st)
        return f + (wave * np.clip(_room(c, st), 0, st.groove_depth)).astype(np.float32), None
    turned = trimesh.Trimesh(plain.vertices @ c.R, plain.faces, process=False)
    mark = Retention(Result(None, None, None, 0, 0, 1, 1, cache=c, plain=turned), st)
    f = f.copy()
    a = st.dot_size / 2
    spots = mark.dots(st)
    for p, n, t in zip(*spots):
        R = (a * a + t * t) / (2 * t)
        q = p + n * (R - t)  # a esfera fica quase toda fora: só a calota cava
        i, j, k = (slice(max(int((p[x] - a - 0.4 - o[0]) / c.h), 0), int((p[x] + a + 0.4 - o[0]) / c.h) + 2)
                   for x, o in enumerate((c.xs, c.ys, c.zs)))
        away = np.sqrt((c.X[i, j][:, :, None] - q[0]) ** 2 + (c.Y[i, j][:, :, None] - q[1]) ** 2 + (c.zs[k] - q[2]) ** 2)
        over = (c.X[i, j][:, :, None] - p[0]) * n[0] + (c.Y[i, j][:, :, None] - p[1]) * n[1] + (c.zs[k] - p[2]) * n[2]
        f[i, j, k] = np.maximum(f[i, j, k], np.minimum(R - away, LENS - over).astype(np.float32))
    return f, _balls(*spots, a)


def _balls(p, n, deep, a):
    """Calotas de raio `a` e fundo `deep` para cavar em cada ponto. A esfera é cortada logo acima da parede: inteira,
    ela alcançaria o que estiver em frente."""
    import manifold3d as mf
    if not len(p):
        return mf.Manifold()
    out = []
    for q, u, t in zip(p, n, deep):
        R = float((a * a + t * t) / (2 * t))
        ball = mf.Manifold.sphere(R, 32).translate([float(x) for x in q + u * (R - t)])
        out.append(ball.trim_by_plane([float(-x) for x in u], float(-(q @ u) - LENS)))
    return mf.Manifold.batch_boolean(out, mf.OpType.Add)


def _sample(vol, pts, xs, ys, zs, h):
    i = np.rint((pts - [xs[0], ys[0], zs[0]]) / h).astype(int)
    i = np.clip(i, 0, np.array(vol.shape) - 1)
    return vol[i[:, 0], i[:, 1], i[:, 2]]


# ---------- modelagem ----------
def _rise(up, pts, implants):
    """Altura acima de onde a supraestrutura acaba: a margem ou, junto de um implante, o alto da conexão."""
    up = np.array(up, float)
    for base, d, im, _rc in implants:
        q = pts - base
        s = q @ d
        near = np.einsum("ij,ij->i", q, q) - s * s < (im.base_radius + 1.0) ** 2
        up[near] = np.minimum(up[near], s[near] - COLLAR)
    return up


class Walls:
    """Parede da supraestrutura, para as cores da modelagem: da barra até a face de fora da prótese e vice-versa."""

    def __init__(self, mesh, axis, implants, shape, margin):
        from scipy.spatial import cKDTree
        R = frame(axis)
        keep = _outer_faces(mesh.vertices @ R.T, mesh.faces, mesh.face_normals @ R.T, _turned(implants, R), finish_lines(mesh), R)
        self.outside = np.zeros(len(mesh.vertices), bool)
        self.outside[np.unique(mesh.faces[keep])] = True
        self._outer = cKDTree(_sample_faces(mesh.triangles[keep], 0.15)[0])
        if shape is not None:
            self.set_bar(shape)
        self._margin = closed_curve(margin)
        self._line = cKDTree(self._margin)
        self.axis = unit(axis)
        self._implants = _turned(implants, np.eye(3))

    def rise(self, pts):
        return _rise((pts - self._margin[self._line.query(pts)[1]]) @ self.axis, pts, self._implants)

    def _lack(self, tree, pts, wall):
        d = tree.query(pts, distance_upper_bound=wall, workers=-1 if len(pts) > 20000 else 1)[0]
        out = np.zeros(len(pts))
        i = np.nonzero(np.isfinite(d))[0]
        if len(i):
            # nada onde a supraestrutura acaba em zero; parede cheia 1,2 mm acima
            out[i] = np.maximum(wall * np.clip((self.rise(pts[i]) - 0.2) / 1.0, 0, 1) - d[i], 0)
        return out

    def thinnest(self, pts) -> float:
        """Menor parede (mm) entre a barra e a face de fora, da altura em que ela já é pedida inteira para cima."""
        pts = pts[self.rise(pts) > 1.2]
        if not len(pts):
            return float("nan")
        return float(np.percentile(np.minimum(self._outer.query(pts, distance_upper_bound=4.0, workers=-1)[0], 4.0), 0.5))

    def set_bar(self, shape):
        from scipy.spatial import cKDTree
        self._bar = cKDTree(_sample_faces(shape.triangles, 0.15)[0])

    def lack_bar(self, pts, wall):
        """Quanto falta de parede (mm) em pontos da barra."""
        return self._lack(self._outer, pts, wall)

    def lack_outside(self, pts, idx, wall):
        """Quanto falta de parede (mm) nos vértices `idx` da prótese; 0 nos que não são da face de fora."""
        out = np.zeros(len(pts))
        k = self.outside[idx]
        if k.any():
            out[k] = self._lack(self._bar, pts[k], wall)
        return out


class Brush:
    """Escultura de uma malha: pôr, tirar, alisar e puxar. `locked`: vértices que não se mexem (conexões e canais)."""

    def __init__(self, mesh: trimesh.Trimesh, locked=None):
        from scipy import sparse
        self.V, self.F = np.array(mesh.vertices, float), np.asarray(mesh.faces)
        self._lines = finish_lines(mesh)
        n, m = len(self.V), len(self.F)
        e = mesh.edges_unique
        self._adj = sparse.csr_matrix((np.ones(2 * len(e), np.float32), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                                      shape=(n, n))
        self._deg = np.maximum(np.asarray(self._adj.sum(1)).ravel(), 1)
        self._vf = sparse.csr_matrix((np.ones(3 * m, np.int8), (self.F.ravel(), np.repeat(np.arange(m), 3))), shape=(n, m))
        self.free = np.ones(n, bool) if locked is None else ~locked

    def mesh(self) -> trimesh.Trimesh:
        return set_finish(trimesh.Trimesh(self.V.copy(), self.F, process=False), self._lines)

    def normals(self, idx) -> np.ndarray:
        rows = self._vf[idx]
        t = self.V[self.F[rows.indices]]
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        who = np.repeat(np.arange(len(idx)), np.diff(rows.indptr))
        n = np.column_stack([np.bincount(who, fn[:, k], len(idx)) for k in range(3)])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    _tree = _tree_of = None
    _moved = 0.0  # quanto algum vértice pode ter andado desde que a árvore foi feita

    def prepare(self):
        """Árvore dos vértices, para achar os de perto sem olhar a malha toda; as pinceladas a reaproveitam."""
        from scipy.spatial import cKDTree
        if self._tree_of is not self.V or self._moved > 2.5:
            self._tree, self._tree_of, self._moved = cKDTree(self.V, balanced_tree=False, compact_nodes=False), self.V, 0.0

    def near(self, center, radius):
        """Vértices em volta de um ponto."""
        self.prepare()
        return np.array(self._tree.query_ball_point(center, radius), dtype=int)

    def _add(self, idx, step):
        self.V[idx] += step
        self._moved += float(np.sqrt((step * step).sum(1).max(initial=0)))

    def region(self, face, center, radius):
        """Vértices ligados à face clicada dentro do raio, e o peso de cada um (1 no centro, 0 na borda)."""
        from scipy.sparse.csgraph import connected_components
        self.prepare()
        idx = np.array(self._tree.query_ball_point(center, radius + self._moved), dtype=int)
        idx = idx[np.linalg.norm(self.V[idx] - center, axis=1) < radius]
        idx = np.union1d(idx, self.F[face])
        lab = connected_components(self._adj[idx][:, idx], directed=False)[1]
        seed = lab[np.searchsorted(idx, self.F[face])]
        idx = idx[np.isin(lab, seed)]
        w = np.clip(1 - ((self.V[idx] - center) ** 2).sum(1) / radius ** 2, 0, 1) ** 2
        return idx, w * self.free[idx]

    def push(self, idx, w, amount):
        """Põe (amount > 0) ou tira material: a região anda junto na normal média, sem abrir ondas."""
        n = self.normals(idx)
        mean = (n * w[:, None]).sum(0)
        k = np.linalg.norm(mean)
        if k > 1e-9:
            self._add(idx, np.outer(w * amount, mean / k))

    def smooth(self, idx, w, amount, rounds=4):
        for _ in range(rounds):
            avg = (self._adj[idx] @ self.V) / self._deg[idx, None]
            self._add(idx, (w * amount)[:, None] * (avg - self.V[idx]))

    def level(self, idx, w, amount, fill=False):
        """Leva a região ao plano médio dela; com `fill`, só sobe o que está abaixo (tapa buracos)."""
        if w.sum() < 1e-9:
            return
        n = (self.normals(idx) * w[:, None]).sum(0)
        n /= max(np.linalg.norm(n), 1e-9)
        d = (self.V[idx] - (self.V[idx] * w[:, None]).sum(0) / w.sum()) @ n
        if fill:
            d = np.minimum(d - np.percentile(d, 60), 0)
        self._add(idx, -np.outer(np.minimum(w * amount * 2, 1) * d, n))

    def pull(self, idx, w, start, delta):
        self._add(idx, start + np.outer(w, delta) - self.V[idx])


def locked(mesh, axis, implants) -> np.ndarray:
    """Vértices das conexões e dos canais, que a escultura da prótese não pode mexer."""
    out = np.zeros(len(mesh.vertices), bool)
    n = mesh.vertex_normals
    for im in implants:
        q = mesh.vertices - im.base
        s = q @ im.axis
        r = np.linalg.norm(q - s[:, None] * im.axis, axis=1)
        inward = np.einsum("ij,ij->i", n, q - s[:, None] * im.axis) < 0
        out |= (r < im.base_radius) & (s < COLLAR) & (s > -3)
        out |= (r < im.top_radius + 1.5) & inward & (np.abs(n @ im.axis) < 0.8)
    if not implants:  # o interior das coroas assenta nos dentes
        R = frame(axis)
        out[mesh.faces[_inner_faces(mesh.vertices @ R.T, mesh.faces, mesh.face_normals @ R.T, finish_lines(mesh), R)]] = True
    return out


def thicken(mesh: trimesh.Trimesh, axis, implants, shape, margin, wall: float, blend=1.2):
    """Engrossa a prótese por fora onde a barra passou da parede mínima: uma camada lisa a `wall` da barra, por igual,
    fundida à forma original com raio `blend`. O resto da prótese, os canais e as conexões ficam como estavam.
    Devolve (malha, mm acrescentados)."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.spatial import cKDTree
    walls = Walls(mesh, axis, implants, shape, margin)
    out = np.nonzero(walls.outside)[0]
    if walls.lack_outside(mesh.vertices[out], out, wall).max(initial=0) < 0.05 \
            and walls.lack_bar(shape.vertices, wall).max(initial=0) < 0.05:
        return mesh, 0.0
    R = frame(axis)
    v, sv = mesh.vertices @ R.T, shape.vertices @ R.T
    c = _Case.__new__(_Case)
    c.h = h = max(0.15, float((np.prod(np.ptp(sv, axis=0) + 2 * wall + 4) / MAX_CELLS) ** (1 / 3)))
    c.xs, c.ys, c.zs = _grid(sv, h, wall + blend + 0.5)
    bar = gaussian_filter(c.signed(trimesh.Trimesh(sv, shape.faces, process=False)), 1.2)
    old = c.signed(trimesh.Trimesh(v, mesh.faces, process=False))

    # altura acima de onde a supraestrutura acaba: antes disso não se põe nada
    X, Y = np.meshgrid(c.xs, c.ys, indexing="ij")
    line = walls._margin @ R.T
    d, k = cKDTree(line[:, :2]).query(np.column_stack([X.ravel(), Y.ravel()]), k=6)
    w = 1 / (d + 0.3) ** 2
    zm = ((line[k, 2] * w).sum(1) / w.sum(1)).reshape(X.shape)
    import shapely
    gum, nz = _underside(v, mesh.faces, mesh.face_normals @ R.T, c.xs, c.ys)
    under = np.isfinite(gum) & (nz < UNDERSIDE) & shapely.contains_xy(shapely.Polygon(line[:, :2]), X, Y)
    zm = gaussian_filter(np.where(under, np.maximum(gum, zm), zm), 0.3 / h)
    up = c.zs[None, None, :] - zm[:, :, None]
    imps = _turned(implants, R)
    for b, a, im, _rc in imps:
        qx, qy, qz = X[:, :, None] - b[0], Y[:, :, None] - b[1], c.zs[None, None, :] - b[2]
        t = qx * a[0] + qy * a[1] + qz * a[2]
        r = np.sqrt(np.maximum(qx * qx + qy * qy + qz * qz - t * t, 0))
        up = np.where(r < im.base_radius + 1.5, np.minimum(up, t - COLLAR), up)
    ramp = gaussian_filter(np.clip((up - 0.1) / 1.1, 0, 1).astype(np.float32), 0.3 / h)
    skin = bar - np.float32(wall + 0.04) * ramp + 2 * (1 - ramp) ** 2 + 4 * np.clip(-up, 0, 1).astype(np.float32)  # conexões e gengiva: nada
    new = np.maximum(_smin(old, skin, blend) + 0.03, skin - blend)  # 0,03: longe da barra vale a malha original
    for q, d, sc, rc in _bores(mesh, axis, implants):  # canais abertos, também no material novo e até sair dele
        q, d = R @ q, R @ d
        qx, qy, qz = X[:, :, None] - q[0], Y[:, :, None] - q[1], c.zs[None, None, :] - q[2]
        t = qx * d[0] + qy * d[1] + qz * d[2]
        away = np.sqrt(np.maximum(qx * qx + qy * qy + qz * qz - t * t, 0))
        new = np.where(t > sc[0] - 1, np.maximum(new, np.interp(t, sc, rc) + 0.08 - away), new)
    patch = c.surface(new.astype(np.float32))
    at = ((patch.vertices - [c.xs[0], c.ys[0], c.zs[0]]) / h).T
    added = float(map_coordinates(old, at, order=1, mode="nearest").max())
    if added < 0.05:
        return mesh, 0.0
    r = (_solid(trimesh.Trimesh(v, mesh.faces, process=False)) + _solid(patch)).decompose()
    r = max(r, key=lambda q: q.volume()).to_mesh64()
    out = trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3] @ R, np.asarray(r.tri_verts), process=False)
    set_finish(out, finish_lines(mesh))
    return out, added

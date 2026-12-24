"""Scanbodies largos: barras de escaneamento deitadas sobre o pilar (ex.: Axisbody, com formatos de triângulo,
quadrado e círculo). A busca de pontas estreitas de `detect` não os vê. Aqui:

1. pontos de partida: os picos das peças que se destacam da arcada;
2. pose: registro rígido ponto-a-plano (ICP aparado) a partir de muitos giros, inclinações e deslocamentos;
3. modelo: cada peça da biblioteca é refinada a partir da pose achada (todas têm o pilar na origem);
4. nota: só a superfície que o scanner enxerga conta — a distância dos pontos do escaneamento até a peça e quanto do
   alto da peça (faces voltadas para cima) aparece no escaneamento. A parte de baixo da barra e o pilar dentro da
   gengiva não aparecem em escaneamento nenhum e não podem pesar.
"""

from __future__ import annotations

import os

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

from .library import MAX_RADIUS, ScanbodyEntry

import os as _os
_DEBUG = bool(_os.environ.get("SCOPE_DEBUG"))
NEAR = 0.6  # mm: ponto do escaneamento considerado "sobre a peça"
SEEN = 0.12  # mm: ponto do alto da peça que aparece no escaneamento
SEEN_REACH = 0.4  # mm: vértice mais longe que isto = buraco no escaneamento
MAX_ERR = 0.09  # mm: erro mediano aceito (peças impressas e escaneamentos suavizados ficam em 0,03 a 0,06)
MIN_SEEN = 0.55  # fração do alto da peça que precisa aparecer
# os mesmos limites quando o usuário já disse que há uma peça ali (clique ou área pintada)
TOLD_ERR = 0.13
TOLD_SEEN = 0.4


def is_wide(entry: ScanbodyEntry) -> bool:
    try:
        return entry.radius > MAX_RADIUS
    except Exception:  # noqa: BLE001
        return False


def _frame(up):
    up = np.asarray(up, float); up = up / np.linalg.norm(up)
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0]); a /= np.linalg.norm(a)
    return a, np.cross(up, a), up


def _apply(m, p):
    return p @ m[:3, :3].T + m[:3, 3]


def _rotvec(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    kk = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * kk + (1 - np.cos(th)) * kk @ kk


def _icp(src, tgt, tgtn, tree, m, iters=30, trim=0.7, maxd=1.5):
    """ICP ponto-a-plano aparado (os piores pares, de partes que o scanner não vê ou de vizinhas, ficam de fora)."""
    for _ in range(iters):
        x = _apply(m, src)
        d, j = tree.query(x)
        lim = min(maxd, max(float(np.quantile(d, trim)), 0.05))
        s = d <= lim
        if s.sum() < 20:
            break
        p, q, n = x[s], tgt[j[s]], tgtn[j[s]]
        c = p.mean(0)  # em torno do centro: as contas ficam estáveis longe da origem e a volta some quando a pose para
        a = np.c_[_cross(p - c, n), n]
        b = -np.einsum("ij,ij->i", p - q, n)
        sol = np.linalg.solve(a.T @ a + np.eye(6) * 1e-9, a.T @ b)
        st = np.eye(4); st[:3, :3] = _rotvec(sol[:3]); st[:3, 3] = sol[3:] + c - st[:3, :3] @ c
        m = st @ m
        if np.linalg.norm(sol) < 1e-4:  # ~1 µm
            break
    return m


def _par(x) -> int:
    """Consultas grandes à árvore usam todos os núcleos; nas pequenas, criar threads custa mais que ganha."""
    return -1 if np.size(x) > 90000 else 1


def _cross(a, b):
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


def _icp_batch(src, tgt, tgtn, tree, ms, iters=4, trim=0.7, maxd=1.5):
    """O mesmo ICP ponto-a-plano aparado, para várias poses de uma vez (ms: k×4×4). Uma consulta à árvore e
    uma solução 6×6 por pose em cada volta, tudo vetorizado: dezenas de vezes mais rápido que um laço."""
    ms = np.array(ms, float)
    k, n = len(ms), len(src)
    for _ in range(iters):
        x = np.matmul(src, ms[:, :3, :3].transpose(0, 2, 1)) + ms[:, None, :3, 3]
        d, j = tree.query(x.reshape(-1, 3), workers=_par(x))
        d = d.reshape(k, n); j = j.reshape(k, n)
        lim = np.clip(np.quantile(d, trim, axis=1), 0.05, maxd)
        w = (d <= lim[:, None]).astype(float)
        q, nn = tgt[j], tgtn[j]
        a = np.concatenate([_cross(x, nn), nn], axis=2)  # k×n×6
        b = -((x - q) * nn).sum(-1)
        aw = (a * w[..., None]).transpose(0, 2, 1)  # k×6×n
        ata = aw @ a + np.eye(6) * 1e-9
        atb = aw @ b[..., None]
        sol = np.linalg.solve(ata, atb)[..., 0]
        th = np.linalg.norm(sol[:, :3], axis=1)
        kk = np.zeros((k, 3, 3))
        ax = sol[:, :3] / np.maximum(th, 1e-12)[:, None]
        kk[:, 0, 1], kk[:, 0, 2], kk[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
        kk[:, 1, 0], kk[:, 2, 0], kk[:, 2, 1] = ax[:, 2], -ax[:, 1], ax[:, 0]
        r = np.eye(3) + np.sin(th)[:, None, None] * kk + (1 - np.cos(th))[:, None, None] * (kk @ kk)
        st = np.tile(np.eye(4), (k, 1, 1)); st[:, :3, :3] = r; st[:, :3, 3] = sol[:, 3:]
        ms = st @ ms
        if np.abs(sol).max() < 1e-6:
            break
    x = np.matmul(src, ms[:, :3, :3].transpose(0, 2, 1)) + ms[:, None, :3, 3]
    med = np.median(tree.query(x.reshape(-1, 3), workers=_par(x))[0].reshape(k, n), axis=1)
    return ms, med


def raised_seeds(scan: trimesh.Trimesh, up, cell: float = 0.5, open_radius: float = 9.0, min_height: float = 2.0,
                 spacing: float = 5.5, limit: int = 30) -> list[np.ndarray]:
    """Pontos de partida espalhados (a cada `spacing` mm) sobre tudo o que se destaca da arcada (top-hat largo do
    mapa de alturas): as barras ficam cobertas por vários, qualquer que seja o formato ou a inclinação."""
    a, b, up = _frame(up)
    v = np.asarray(scan.vertices, float)
    u, w, h = v @ a, v @ b, v @ up
    iu = np.floor((u - u.min()) / cell).astype(int)
    iw = np.floor((w - w.min()) / cell).astype(int)
    shape = (iu.max() + 1, iw.max() + 1)
    if shape[0] * shape[1] > 6_000_000:
        return []
    grid = np.full(shape, -np.inf)
    np.maximum.at(grid, (iu, iw), h)
    empty = ~np.isfinite(grid)
    grid[empty] = float(np.percentile(h, 2))
    r = int(round(open_radius / cell))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    top = grid - ndimage.grey_opening(grid, footprint=(xx ** 2 + yy ** 2) <= r * r)
    top[ndimage.binary_dilation(empty, iterations=2)] = 0
    hi = (top[iu, iw] >= min_height) & (h >= grid[iu, iw] - 1.0)  # o alto das peças elevadas
    pts = v[hi]
    if len(pts) == 0:
        return []
    order = np.argsort(-(pts @ up))  # dos mais altos para baixo
    pts = pts[order]
    free = np.ones(len(pts), bool)
    out: list[np.ndarray] = []
    for k in range(len(pts)):  # o mais alto ainda livre vira ponto de partida e tira os vizinhos da lista
        if not free[k]:
            continue
        out.append(pts[k].copy())
        if len(out) >= limit:
            break
        free &= np.linalg.norm(pts - pts[k], axis=1) > spacing
    return out


_MODELS: dict = {}


def _shape_key(e: ScanbodyEntry) -> str:
    """Mesma malha (mesmo desenho de barra repetido em pastas de sistemas diferentes) → mesma chave."""
    import hashlib
    v = np.round(np.asarray(e.mesh.vertices, float), 3)
    return hashlib.md5(v.tobytes()).hexdigest() + f"|{e.platform_z:.3f}"


def _model(e: ScanbodyEntry) -> "_Model":
    k = _shape_key(e)
    md = _MODELS.get(k)
    if md is None:
        md = _MODELS[k] = _Model(e)
    return md


class _Model:
    """Amostras de uma peça da biblioteca: tudo (para o registro) e o alto visível (para a nota)."""

    def __init__(self, e: ScanbodyEntry):
        self.entry = e
        m = e.mesh
        pts, fi = trimesh.sample.sample_surface_even(m, 3000, seed=1)
        pts = np.asarray(pts, float)
        keep = pts[:, 2] > e.platform_z + 3.0  # o pilar dentro da gengiva não aparece
        self.src = pts[keep] if keep.sum() > 200 else pts
        tp, tf = trimesh.sample.sample_surface_even(m, 4000, seed=2)
        tn = np.asarray(m.face_normals)[tf]
        top = (tn[:, 2] > 0.5) & (np.asarray(tp)[:, 2] > e.platform_z + 3.0)
        self.top = np.asarray(tp, float)[top]
        self.mesh = m
        # superfície densa com normais: distância ponto-a-plano até a amostra mais próxima ≈ distância à superfície
        dp, df = trimesh.sample.sample_surface_even(m, 25000, seed=3)
        self.dense = np.asarray(dp, float)
        self.dense_n = np.asarray(m.face_normals, float)[df]
        self.dense_tree = cKDTree(self.dense)


def _grade(model: _Model, m, loc, locn, tree):
    """(erro mediano dos pontos do escaneamento sobre a peça, fração do alto da peça que aparece no escaneamento,
    quantos pontos do escaneamento a peça explica). O último separa versões da mesma barra que só diferem embaixo
    (ex.: com e sem o cilindro sob a barra): a que explica mais do escaneamento é a que está na boca."""
    top = _apply(m, model.top)
    seen = 0.0
    if len(top):  # até a superfície do escaneamento, não até o vértice: faces planas costumam vir com poucos vértices
        d, j = tree.query(top)
        plane = np.abs(np.einsum("ij,ij->i", top - loc[j], locn[j]))
        seen = float((np.where(d < SEEN_REACH, np.minimum(plane, d), d) <= SEEN).mean())
    # pontos do escaneamento perto da peça: a distância deles até a superfície dela (ponto-a-plano)
    # (no referencial da peça, que já está indexada: a transformação é rígida e as distâncias são as mesmas)
    own = (loc - m[:3, 3]) @ m[:3, :3]
    d0, j = model.dense_tree.query(own, distance_upper_bound=NEAR)
    ok = np.isfinite(d0)
    if ok.sum() < 50:
        return np.inf, seen, 0
    d = np.abs(np.einsum("ij,ij->i", own[ok] - model.dense[j[ok]], model.dense_n[j[ok]]))
    return (float(np.median(d)) if len(d) > 50 else np.inf), seen, int((d <= 0.1).sum())


def _score(err, seen, explained):
    """Menor é melhor: erro, alto da peça à vista e parte do escaneamento explicada (relativa ao melhor modelo)."""
    return 6 * err + 0.5 * (1 - seen) + 1.5 * (1 - explained)


def _starts(model: "_Model", seed, up, spins=12, tilts=((0.0, 0.0),) + tuple((25.0, az) for az in (0, 90, 180, 270))):
    """Poses iniciais: eixo do implante perto de `up` (até ~30° de inclinação), giros completos, com o alto da peça
    sobre o ponto de partida."""
    a, b, up = _frame(up)
    base = np.column_stack([a, b, up])
    hi = model.top.mean(0) if len(model.top) else model.src.mean(0)
    out = []
    for tilt, az in tilts:
        ax = np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.0])
        rt = _rotvec(ax * np.radians(tilt))
        for k in range(spins):
            t = 2 * np.pi * k / spins
            rz = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])
            r = base @ rt @ rz
            m = np.eye(4); m[:3, :3] = r; m[:3, 3] = seed - r @ hi
            out.append(m)
    return out


def identify_wide(scan: trimesh.Trimesh, entries: list, up, progress=None, points=None, told: bool = False,
                  full: trimesh.Trimesh | None = None) -> list:
    """Acha os scanbodies largos. Devolve [(Site, [Fit, …] do melhor para o pior)] por peça achada.
    Com `points` (cliques do usuário em cima das peças), procura só em volta deles: bem mais rápido. `told`: o
    usuário garante que há uma peça ali, e os limites de aceitação são mais brandos. `full`:
    quando `scan` é só um recorte (área pintada), o escaneamento inteiro, que decide o modelo e a nota."""
    max_err, min_seen = (TOLD_ERR, TOLD_SEEN) if told else (MAX_ERR, MIN_SEEN)
    from .detect import Fit, Site  # import tardio: detect importa este módulo
    say = progress or (lambda _m: None)
    uniq, seen_paths = [], set()
    for e in entries:
        if str(e.path) not in seen_paths:
            seen_paths.add(str(e.path)); uniq.append(e)
    if not uniq:
        return []
    shapes: dict = {}  # formato → entradas com essa mesma malha
    for e in uniq:
        shapes.setdefault(_shape_key(e), []).append(e)
    models = [_model(g[0]) for g in shapes.values()]
    twins = {id(_model(g[0])): g for g in shapes.values()}
    v = np.asarray(scan.vertices, float)
    vn = np.asarray(scan.vertex_normals, float)
    scan_v, scan_n, vtree = v, vn, cKDTree(v)
    reach = max(float(np.ptp(md.src, axis=0).max()) for md in models) * 0.6 + 4.0
    # peças de referência para achar a pose: a mais curta de cada largura (cabe em qualquer barra daquela
    # largura sem sobrar); larguras diferentes são desenhos diferentes de barra
    by_w: dict = {}
    for md in models:
        ext = np.sort(np.ptp(md.src, axis=0))
        by_w.setdefault(round(float(ext[0]) * 2) / 2, []).append(md)
    refs = [min(g, key=lambda md: float(np.ptp(md.src, axis=0).max())) for g in by_w.values()]
    up = np.asarray(up, float)
    rng = np.random.default_rng(0)

    fv, fn, ftree = v, vn, vtree
    if full is not None:
        fv, fn = np.asarray(full.vertices, float), np.asarray(full.vertex_normals, float)
        ftree = cKDTree(fv)

    def region(c, cap, seed=0, whole=False):
        v, vn, tree = (fv, fn, ftree) if whole else (scan_v, scan_n, vtree)
        idx = np.asarray(tree.query_ball_point(c, reach), int)
        if len(idx) > cap:
            idx = idx[np.random.default_rng(seed).choice(len(idx), cap, replace=False)]
        return v[idx], vn[idx]

    results = []
    for up_try in (up,):  # o "para cima" da arcada vem de estimate_up (o mesmo da busca dos scanbodies comuns)
        seeds = raised_seeds(scan, up_try)
        if points is not None:  # o próprio clique e os pontos altos da mesma peça em volta dele
            seeds = [q for p in points for q in [np.asarray(p, float)] +
                     [x for x in seeds if np.linalg.norm(x - p) < 10.0][:2]]
        # 1) pose da peça de referência a partir de cada ponto de partida
        cands = []
        covered = []  # superfícies das peças já bem encaixadas
        def seed_fit(seed):
            """Pose da peça de referência a partir de um ponto de partida: (erro, matriz, centro, modelo) ou None."""
            loc, locn = region(seed, 12000, seed=int(abs(seed).sum() * 1000) % (2 ** 31))
            if len(loc) < 300:
                return None
            tree = cKDTree(loc)
            best = None
            tries = []
            for ref in refs:  # varredura rápida de todos os giros (de uma vez); só os melhores são refinados
                sub = ref.src[:: max(1, len(ref.src) // 150)]
                ms, med = _icp_batch(sub, loc, locn, tree, _starts(ref, seed, up_try), iters=4)
                tries += [(float(med[i]), ms[i], ref) for i in range(len(ms))]
            tries.sort(key=lambda t: t[0])
            for ref in refs:
                top6 = [m for _, m, r in tries[:6] if r is ref]
                if not top6:
                    continue
                sub = ref.src[:: max(1, len(ref.src) // 300)]
                ms, med = _icp_batch(sub, loc, locn, tree, top6, iters=15)
                i = int(np.argmin(med))
                if best is None or med[i] < best[0]:
                    best = (float(med[i]), ms[i], ref)
            if best is None:
                return None
            # a mediana acima inclui partes que o scanner não vê (só serve para comparar giros); a nota de verdade
            # é a distância do escaneamento até a peça
            m = _icp(best[2].src, loc, locn, tree, best[1], iters=20, trim=0.6)
            err, _, _ = _grade(best[2], m, loc, locn, tree)
            return err, m, _apply(m, best[2].src).mean(0), best[2]

        # os pontos de partida são independentes: vários ao mesmo tempo (a consulta à árvore e a álgebra liberam
        # o GIL); entre um lote e outro, os que caem numa peça já bem encaixada são pulados
        from concurrent.futures import ThreadPoolExecutor
        nthreads = max(1, min(8, (os.cpu_count() or 2)))
        todo = list(seeds)
        with ThreadPoolExecutor(nthreads) as ex:
            while todo:
                say("loading.search")
                todo = [sd for sd in todo if not any(t.query(sd)[0] < 1.0 for t in covered)]
                batch, todo = todo[:nthreads], todo[nthreads:]
                for r in ex.map(seed_fit, batch):
                    if r is None:
                        continue
                    err, m, c, md = r
                    if err < max(0.12, max_err):
                        cands.append((err, m, c))
                        if err < 0.06:
                            covered.append(cKDTree(_apply(m, md.src)))
        # 2) uma pose por peça (as que caem no mesmo lugar são a mesma barra)
        cands.sort(key=lambda c: c[0])
        if _DEBUG:
            print("candidatos", len(cands), "de", len(seeds), [round(c[0], 3) for c in cands[:8]])
        poses = []
        for sc, m, c in cands:
            if all(np.linalg.norm(c - pc) > 5.0 for _, _, pc in poses):
                poses.append((sc, m, c))
        # 3) cada modelo da biblioteca, refinado a partir da pose, no escaneamento em resolução cheia
        for _, m0, c in poses:
            say("loading.search")
            loc, locn = region(c, 60000, whole=True)
            tree = cKDTree(loc)
            graded = []

            def model_fit(md):
                m = _icp(md.src[::4], loc, locn, tree, m0, iters=25)
                m = _icp(md.src, loc, locn, tree, m, iters=20, trim=0.6)
                return md, m, _grade(md, m, loc, locn, tree)

            with ThreadPoolExecutor(nthreads) as ex:
                for md, m, (err, seen, expl) in ex.map(model_fit, models):
                    if np.isfinite(err):  # o mesmo encaixe vale para as cópias desta malha
                        graded += [(Fit(e, m, err, seen, seen), expl) for e in twins[id(md)]]
            top_expl = max([x for _, x in graded], default=1) or 1
            graded.sort(key=lambda g: _score(g[0].rms, g[0].inliers, g[1] / top_expl))
            fits = [f for f, _ in graded]
            if _DEBUG:
                print("pose", np.round(c, 1), [(f.entry.name, round(f.rms, 3), round(f.inliers, 2)) for f in fits[:3]])
            if not fits or fits[0].rms > max_err or fits[0].inliers < min_seen:
                continue
            bf = fits[0]
            centre = _apply(bf.matrix, bf.entry.mesh.vertices).mean(0)
            if any(np.linalg.norm(centre - pc) < 5.0 for pc, _ in results):
                continue
            axis = bf.matrix[:3, :3] @ np.array([0, 0, 1.0])
            plat = _apply(bf.matrix, np.array([[0, 0, bf.entry.platform_z]]))[0]
            site = Site(plat + axis * 2.0, axis / np.linalg.norm(axis), bf.inliers)
            results.append((centre, (site, fits)))
        if results:
            break
    return [x for _, x in results]


def refit_wide(scan: trimesh.Trimesh, entry: ScanbodyEntry, start: np.ndarray):
    """Encaixa outro modelo de barra a partir da pose atual (troca de modelo feita à mão). Devolve o Fit."""
    from .detect import Fit
    md = _model(entry)
    v = np.asarray(scan.vertices, float)
    vn = np.asarray(scan.vertex_normals, float)
    c = _apply(start, md.src).mean(0)
    idx = np.asarray(cKDTree(v).query_ball_point(c, float(np.ptp(md.src, axis=0).max()) * 0.6 + 4.0))
    loc, locn = v[idx], vn[idx]
    tree = cKDTree(loc)
    best = None
    flip = np.eye(4); flip[:2, :2] = [[-1, 0], [0, -1]]  # meia volta no eixo do implante
    for m0 in (start, start @ flip):
        m = _icp(md.src[::2], loc, locn, tree, m0, iters=25)
        m = _icp(md.src, loc, locn, tree, m, iters=20, trim=0.6)
        err, seen, _ = _grade(md, m, loc, locn, tree)
        sc = (1 - seen) + 6 * err
        if best is None or sc < best[0]:
            best = (sc, Fit(entry, m, err, seen, seen))
    return best[1]

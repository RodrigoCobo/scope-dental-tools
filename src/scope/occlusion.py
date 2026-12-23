"""Fechamento da mordida (algoritmo próprio do Scope).

O resultado é uma transformação rígida da arcada inferior em relação à superior; quem chama decide
qual arcada fica parada (a transformação inversa move a superior).

Etapas:

1. **Referencial de cada arcada, independente da pose.** Eixo oclusal = menor eixo principal,
   orientado pela soma das normais (para onde os dentes apontam). Os pontos usados na avaliação 3D
   são os da face oclusal de cada arcada.
2. **Busca 2,5D** (`heightmap.py`), em três níveis. Uma grade grossa de giros (360°) e
   deslocamentos no plano oclusal escolhe vários candidatos diferentes entre si; cada um é varrido
   de novo numa grade média ao redor; os melhores são refinados continuamente (Nelder-Mead),
   reaplicando a inclinação encontrada (resolvida por mínimos quadrados) até convergir. A pontuação
   grossa é ruidosa: refinar poucos candidatos deixava a região certa de fora. O modo local pula
   esta etapa (as arcadas já estão quase encostadas).
3. **Assentamento 3D.** Otimização de giro (3) e deslizamento lateral (2) pelo método de Powell; a
   altura não é variável: em cada avaliação a inferior sobe até uma fração mínima dos pontos
   (`quantile`) penetrar além do alvo. Assim a mandíbula desliza sem "travar" no primeiro contato.
   O custo é a folga média da fração mais próxima dos pontos (a interface de mordida), ignorando
   palato, gengiva e bordas do escaneamento. Os finalistas da busca 2,5D são desempatados por
   esse custo 3D, que é o critério mais fiel.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import trimesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .distance import SurfaceDistance
from .heightmap import Grid, fit_score, plane_basis
from .meshes import apply_transform, rigid_transform


@dataclass
class AlignmentSettings:
    mode: str = "local"  # local | global
    target_penetration: float = 0.10  # mm: usada para encaixar (procura e assentamento)
    # profundidade final, aplicada só no eixo de fechamento depois do encaixe (None = igual ao alvo).
    # Encaixar com pouca penetração e só então aprofundar evita que a mandíbula deslize: nos casos de
    # referência, os registros de mordida reais se sobrepõem de 140 a 420 µm.
    final_penetration: float | None = None
    max_move: float = 1.5  # mm: limite do modo local
    quantile: float = 0.005  # fração dos pontos que pode penetrar além do alvo ao assentar
    final_quantile: float = 0.0005  # no fechamento final: ignora só picos isolados (0,05% dos pontos)
    sample_size: int = 2000  # pontos oclusais por arcada no assentamento 3D
    strip_scanbodies: bool = True  # scanbodies (colunas redondas, ver `scanbody_strip`) fora do cálculo
    trim: float = 0.3  # fração mais próxima dos pontos usada no custo 3D (modo local)
    global_trim: float = 0.15  # no modo global (venceu 0,3 e 0,08 nos pares de teste; no local, 0,3 foi melhor)
    gap_cap: float = 1.5  # mm
    max_evaluations: int = 400
    refine: bool = True
    raster_points: int = 60000
    coarse_cell: float = 1.5  # mm
    coarse_yaw_step: float = 8.0  # graus
    coarse_shift: float = 12.0  # mm (meia largura da grade de deslocamentos)
    fine_cell: float = 0.5  # mm
    candidates: int = 16  # candidatos da grade grossa (diferentes entre si)
    mid_cell: float = 0.75  # mm: varredura média ao redor de cada candidato
    mid_yaw: tuple = (6.0, 2.0)  # (meia largura, passo) em graus
    mid_shift: tuple = (3.0, 1.0)  # (meia largura, passo) em mm
    fine_candidates: int = 8  # refinados continuamente
    pattern_candidates: int = 7  # descem na bacia do custo 3D (rápido)
    through_candidates: int = 4  # e mais estes, da nota que ignora o que atravessa (scanbody, artefato)
    finalists: int = 2  # descem de novo com todos os pontos e desempatam pelo custo 3D
    tilt_iterations: int = 4


@dataclass
class AlignmentResult:
    matrix: np.ndarray  # 4x4 a aplicar na arcada inferior (relativa à superior)
    mode: str
    translation_mm: float
    rotation_deg: float
    max_penetration: float
    evaluations: int
    message: str
    scanbodies: int = 0  # scanbodies deixados fora do cálculo
    support_area: float | None = None  # mm² de dente (sem scanbody) a menos de 0,3 mm no encaixe; só com scanbodies


def occlusal_direction(mesh: trimesh.Trimesh, n_samples: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """(centróide, direção para onde os dentes apontam), sem depender da pose."""
    v = np.asarray(mesh.vertices)
    rng = np.random.default_rng(0)
    pts = v[rng.choice(len(v), min(n_samples, len(v)), replace=False)]
    c = v.mean(0)
    _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    occ = vt[2]
    if occ @ (mesh.face_normals * mesh.area_faces[:, None]).sum(0) < 0:
        occ = -occ
    return c, occ


VERTICAL_PROBE = 0.3  # mm: subida de teste para saber quais pontos se aproximam com a subida
THROUGH = 1.0  # mm: além disto, um ponto "atravessa" a outra arcada (scanbody, artefato) e não conta...
THROUGH_SHARE = 0.15  # ...se for minoria (até 15% dos pontos); mais que isso é a arcada fechada demais
BORDER_IGNORE = 1.2  # mm: "dentro" da outra arcada a menos disto da borda aberta dela não conta (sinal incerto)


# vizinhança (em regiões) que sai junto com uma região atravessada: ~3 mm, o raio de um scanbody — em volta dele
# a outra arcada também afunda, menos que THROUGH
_RING = np.array([dx * 100003 + dy for dx in range(-2, 3) for dy in range(-2, 3) if dx * dx + dy * dy <= 5])
RING_MAX = 0.35  # a vizinhança não pode levar mais que isto das regiões: aí sai só o que atravessa


def _around(cells: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """Pontos nas regiões atravessadas e na vizinhança delas (_RING); se a vizinhança tomar a arcada (muitos
    pontos atravessando espalhados), só as regiões atravessadas."""
    near = np.isin(cells, (hit[:, None] + _RING).ravel())
    u = np.unique(cells)
    if np.isin(u, (hit[:, None] + _RING).ravel()).sum() > RING_MAX * len(u):
        return np.isin(cells, hit)
    return near


_NO_VERT = True  # o filtro "vertical" no assentamento piorou os casos normais (o descarte por região já basta)
SWEEP_MIN = 0.3  # mm: diferença de altura para a varredura valer (ver `settle`)
SETTLE_SKIP_FRAC = 0.01  # ver `_Problem._settle_level`
FINAL_SKIP = 2  # regiões mais fundas ignoradas no fechamento final (ver `final_close`)...
FINAL_SKIP_FRAC = 0.01  # ...ou esta fração delas
CONTACT_CELL = 1.5  # mm: tamanho da região que conta uma vez no contato
CONTACT_BAND = 0.05  # mm em volta do alvo: o ponto está encostando
DEEP_WEIGHT = 1.0  # quanto pesa uma região funda demais na varredura de altura
DEEP_IGNORE = 1.5  # mm: além disto, na varredura, a região atravessa e não conta


def _best_lift(d: np.ndarray, target: float, lo: float = -1.0, hi: float = 6.0, step: float = 0.02,
               cells: np.ndarray | None = None) -> float | None:
    """Subida (mm) que põe a mordida no lugar: a que mais regiões deixa encostadas (folga entre −alvo e +banda),
    com peso DEEP_WEIGHT contra as que passam do alvo, ignorando o que passa de DEEP_IGNORE. Fechar demais afunda
    cada vez mais dente (o peso cresce); um scanbody ou artefato que atravessa a outra arcada passa pela faixa
    ruim só por um instante e depois sai da conta. `cells` (célula do plano de cada ponto) faz cada região contar
    uma vez: o topo plano de um scanbody encostado na gengiva junta muitos pontos numa região só, enquanto a
    mordida espalha contatos pela arcada. Com `d` medido na pose atual, subir dz muda cada distância em ~−dz
    (só entram pontos "verticais", ver `_Problem.vertical`)."""
    ok = np.isfinite(d)
    if ok.sum() < 30:
        return None
    d = d[ok]
    if cells is not None:
        # cada região vale pelo seu ponto mais fundo: entra na faixa de contato numa altura só, e uma região que
        # já está atravessada além de DEEP_IGNORE (scanbody, artefato) fica de fora em qualquer altura
        _, inv = np.unique(cells[ok], return_inverse=True)
        g = np.full(inv.max() + 1, np.inf)
        np.minimum.at(g, inv, d)
        d = g
    d = np.sort(d)

    def score(dz):
        a0 = np.searchsorted(d, dz - target - CONTACT_BAND)
        a1 = np.searchsorted(d, dz + CONTACT_BAND)
        b0 = np.searchsorted(d, dz - DEEP_IGNORE)
        return (a1 - a0) - DEEP_WEIGHT * (a0 - b0)

    coarse = np.arange(lo, hi + 1e-9, max(step, 0.1))
    sc = np.array([score(z) for z in coarse])
    if sc.max() <= 0:
        return None
    z0 = coarse[int(np.argmax(sc))]
    fine = np.arange(max(lo, z0 - 0.1), min(hi, z0 + 0.1) + 1e-9, step)
    sf = np.array([score(z) for z in fine])
    return float(fine[int(np.argmax(sf))])


def _border_tree(mesh: trimesh.Trimesh):
    """Árvore dos vértices da borda aberta da malha (bordas do escaneamento), ou None se a malha é fechada."""
    from scipy.spatial import cKDTree
    e = np.sort(np.asarray(mesh.edges), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    b = np.unique(u[c == 1])
    return cKDTree(np.asarray(mesh.vertices)[b]) if len(b) else None


def _no_border(d: np.ndarray, pts: np.ndarray, tree) -> np.ndarray:
    """Perto da borda aberta, o lado de "dentro" da superfície é indefinido: a distância negativa (penetração)
    ali vira desconhecida. É a borda do escaneamento, não um dente entrando no outro."""
    if tree is None:
        return d
    neg = np.nonzero(np.isfinite(d) & (d < 0))[0]
    if len(neg):
        near = tree.query(pts[neg], distance_upper_bound=BORDER_IGNORE)[0] < BORDER_IGNORE
        if near.any():
            d = d.copy()
            d[neg[near]] = np.nan
    return d


class _Problem:
    """Avaliação 3D: distâncias com sinal nos dois sentidos com a inferior transformada."""

    def __init__(self, upper, lower, s: AlignmentSettings):
        self.s = s
        self.sd_upper = SurfaceDistance(upper)
        self.sd_lower = SurfaceDistance(lower)
        self.c_up, self.occ_up = occlusal_direction(upper)
        self.c_lo, self.occ_lo = occlusal_direction(lower)
        self.axis = -self.occ_up  # a inferior fecha andando nesta direção
        rng = np.random.default_rng(0)

        def sample(mesh, occ):
            n = np.asarray(mesh.vertex_normals)
            ids = np.nonzero(n @ occ > 0.3)[0]
            if len(ids) < 100:
                ids = np.arange(len(mesh.vertices))
            if len(ids) > s.sample_size:
                ids = rng.choice(ids, s.sample_size, replace=False)
            return np.asarray(mesh.vertices)[ids]

        self.lower_pts = sample(lower, self.occ_lo)
        self.upper_pts = sample(upper, self.occ_up)
        self.evaluations = 0
        self.border_up, self.border_lo = _border_tree(upper), _border_tree(lower)
        self.frozen = None  # ver `freeze`
        e1, e2 = plane_basis(self.axis)
        self._e = (e1, e2)
        # região (célula de 1,5 mm no plano oclusal) de cada ponto da amostra, no referencial da própria arcada
        self.cells = np.concatenate([self.cell_ids(self.lower_pts), self.cell_ids(self.upper_pts) + 7 * 10**12])

    def cell_ids(self, P: np.ndarray) -> np.ndarray:
        e1, e2 = self._e
        c = np.floor(np.c_[P @ e1, P @ e2] / CONTACT_CELL).astype(np.int64)
        return c[:, 0] * 100003 + c[:, 1]

    def light(self, n: int = 700) -> "_Problem":
        """Cópia com menos pontos (as mesmas superfícies): avaliações ~3× mais rápidas para a busca grossa."""
        import copy
        q = copy.copy(self)
        rng = np.random.default_rng(5)
        nl = len(self.lower_pts)
        il = rng.choice(nl, n, replace=False) if nl > n else np.arange(nl)
        iu = rng.choice(len(self.upper_pts), n, replace=False) if len(self.upper_pts) > n \
            else np.arange(len(self.upper_pts))
        q.lower_pts, q.upper_pts = self.lower_pts[il], self.upper_pts[iu]
        q.cells = np.concatenate([self.cells[:nl][il], self.cells[nl:][iu]])
        return q

    def signed(self, m: np.ndarray, max_range: float = 6.0, fast: bool = True) -> np.ndarray:
        self.evaluations += 1
        qa = self.sd_upper.query_fast if fast else self.sd_upper.query
        qb = self.sd_lower.query_fast if fast else self.sd_lower.query
        lp = apply_transform(self.lower_pts, m)
        upp = apply_transform(self.upper_pts, np.linalg.inv(m))
        return np.concatenate([_no_border(qa(lp, max_range), lp, self.border_up),
                               _no_border(qb(upp, max_range), upp, self.border_lo)])

    def lift(self, m: np.ndarray, dz: float) -> np.ndarray:
        t = np.eye(4)
        t[:3, 3] = self.axis * dz
        return t @ m

    def vertical(self, m: np.ndarray, fast: bool = True) -> np.ndarray:
        """Pontos que contam para a altura da mordida: os que se aproximam quando a inferior sobe. A parede de um
        scanbody (ou de qualquer coisa que atravesse a outra arcada) e o que fica preso dentro dela medem uma
        distância de lado, que não muda com a subida: não dizem nada sobre a altura e ficam de fora."""
        d0 = self.signed(m, fast=fast)
        d1 = self.signed(self.lift(m, VERTICAL_PROBE), fast=fast)
        with np.errstate(invalid="ignore"):
            return ~(np.isfinite(d0) & np.isfinite(d1)) | (d0 - d1 > 0.35 * VERTICAL_PROBE)

    def usable(self, d: np.ndarray, vert: np.ndarray | None = None, m: np.ndarray | None = None) -> np.ndarray:
        """Distâncias que valem para assentar e medir: finitas, "verticais" e sem o que atravessa a outra arcada
        além de THROUGH — desde que isso seja minoria (scanbody, artefato, malha remontada); se a maior parte
        atravessa, a arcada é que está fechada demais e tudo vale. Com a pose `m`, sai a região inteira onde algo
        atravessa (e a vizinha), nas duas arcadas: a gengiva em volta de um scanbody também afunda nele."""
        ok = np.isfinite(d)
        if vert is not None:
            ok &= vert
        if self.frozen is not None and len(self.frozen) == len(d):
            return ok & ~self.frozen
        deep = ok & (d < -THROUGH)
        if not deep.any():
            return ok
        if m is not None:
            cells = np.concatenate([self.cell_ids(apply_transform(self.lower_pts, m)), self.cell_ids(self.upper_pts)])
            hit = np.unique(cells[deep])
            if len(hit) < THROUGH_SHARE * len(np.unique(cells[ok])):
                return ok & ~_around(cells, hit)
            return ok
        if deep.sum() < THROUGH_SHARE * max(1, ok.sum()):
            ok &= ~deep
        return ok

    def freeze(self, m: np.ndarray) -> None:
        """Fixa, pela pose `m`, os pontos que ficam de fora por atravessar a outra arcada (ver `usable`): no
        refino fino a conta muda continuamente com a pose, sem o degrau de uma região entrar ou sair."""
        self.frozen = None
        d = self.signed(m, max_range=8.0)
        self.frozen = ~self.usable(d, m=m) & np.isfinite(d)

    def _settle_level(self, d: np.ndarray, use: np.ndarray, m: np.ndarray) -> float:
        """Distância que vai para o alvo ao assentar: `quantile` dos pontos e, com SETTLE_SKIP_FRAC, o ponto mais fundo
        da região na posição SETTLE_SKIP_FRAC (as regiões mais fundas ficam de fora: um scanbody que entra pouco
        na outra arcada, um artefato); vale a mais alta das duas (a que menos segura a mordida aberta)."""
        q = float(np.quantile(d[use], self.s.quantile))
        if SETTLE_SKIP_FRAC <= 0 or self.s.mode != "global":  # no modo local piorou num caso de teste; no global ajudou
            return q
        cells = np.concatenate([self.cell_ids(apply_transform(self.lower_pts, m)), self.cell_ids(self.upper_pts)])[use]
        _, inv = np.unique(cells, return_inverse=True)
        g = np.full(inv.max() + 1, np.inf)
        np.minimum.at(g, inv, d[use])
        g.sort()
        return max(q, float(g[min(len(g) - 1, int(SETTLE_SKIP_FRAC * len(g)))]))

    def sweep(self, m: np.ndarray, lo: float = -1.5, hi: float = 6.0, step: float = 0.25) -> np.ndarray:
        """Altura de partida medida de verdade em cada subida (não pela aproximação d − dz, que falha com as
        arcadas longe: a distância ao ponto mais próximo é de lado). Com um scanbody ou artefato atravessando,
        o primeiro toque é dele; aqui vence a altura em que mais regiões encostam (ver `_best_lift`)."""
        t = self.s.target_penetration
        best, best_dz = -np.inf, 0.0
        for dz in np.arange(lo, hi + 1e-9, step):
            d = self.signed(self.lift(m, dz))
            ok = np.isfinite(d)
            if ok.sum() < 30:
                continue
            _, inv = np.unique(self.cells[ok], return_inverse=True)
            g = np.full(inv.max() + 1, np.inf)
            np.minimum.at(g, inv, d[ok])
            near = int(((g >= -t - CONTACT_BAND - step / 2) & (g < CONTACT_BAND + step / 2)).sum())
            deep = int(((g >= -DEEP_IGNORE) & (g < -t - CONTACT_BAND - step / 2)).sum())
            sc = near - DEEP_WEIGHT * deep
            if sc > best:
                best, best_dz = sc, dz
        return self.lift(m, best_dz) if np.isfinite(best) else m

    def settle(self, m: np.ndarray, fast: bool = True, iters: int = 4, sweep: bool = False) -> np.ndarray:
        """Sobe/desce a inferior até `quantile` dos pontos penetrarem além do alvo (só os que contam para a
        altura: ver `vertical` e `usable`). `sweep`: parte de uma varredura exata da altura (pose longe)."""
        if sweep:
            # a varredura só vale quando muda a história: o assentamento simples parou num toque que atravessa
            # (scanbody, artefato) e, mais fechado, a arcada encosta. Sem nada atravessando, fica o simples.
            plain = self.settle(m, fast, iters)
            swept = self.settle(self.sweep(m), fast, iters)
            gap = float((swept[:3, 3] - plain[:3, 3]) @ self.axis)
            if abs(gap) > SWEEP_MIN:
                d = self.signed(swept, max_range=8.0)
                ok = np.isfinite(d)
                if (ok & (d < -THROUGH)).any() and self.usable(d, m=swept).sum() < ok.sum():
                    return swept
            return plain
        vert = None
        for _ in range(iters):
            d = self.signed(m, fast=fast)
            if vert is None and np.isfinite(d).sum() >= 30 and not _NO_VERT:
                vert = self.vertical(m, fast=fast)
            keep = np.isfinite(d) & (vert if vert is not None else True)
            if keep.sum() < 30:
                m = self.lift(m, 3.0)  # longe demais: aproxima e tenta de novo
                vert = None
                continue
            # o que atravessa a outra arcada além de THROUGH (scanbody, artefato; minoria) não segura a altura
            use = keep & self.usable(d, m=m)
            if use.sum() < 30:
                use = keep
            dz = self._settle_level(d, use, m) + self.s.target_penetration
            m = self.lift(m, dz)
            if abs(dz) < 0.005:
                break
        return m

    def cost(self, m: np.ndarray) -> float:
        d = self.signed(m)
        d = np.where(self.usable(d, m=m), d, np.nan)
        cap = self.s.gap_cap
        gap = np.sort(np.where(np.isfinite(d), np.clip(d, 0, cap), cap))
        return float(gap[: max(1, int(len(gap) * self.s.trim))].mean())

    def final_close(self, m: np.ndarray, upper, lower, dense: int = 40000) -> np.ndarray:
        """Fechamento estrito: ajusta a altura até a penetração máxima robusta (percentil
        `final_percentile` das distâncias exatas, numa amostra densa das faces oclusais) igualar o alvo."""
        rng = np.random.default_rng(2)

        def pts(mesh, occ):
            n = np.asarray(mesh.vertex_normals)
            ids = np.nonzero(n @ occ > 0.0)[0]
            if len(ids) > dense:
                ids = rng.choice(ids, dense, replace=False)
            return np.asarray(mesh.vertices)[ids]

        lo_pts, up_pts = pts(lower, self.occ_lo), pts(upper, self.occ_up)

        def dist(dz, reach=2.0):
            mm = self.lift(m, dz)
            a_, b_ = apply_transform(lo_pts, mm), apply_transform(up_pts, np.linalg.inv(mm))
            return np.concatenate([_no_border(self.sd_upper.query(a_, reach), a_, self.border_up),
                                   _no_border(self.sd_lower.query(b_, reach), b_, self.border_lo)])

        # só interessa o que pode encostar dentro da faixa de alturas testada (−1 a +0,6 mm): o resto sai já
        far = dist(0.0, 8.0)
        with np.errstate(invalid="ignore"):
            near = np.isfinite(far) & (far < 3.0)
        n_lo = len(lo_pts)
        lo_pts, up_pts = lo_pts[near[:n_lo]], up_pts[near[n_lo:]]
        far = far[near]

        # só os pontos que contam para a altura (ver `vertical`), medidos uma vez na pose de partida
        d0, d1 = dist(0.0), dist(VERTICAL_PROBE)
        with np.errstate(invalid="ignore"):
            vert = ~(np.isfinite(d0) & np.isfinite(d1)) | (d0 - d1 > 0.35 * VERTICAL_PROBE)

        # regiões onde algo atravessa a outra arcada além de THROUGH (scanbody, artefato) e as vizinhas (a borda
        # dele) ficam fora do fechamento inteiras, se forem minoria; medido em cada altura testada
        # regiões no referencial da superior, as mesmas para as duas arcadas (subir não muda a região): o scanbody
        # de uma arcada e a gengiva da outra que ele atravessa caem na mesma região
        cells = np.concatenate([self.cell_ids(apply_transform(lo_pts, m)), self.cell_ids(up_pts)])
        n_cells = len(np.unique(cells))

        def through(d):
            with np.errstate(invalid="ignore"):
                return np.unique(cells[np.isfinite(d) & (d < -THROUGH)])

        hit0 = through(far)  # o que já atravessa na pose de partida continua de fora ao afastar

        def pen(dz):
            d = dist(dz)  # além de 2 mm fica NaN: já atravessa e não conta
            hit = np.union1d(hit0, through(d))
            ok = vert & np.isfinite(d) & (d < 2.0)
            if len(hit) and len(hit) < THROUGH_SHARE * n_cells:
                ok &= ~_around(cells, hit)
            if not ok.any():
                return 0.0
            # penetração por região (o ponto mais fundo de cada uma); as FINAL_SKIP regiões mais fundas ficam de
            # fora: um artefato ou pedaço de malha remontada é uma região isolada, fechar demais afunda muitas
            _, inv = np.unique(cells[ok], return_inverse=True)
            g = np.full(inv.max() + 1, np.inf)
            np.minimum.at(g, inv, d[ok])
            g.sort()
            k = min(len(g) - 1, max(FINAL_SKIP, int(FINAL_SKIP_FRAC * len(g))))
            return float(max(0.0, -g[k]))

        target = self.s.target_penetration if self.s.final_penetration is None else self.s.final_penetration
        lo, hi = -1.0, 0.5 + max(0.0, target)  # afasta até 1 mm / aproxima até 0,5 mm além do alvo
        if pen(lo) > target:
            return self.lift(m, lo)
        if pen(hi) < target:
            return self.lift(m, hi)
        for _ in range(12):  # 1,6 mm / 2¹² ≈ 0,0004 mm
            mid = 0.5 * (lo + hi)
            if pen(mid) > target:
                hi = mid
            else:
                lo = mid
        return self.lift(m, lo)

    def max_pen(self, m: np.ndarray) -> float:
        d = self.signed(m, fast=False)
        d = d[np.isfinite(d)]
        return float(max(0.0, -d.min())) if len(d) else 0.0

    def pattern(self, base: np.ndarray, steps=(2.0, 1.0, 0.5, 0.25), limit_from: np.ndarray | None = None,
                quick: bool = False, through: float = 20.0, on_move=None) -> tuple[float, np.ndarray]:
        """Busca 3D por padrões em volta de uma pose: giro no plano, duas inclinações e deslizamento no plano,
        com passos que diminuem (mm e graus). Cada avaliação assenta a inferior e mede o custo 3D. Alcança
        bacias a alguns mm/graus de distância, onde o Powell (passos pequenos) para no primeiro degrau.
        `quick`: assenta com uma consulta só e estima as distâncias depois da subida (d − dz), ~3× mais rápido.
        `through`: peso de atravessar a outra arcada além de 0,3 mm (o assentamento deixa 0,5% passar)."""
        e1, e2 = plane_basis(self.axis)
        pivot = apply_transform(self.c_lo[None], base)[0]
        dirs = []
        for k in range(5):
            d = np.zeros(5); d[k] = 1.0
            dirs += [d, -d]
        tilt_w = 0.5  # as inclinações andam meio passo: a arcada inclina pouco
        cap = self.s.gap_cap

        def f(x):
            rot = np.radians(np.array([x[0] * tilt_w, x[1] * tilt_w, x[2]]))
            r = Rotation.from_rotvec(rot[0] * e1 + rot[1] * e2 + rot[2] * self.axis).as_matrix()
            t = np.eye(4); t[:3, :3] = r; t[:3, 3] = pivot - r @ pivot + x[3] * e1 + x[4] * e2
            m = t @ base
            if quick:
                d = self.signed(m)
                fin = d[self.usable(d, m=m)]
                if len(fin) < 30:
                    return np.inf, m
                dz = float(np.quantile(fin, self.s.quantile) + self.s.target_penetration)
                m = self.lift(m, dz)
                d = d - dz  # aproximação: subir dz aproxima as superfícies ~dz (faces oclusais ~perpendiculares)
            else:
                m = self.settle(m, iters=3)
                d = self.signed(m)
            d = np.where(self.usable(d, m=m), d, np.nan)  # o que atravessa a outra arcada (minoria) não conta
            gap = np.sort(np.where(np.isfinite(d), np.clip(d, 0, cap), cap))
            c = float(gap[: max(1, int(len(gap) * self.s.trim))].mean())
            fin = d[np.isfinite(d)]
            if through and len(fin):
                c += through * float(np.mean(np.clip(-fin - 0.3, 0, None)))
            if limit_from is not None:
                moved = np.linalg.norm(apply_transform(self.c_lo[None], m)[0]
                                       - apply_transform(self.c_lo[None], limit_from)[0])
                c += 5.0 * max(0.0, moved - self.s.max_move) ** 2
            return c, m

        x = np.zeros(5)
        best, bm = f(x)
        for st in steps:
            improved = True
            while improved:
                improved = False
                for d in dirs:
                    c, m = f(x + d * st)
                    if c < best - 1e-5:
                        best, bm, x = c, m, x + d * st
                        improved = True
                        if on_move is not None:  # cada melhora: a tela mostra a inferior andando
                            on_move(bm)
                        break
        return best, bm

    def refine(self, base: np.ndarray, limit_from: np.ndarray | None = None) -> np.ndarray:
        e1, e2 = plane_basis(self.axis)
        pivot = apply_transform(self.c_lo[None], base)[0]

        def matrix(x):
            m = rigid_transform(x[:3] * 0.01, (x[3] * e1 + x[4] * e2) * 0.1, pivot) @ base
            return self.settle(m, iters=2)

        def f(x):
            m = matrix(x)
            e = self.cost(m) + 1e-5 * float(x @ x)
            if limit_from is not None:
                moved = np.linalg.norm(apply_transform(self.c_lo[None], m)[0]
                                       - apply_transform(self.c_lo[None], limit_from)[0])
                e += 5.0 * max(0.0, moved - self.s.max_move) ** 2
            return e

        r = minimize(f, np.zeros(5), method="Powell",
                     options={"xtol": 1e-2, "ftol": 1e-6, "maxfev": self.s.max_evaluations})
        return matrix(r.x)


def _shifted(h: np.ndarray, ix: int, iy: int) -> np.ndarray:
    """Mapa `h` deslocado (ix, iy) células; o que entra pela borda fica vazio (NaN)."""
    out = np.full_like(h, np.nan)
    nx, ny = h.shape
    out[max(ix, 0):nx + min(ix, 0), max(iy, 0):ny + min(iy, 0)] = h[max(-ix, 0):nx - max(ix, 0),
                                                                    max(-iy, 0):ny - max(iy, 0)]
    return out


class _HeightSearch:
    """Busca 2,5D (ver `heightmap.py`). Parâmetros: giro (graus) e deslocamento (tx, ty) no plano."""

    def __init__(self, upper, lower, p: _Problem, s: AlignmentSettings):
        self.s = s
        self.k = p.axis
        self.e1, self.e2 = plane_basis(self.k)
        self.cu, self.cl = p.c_up, p.c_lo
        rng = np.random.default_rng(1)

        def sub(mesh):
            v = np.asarray(mesh.vertices)
            return v[rng.choice(len(v), min(s.raster_points, len(v)), replace=False)]

        us = sub(upper) - self.cu
        self.ux, self.uy, self.uz = us @ self.e1, us @ self.e2, us @ self.k
        self.lower_pts = sub(lower) - self.cl
        self._grids: dict[float, tuple[Grid, np.ndarray]] = {}
        self._coarse = None  # grade grossa pontuada (ver `coarse`)
        self.through = False  # nota que ignora o que atravessa a outra arcada (ver `heightmap.fit_score`)

    def grid(self, cell: float):
        if cell not in self._grids:
            g = Grid(self.ux, self.uy, cell)
            self._grids[cell] = (g, g.raster(self.ux, self.uy, self.uz, top=False))
        return self._grids[cell]

    def lower_coords(self, r0: np.ndarray):
        lr = self.lower_pts @ r0.T
        return lr @ self.e1, lr @ self.e2, lr @ self.k

    def score(self, params, coords, cell, iters=None):
        yaw, tx, ty = params
        g, hu = self.grid(cell)
        lx, ly, lz = coords
        c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        hl = g.raster(c * lx - s_ * ly + tx, s_ * lx + c * ly + ty, lz, top=True)
        return fit_score(hu, hl, g, tilt_iters=iters or 3, through=self.through)

    def matrix(self, params, coef, r0):
        yaw, tx, ty = params
        a, b, c0 = coef
        ry = Rotation.from_rotvec(self.k * np.radians(yaw)).as_matrix()
        # subir a inferior por a·x + b·y equivale a girá-la em torno de w = b·e1 − a·e2
        tilt = Rotation.from_rotvec(self.e1 * np.arctan(b) - self.e2 * np.arctan(a)).as_matrix()
        c0 = c0 + a * tx + b * ty  # o giro de inclinação é feito em torno de (tx, ty), não da origem
        r = tilt @ ry @ r0
        m = np.eye(4)
        m[:3, :3] = r
        m[:3, 3] = self.cu + tx * self.e1 + ty * self.e2 + c0 * self.k - r @ self.cl
        return m, ry.T @ tilt @ ry @ r0

    def coarse(self, r0: np.ndarray) -> list[tuple[float, tuple]]:
        """Candidatos da grade grossa pela nota atual (`through`); a grade é pontuada uma vez só, com as duas notas."""
        s = self.s
        if self._coarse is None:
            coords = self.lower_coords(r0)
            shifts = np.arange(-s.coarse_shift, s.coarse_shift + 1e-9, s.coarse_cell)
            g, hu = self.grid(s.coarse_cell)
            lx, ly, lz = coords
            rows = []
            steps = np.rint(shifts / s.coarse_cell).astype(int)  # deslocamentos múltiplos da célula
            for yaw in np.arange(0, 360, s.coarse_yaw_step):
                c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
                # um raster por giro; deslocar por um número inteiro de células é só mover o mapa
                h0 = g.raster(c * lx - s_ * ly, s_ * lx + c * ly, lz, top=True)
                for tx, ix in zip(shifts, steps):
                    for ty, iy in zip(shifts, steps):
                        hl = _shifted(h0, ix, iy)
                        a, b, coef = fit_score(hu, hl, g, tilt_iters=2, both=True)
                        if coef is not None:
                            rows.append((a, b, (float(yaw), float(tx), float(ty))))
            self._coarse = rows
        found = [(b if self.through else a, pr) for a, b, pr in self._coarse]
        found.sort(key=lambda t: -t[0])
        picked: list[tuple[float, tuple]] = []
        for sc, pr in found:
            far = all(min(abs(pr[0] - q[0]) % 360, 360 - abs(pr[0] - q[0]) % 360) > 15
                      or np.hypot(pr[1] - q[1], pr[2] - q[2]) > 4 for _, q in picked)
            if far:
                picked.append((sc, pr))
            if len(picked) >= s.candidates:
                break
        return picked

    def around(self, params, r0: np.ndarray) -> tuple[float, tuple]:
        """Varredura em grade média ao redor de um candidato grosso."""
        s = self.s
        coords = self.lower_coords(r0)
        yaw0, tx0, ty0 = params
        best = (-np.inf, tuple(params))
        for yaw in np.arange(yaw0 - s.mid_yaw[0], yaw0 + s.mid_yaw[0] + 1e-9, s.mid_yaw[1]):
            for tx in np.arange(tx0 - s.mid_shift[0], tx0 + s.mid_shift[0] + 1e-9, s.mid_shift[1]):
                for ty in np.arange(ty0 - s.mid_shift[0], ty0 + s.mid_shift[0] + 1e-9, s.mid_shift[1]):
                    sc, coef = self.score((yaw, tx, ty), coords, s.mid_cell, iters=2)
                    if coef is not None and sc > best[0]:
                        best = (sc, (float(yaw) % 360, float(tx), float(ty)))
        return best

    def local(self, start, r0: np.ndarray, cell: float | None = None):
        """Refinamento contínuo com correção iterativa da inclinação. Retorna (pontuação, matriz)."""
        cell = cell or self.s.fine_cell
        x = np.asarray(start, float)
        best = (-np.inf, None)
        for _ in range(self.s.tilt_iterations):
            coords = self.lower_coords(r0)
            res = minimize(lambda p: -self.score(p, coords, cell)[0], x, method="Nelder-Mead",
                           options={"initial_simplex": x + np.array([[0, 0, 0], [3, 0, 0], [0, 1, 0], [0, 0, 1]]),
                                    "xatol": 0.03, "fatol": 0.3, "maxfev": 200})
            x = res.x
            sc, coef = self.score(x, coords, cell)
            if coef is None:
                break
            m, r0_new = self.matrix(x, coef, r0)
            if sc > best[0]:
                best = (sc, m)
            if np.allclose(r0_new, r0, atol=1e-4):
                break
            r0 = r0_new
        return best


def close_bite(upper: trimesh.Trimesh, lower: trimesh.Trimesh,
               settings: AlignmentSettings | None = None, progress=lambda msg: None) -> AlignmentResult:
    s = settings or AlignmentSettings()
    if s.mode not in ("local", "global"):
        raise ValueError("mode deve ser 'local' ou 'global'")
    if s.mode == "global":
        s = replace(s, trim=s.global_trim)
    n_up = n_lo = 0
    if s.strip_scanbodies:
        # o scanbody atravessa a arcada oposta (no paciente ele não estaria lá): fica fora de todo o cálculo; a
        # transformação vale do mesmo jeito para as malhas inteiras
        from .scanbody_strip import strip
        upper, n_up = strip(upper, occlusal_direction(upper)[1])
        lower, n_lo = strip(lower, occlusal_direction(lower)[1])
        if n_up or n_lo:
            progress(f"Scanbodies fora do cálculo: {n_up + n_lo}")
    p = _Problem(upper, lower, s)
    start = np.eye(4)

    if s.mode == "global":
        progress("Procurando a posição da mordida (busca global)…")
        hs = _HeightSearch(upper, lower, p, s)
        r0 = Rotation.align_vectors([p.axis], [p.occ_lo])[0].as_matrix()

        seen = set()  # candidatos grossos já refinados (as duas notas costumam achar os mesmos)

        def candidates(limit, picks=None):
            mid = {}
            for _, params in hs.coarse(r0)[:picks]:
                key0 = (round(params[0] / 5) % 72, round(params[1] / 2), round(params[2] / 2))
                if key0 in seen:
                    continue
                seen.add(key0)
                sc, prm = hs.around(params, r0)
                key = (round(prm[0] / 2) % 180, round(prm[1]), round(prm[2]))  # candidatos repetidos
                if sc > mid.get(key, (-np.inf,))[0]:
                    mid[key] = (sc, prm)
            out = []
            for _, prm in sorted(mid.values(), key=lambda t: -t[0])[:limit]:
                sc, m = hs.local(prm, r0)
                if m is not None:
                    out.append((sc, m))
            return out

        # duas notas 2,5D: a comum e a que ignora o que atravessa a outra arcada (scanbody, artefato); os melhores
        # de cada uma vão para o critério 3D
        fine = candidates(s.fine_candidates)
        # a posição atual também concorre: um caso que já estava quase certo nunca piora
        d = p.c_lo - p.c_up
        sc, m = hs.local((0.0, float(d @ hs.e1), float(d @ hs.e2)), np.eye(3))
        if m is not None:
            fine.append((sc, m))
        fine.sort(key=lambda t: -t[0])
        fine = fine[: s.pattern_candidates]
        hs.through = True
        fine += sorted(candidates(s.through_candidates, picks=s.candidates // 2), key=lambda t: -t[0])
        progress("Assentando os finalistas…")
        # a nota 2,5D é ruidosa (o certo chega a ficar em 6º): os candidatos descem na bacia do custo 3D, o
        # critério mais fiel — primeiro todos, rápido (poucos pontos, passos grandes); os 2 melhores, completo
        light = p.light(1000)
        quick = sorted((light.pattern(light.settle(m, sweep=True), steps=(2.0, 1.0, 0.5), quick=True, through=0.0)
                        for _, m in fine), key=lambda t: t[0])
        finalists = [p.pattern(p.settle(m, sweep=True), steps=(0.5, 0.25)) for _, m in quick[: s.finalists]]
        m = min(finalists, key=lambda t: t[0])[1] if finalists else start
    else:
        m = start  # local: as arcadas já estão quase em oclusão; só o assentamento 3D

    if s.refine:
        progress("Assentando a mordida…")
        m = p.settle(m, sweep=True)
        p.freeze(m)
        m = p.refine(m, start if s.mode == "local" else None)
        p.frozen = None
    progress("Ajustando a penetração final…")
    m = p.final_close(m, upper, lower)

    rot = m[:3, :3]
    angle = float(np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1))))
    moved = float(np.linalg.norm(apply_transform(p.c_lo[None], m)[0] - p.c_lo))
    pen = p.max_pen(m)
    msg = "Mordida fechada." if pen > 0 else "Nenhum contato encontrado dentro do alcance."
    if s.mode == "local" and moved > s.max_move + 0.3:
        msg += " Atenção: deslocamento acima do limite local; considere o modo global."
    support = None
    if n_up or n_lo:  # sem os scanbodies, sobrou dente encostando? Senão o encaixe não tem onde se apoiar
        from scipy.spatial import cKDTree
        lo_v = apply_transform(np.asarray(lower.vertices, float), m)
        d = cKDTree(np.asarray(upper.vertices, float)).query(lo_v, distance_upper_bound=1.0)[0]
        faces = np.asarray(lower.faces)
        support = float(lower.area_faces[d[faces].min(1) < 0.3].sum())
    return AlignmentResult(m, s.mode, moved, angle, pen, p.evaluations, msg, n_up + n_lo, support)


def suggest_mode(upper: trimesh.Trimesh, lower: trimesh.Trimesh, local_reach: float = 1.5,
                 max_angle: float = 6.0, max_penetration: float = 0.3) -> str:
    """'local' só quando as arcadas já estão quase em oclusão: eixos oclusais quase paralelos,
    folga pequena e pouca penetração. Nos demais casos, 'global'."""
    _, occ_up = occlusal_direction(upper)
    _, occ_lo = occlusal_direction(lower)
    if np.degrees(np.arccos(np.clip(-occ_up @ occ_lo, -1, 1))) > max_angle:
        return "global"
    sd = SurfaceDistance(upper)
    v = np.asarray(lower.vertices)
    if len(v) > 30000:
        v = v[np.random.default_rng(0).choice(len(v), 30000, replace=False)]
    d = sd.query(v, max_range=local_reach * 2)
    finite = d[np.isfinite(d)]
    if len(finite) > 20 and finite.min() > -max_penetration and np.quantile(finite, 0.01) <= local_reach:
        return "local"
    return "global"


# ---------- oclusal de cada arcada ----------
OCC_CELL = 4.0  # mm: trecho do arco em que se mede a altura
OCC_DEPTH = 2.2  # mm abaixo do ponto mais alto do trecho: cúspides e fossas; abaixo disso é parede e gengiva
OCC_FACING = 0.35  # a face precisa olhar para a outra arcada (cosseno com a direção oclusal)


def occlusal_axis(mesh) -> tuple[np.ndarray, np.ndarray]:
    """(centróide, direção oclusal) pelo plano das cúspides: parte da soma das normais (a malha é aberta na base, então
    a soma aponta para os dentes) e ajusta o plano nos pontos da pré-pintura. Serve também para hemiarcadas, em que o
    plano da malha inteira (`occlusal_direction`) sai inclinado pela forma alongada e pelo palato."""
    v = np.asarray(mesh.vertices, float)
    c = v.mean(0)
    a = (mesh.face_normals * mesh.area_faces[:, None]).sum(0)
    a /= np.linalg.norm(a)
    for _ in range(2):
        p = v[occlusal_mask(mesh, (c, a))]
        if len(p) < 50:
            break
        n = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][2]
        a = n if n @ a > 0 else -n
    return c, a


def occlusal_mask(mesh, frame=None) -> np.ndarray:
    """Pré-pintura da oclusal: em cada trecho de OCC_CELL mm do arco (no plano oclusal), os vértices até OCC_DEPTH abaixo
    do mais alto, virados para a outra arcada. Trecho por trecho segue a curva do arco, coisa que um corte único de
    altura não faz."""
    v = np.asarray(mesh.vertices, float)
    c, occ = frame if frame is not None else occlusal_axis(mesh)
    n = np.asarray(mesh.vertex_normals, float)
    h = (v - c) @ occ
    e1, e2 = plane_basis(occ)
    cell = np.floor(np.c_[v @ e1, v @ e2] / OCC_CELL).astype(np.int64)
    key = cell[:, 0] * 100003 + cell[:, 1]
    _, inv = np.unique(key, return_inverse=True)
    top = np.full(inv.max() + 1, -np.inf)
    np.maximum.at(top, inv, h)
    # um trecho só de gengiva (bem abaixo dos vizinhos) não é oclusal: compara com o mais alto num raio de 2 trechos
    from scipy.spatial import cKDTree
    uniq = np.unique(key)
    pos = np.c_[uniq // 100003, uniq % 100003].astype(float)
    pos[pos[:, 1] > 50000, 1] -= 100003
    pos[:, 0] += (uniq % 100003 > 50000)  # desfaz o arredondamento do resto negativo
    near = cKDTree(pos).query_ball_point(pos, 2.5)
    around = np.array([top[k].max() for k in near])
    tooth = top > around - 3.0
    # referência suave: média dos trechos de dente vizinhos (um corte por trecho corta o dente em faixas)
    near1 = cKDTree(pos).query_ball_point(pos, 1.5)
    ref = np.array([top[[q for q in k if tooth[q]]].mean() if tooth[k].any() else top[i] for i, k in enumerate(near1)])
    return (h >= ref[inv] - OCC_DEPTH) & (n @ occ > OCC_FACING) & tooth[inv]

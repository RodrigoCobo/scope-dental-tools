"""Articulador virtual: protrusão, lateralidades e abertura (DVO) guiadas pelos dentes do caso.

Modelo (articulador semiajustável de valores médios, todos ajustáveis):

- **Côndilos**: sem registro do paciente, vêm do triângulo de Bonwill (100 mm entre os côndilos e de cada um ao ponto
  incisal inferior), inclinado pelo ângulo de Balkwill (25°) acima do plano oclusal.
- **Plano oclusal**: não é paralelo aos braços. Com o aparelho na horizontal de Frankfurt, os molares ficam mais altos que os
  incisivos: 11,4° em 60 telerradiografias de oclusão quase normal (Seifert e col., Acta Stomatol Croat 2000;34:413-416, que
  reúne outros trabalhos entre 7,4° e 11,2°), da borda do incisivo superior à cúspide distovestibular do primeiro molar. Essa
  reta é medida em cada caso, porque o plano ajustado a todos os dentes difere dela pela curva de Spee (`plane`).
- **Trajetórias condilares**: cada côndilo desce para a frente pela sua inclinação condilar (lado direito e esquerdo podem
  ser diferentes). O que avança mais que o outro também vai para dentro (ângulo de Bennett e desvio imediato).
- **Mandíbula rígida**: a distância entre os côndilos não muda. Quando o côndilo de balanceio vai para dentro, o de
  trabalho é empurrado para fora: é o movimento de Bennett.
- **Guia dentária**: com os côndilos no lugar, a mandíbula gira no eixo entre eles até os dentes encostarem. A guia
  incisal, a canina e as interferências saem da geometria real das arcadas, não de valores de tabela.
- **Abertura**: cêntrica (só rotação, como no articulador de mesa e nas placas em relação cêntrica) ou natural, em que os
  côndilos também descem pela trajetória enquanto a boca abre (`opening_slide`).

Tudo é calculado com a arcada superior parada e a inferior (mandíbula) em movimento, nas
coordenadas atuais do caso.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .distance import _WORKERS, SurfaceDistance
from .meshes import apply_transform, rigid_transform

# lateralidades pelo lado do paciente para onde a mandíbula vai (lado de trabalho)
PROTRUSION, LATERAL_LEFT, LATERAL_RIGHT, OPENING = "protrusao", "lateral_esquerda", "lateral_direita", "abertura"
RETRUSION = "retrusao"
LATERAL_POS, LATERAL_NEG = LATERAL_LEFT, LATERAL_RIGHT  # nomes antigos
MOVEMENT_LABELS = {PROTRUSION: "Protrusão", LATERAL_LEFT: "Lateralidade esquerda",
                   LATERAL_RIGHT: "Lateralidade direita", OPENING: "Abertura (DVO)",
                   RETRUSION: "Retrusão"}
SIDE_NAMES = {1: "esquerdo", -1: "direito"}


@dataclass
class ArticulatorSettings:
    bonwill: float = 100.0  # mm: lado do triângulo de Bonwill
    intercondylar: float = 100.0  # mm
    balkwill: float = 25.0  # graus: inclinação do triângulo de Bonwill sobre o plano oclusal
    condylar_inclination: float = 30.0  # graus, em relação à horizontal do aparelho (o plano oclusal, se `plane` for None)
    bennett: float = 15.0  # graus
    condylar_right: float | None = None  # lado direito, quando for diferente do esquerdo
    bennett_right: float | None = None
    protrusion: float = 6.0  # mm de avanço incisal
    retrusion: float = 1.0  # mm de recuo dos côndilos (movimento opcional, fora da lista padrão)
    side_shift: float = 0.0  # mm: desvio lateral imediato (os dois côndilos vão juntos para o lado de trabalho)
    laterotrusion: float = 6.0  # mm de deslocamento lateral incisal
    max_opening: float = 20.0  # mm de abertura incisal
    steps: int = 16
    tolerance: float = 0.05  # mm de penetração aceita durante o movimento
    contact_distance: float = 0.10  # mm: até onde conta como contato na análise
    samples: int = 6000  # pontos oclusais por arcada no cálculo da guia
    plane: float | None = None  # graus: quanto o plano oclusal sobe para trás no aparelho (None: deitado)
    curve: float | None = None  # mm: raio da trajetória do côndilo, mais íngreme no começo; a inclinação é a dos primeiros `CHORD` mm
    light: float | None = None  # mm: aperto aceito já fora da oclusão, onde o dente só desliza de leve (None: o mesmo da oclusão)
    opening_slide: float = 0.0  # mm que os côndilos descem pela trajetória a cada mm de abertura (0 = cêntrica; ver NATURAL)

    def inclination(self, side: int) -> float:
        """Inclinação condilar (rad) do lado: +1 esquerdo, -1 direito."""
        return float(np.radians(self.condylar_inclination if side > 0 or self.condylar_right is None else self.condylar_right))

    def bennett_of(self, side: int) -> float:
        return float(np.radians(self.bennett if side > 0 or self.bennett_right is None else self.bennett_right))


# Montagem média. O plano oclusal sobe 10° para trás contra Frankfurt (Seifert 2000 e outros). A trajetória do côndilo, medida nos
# primeiros 5 mm de protrusão, faz 38,2° (homens) e 34,8° (mulheres) com a linha oclusal superior (Ingervall 1972): 36,5 + 10 da
# horizontal. Ela não é reta: 45,4° aos 3 mm e 39,7° aos 6 mm (Dodi, em Ćimić 2015), o que dá uma curva de uns 19 mm de raio.
PLANE, PATH = 10.0, 47.0
CURVE, CHORD, LIGHT = 19.0, 5.0, 0.02

# Na boca, o côndilo desliza enquanto abre: 12 mm em média na abertura máxima (Travers 2000, 27 mulheres), que dá uns 0,25 mm
# por mm de abertura.
NATURAL = 0.25


@dataclass
class MotionFrame:
    matrix: np.ndarray  # 4x4 aplicada à arcada inferior (posição atual do caso → posição do quadro)
    travel: float  # mm: deslocamento do ponto incisal no plano oclusal (ou abertura, no DVO)
    incisal_drop: float  # mm: quanto o ponto incisal desceu (abertura vertical nos incisivos)
    min_gap_posterior: float  # mm: menor distância entre as arcadas na região posterior
    contacts: dict = field(default_factory=dict)  # zona -> número de pontos em contato


@dataclass
class Motion:
    kind: str
    frames: list[MotionFrame]
    summary: dict
    incisal_path: np.ndarray  # (n, 3) trajetória do ponto incisal

    @property
    def label(self):
        return MOVEMENT_LABELS[self.kind]


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Menor rotação que leva a direção `a` na direção `b`."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def _axis_rotation(axis_point, axis_dir, angle) -> np.ndarray:
    return rigid_transform(axis_dir / np.linalg.norm(axis_dir) * angle, np.zeros(3), axis_point)


def _border(mesh: trimesh.Trimesh) -> np.ndarray:
    """Vértices da borda aberta da malha e os vizinhos deles."""
    e = np.sort(mesh.edges, axis=1)
    _u, at, n = np.unique(e[:, 0].astype(np.int64) * (len(mesh.vertices) + 1) + e[:, 1], return_index=True, return_counts=True)
    b = np.zeros(len(mesh.vertices), bool); b[e[at[n == 1]].ravel()] = True
    F = np.asarray(mesh.faces); ring = b.copy(); ring[F[b[F].any(1)].ravel()] = True
    return ring


def midline(P: np.ndarray, up: np.ndarray, front: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(ponto, direção da frente) do plano que melhor espelha os pontos oclusais `P`. `front` é só o começo da busca: a face
    para onde os dentes olham engana quando um lado foi mais escaneado que o outro."""
    from scipy.spatial import cKDTree
    lat = np.cross(up, front); c = P.mean(0)
    q = np.c_[(P - c) @ lat, (P - c) @ front, (P - c) @ up]
    tree = cKDTree(q)

    def err(a, s):
        n = np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0.0])
        side, y = (q @ n) - s, q @ np.array([-n[1], n[0], 0.0])
        if not (side > 0).any() or not (side < 0).any():
            return 9.0
        both = y > max(y[side > 0].min(), y[side < 0].min()) + 1.0     # só o trecho que existe dos dois lados: molar que falta não gira a linha
        if both.mean() < 0.4:
            return 9.0
        d = tree.query(q[both] - 2 * side[both][:, None] * n, distance_upper_bound=3.0)[0]
        return float(np.minimum(d, 3.0).mean()) + 0.8 * (1.0 - float(both.mean()))      # e vale mais o que casa a arcada quase toda
    e, a, s = min((err(a, s), a, s) for a in range(-40, 41, 5) for s in range(-10, 11, 2))
    for st in (2.0, 1.0, 0.5, 0.25):
        for _ in range(4):
            e, a, s = min((err(a + i * st, s + k * st / 2), a + i * st, s + k * st / 2) for i in (-1, 0, 1) for k in (-1, 0, 1))
    n = np.cos(np.radians(a)) * lat + np.sin(np.radians(a)) * front
    return c + s * n, np.cross(n, up)


class Articulator:
    def __init__(self, upper: trimesh.Trimesh, lower: trimesh.Trimesh, settings: ArticulatorSettings | None = None,
                 frame=None, incisal: np.ndarray | None = None, anchor: np.ndarray | None = None):
        """`anchor` é o ponto incisal de onde os côndilos são postos, quando os dentes já não estão onde estavam na boca."""
        self.s = settings or ArticulatorSettings()
        self.upper, self.lower = upper, lower
        if frame is None:                                  # quem não sabe a direção do rosto a tira das arcadas
            from .views import view_frame
            frame = view_frame(upper, lower)
        f = frame
        self.up, self.lat, self.front = f.up, f.lateral, f.front
        lv = np.asarray(lower.vertices)
        self.incisal = self._incisal_point(lv, f.center) if incisal is None else np.asarray(incisal, float)
        # a horizontal do aparelho: só o desenho, as guias condilares e o registro do paciente a usam; o que se mede nos dentes
        # (abertura, contatos, avanço) continua no plano oclusal
        self.spee = 0.0 if self.s.plane is None else self.molar_line(); self.tilt = 0.0 if self.s.plane is None else self.s.plane - self.spee
        q = np.radians(self.tilt)
        self.h_up, self.h_front = self.up * np.cos(q) - self.front * np.sin(q), self.front * np.cos(q) + self.up * np.sin(q)
        # o aparelho é sempre o mesmo: a arcada é que é montada nele, pela borda dos incisivos e pela reta deles aos molares
        b = np.radians(self.s.balkwill + self.spee)
        back_up = -self.front * np.cos(b) + self.up * np.sin(b)
        depth = np.sqrt(max(self.s.bonwill ** 2 - (self.s.intercondylar / 2) ** 2, 1.0))
        self.condyle_mid = (self.incisal if anchor is None else np.asarray(anchor, float)) + back_up * depth
        half = self.s.intercondylar / 2
        self.condyles = {+1: self.condyle_mid + self.lat * half, -1: self.condyle_mid - self.lat * half}
        # eixo de abertura: girar em torno dele por +θ leva o ponto incisal para baixo
        oa = np.cross(self.incisal - self.condyle_mid, -self.up)
        self.open_axis = oa / np.linalg.norm(oa)

        rng = np.random.default_rng(3)
        n_up = np.asarray(upper.vertex_normals)
        n_lo = np.asarray(lower.vertex_normals)
        uid = np.nonzero(n_up @ -self.up > 0.1)[0]
        lid = np.nonzero(n_lo @ self.up > 0.1)[0]
        self._all = {"up": uid, "lo": lid}                # todos os que podem tocar, para o acerto fino
        uid = rng.choice(uid, min(self.s.samples, len(uid)), replace=False) if len(uid) else np.arange(len(n_up))
        lid = rng.choice(lid, min(self.s.samples, len(lid)), replace=False) if len(lid) else np.arange(len(n_lo))
        self.up_pts, self.up_ids = np.asarray(upper.vertices)[uid], uid
        self.lo_pts, self.lo_ids = np.asarray(lower.vertices)[lid], lid
        self._border = {"up": _border(upper), "lo": _border(lower)}
        self.sd_up = SurfaceDistance(upper)
        self.sd_lo = SurfaceDistance(lower)
        self.zone_of_lo_pts = self._zones(self.lo_pts)

    # ---------- geometria da arcada ----------
    def molar_line(self) -> float:
        """Graus que a reta da borda dos incisivos superiores às cúspides do primeiro molar sobe para trás, contra o plano oclusal
        ajustado aos dentes. 0 quando falta um dos lados ou a frente."""
        V = np.asarray(self.upper.vertices, float) - self.incisal; f, s, h = V @ self.front, V @ self.lat, V @ self.up
        def edge(k):                                       # o ponto mais oclusal de um trecho
            return None if k.sum() < 30 else np.array([f[k][h[k] <= np.quantile(h[k], 0.02)].mean(), h[k][h[k] <= np.quantile(h[k], 0.02)].mean()])
        mid = np.abs(s) < 7.0
        if mid.sum() < 30:
            return 0.0
        inc = edge(mid & (f > f[mid].max() - 8.0))
        if inc is None:
            return 0.0
        back = inc[0] - f; got = [edge((s * sd > 12.0) & (back > 28.0) & (back < 37.0)) for sd in (1, -1)]
        if any(g is None for g in got):
            return 0.0
        d = np.mean(got, 0) - inc
        return float(np.clip(np.degrees(np.arctan2(d[1], -d[0])), -8.0, 8.0))

    def _incisal_point(self, lv: np.ndarray, center: np.ndarray) -> np.ndarray:
        """Ponto incisal inferior: borda mais anterior e mais alta, perto da linha média."""
        fr = (lv - center) @ self.front
        la = (lv - center) @ self.lat
        mid = np.abs(la) < 6.0
        cand = lv[mid] if mid.sum() > 20 else lv
        frc = (cand - center) @ self.front
        front_most = cand[frc >= frc.max() - 2.5]
        p = front_most[np.argmax(front_most @ self.up)]
        # leva o ponto para a linha média (o meio entre os incisivos centrais)
        return p - ((p - center) @ self.lat) * self.lat

    def _zones(self, pts: np.ndarray) -> np.ndarray:
        """Zona de cada ponto da inferior: 0 anterior (incisivos), 1 canino, 2 posterior."""
        arch_center = self.incisal - self.front * 22.0
        rel = pts - arch_center
        ang = np.degrees(np.arctan2(np.abs(rel @ self.lat), rel @ self.front))
        zone = np.full(len(pts), 2)
        zone[ang < 40] = 1
        zone[ang < 22] = 0
        return zone

    def side_of(self, pts: np.ndarray) -> np.ndarray:
        return np.sign((pts - self.incisal) @ self.lat)

    # ---------- distâncias ----------
    def _to(self, other: str, pts: np.ndarray, normals: np.ndarray, m: np.ndarray, reach: float) -> np.ndarray:
        """Distância com sinal de `pts` (levados por `m`) à arcada `other`. Fica de fora (inf) o que não pode ser contato: perto
        da borda do escaneamento, ou uma face que olha para o mesmo lado que a outra (o avesso de uma casca aberta)."""
        sd, b = (self.sd_up, self._border["up"]) if other == "up" else (self.sd_lo, self._border["lo"])
        q = apply_transform(pts, m)
        dist, k = sd.tree.query(q, distance_upper_bound=reach, workers=_WORKERS)
        out = np.full(len(q), np.inf)
        ok = np.flatnonzero(np.isfinite(dist)); k = k[ok]
        n = sd.vertex_normals[k]
        good = ~b[k] & (np.einsum("ij,ij->i", normals[ok] @ m[:3, :3].T, n) < 0.2)
        ok, k, n = ok[good], k[good], n[good]
        out[ok] = np.einsum("ij,ij->i", q[ok] - sd.vertices[k], n)
        return out

    def signed(self, m: np.ndarray, max_range: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
        """(distâncias dos pontos inferiores à superior, dos superiores à inferior) com a inferior em `m`."""
        return (self._to("up", self.lo_pts, self.sd_lo.vertex_normals[self.lo_ids], m, max_range),
                self._to("lo", self.up_pts, self.sd_up.vertex_normals[self.up_ids], np.linalg.inv(m), max_range))

    def penetration(self, m: np.ndarray) -> float:
        d = np.concatenate(self.signed(m, 2.0))
        d = d[np.isfinite(d)]
        return float(max(0.0, -np.quantile(d, 0.0005))) if len(d) else 0.0

    def gap(self, m: np.ndarray) -> float:
        """Folga entre as arcadas pelos pontos amostrados (negativa = apertando), entre -1 e 2 mm; contínua, para a busca."""
        d = np.clip(np.concatenate(self.signed(m, 2.0)), -1.0, 2.0)
        k = max(int(len(d) * 0.0005), 2)                   # os poucos pontos extremos são ruído do escaneamento
        return float(np.partition(d, k)[k])

    def space(self, m: np.ndarray, reach: float = 6.0) -> tuple:
        """(menor espaço na frente, menor atrás) em mm; None onde passa de `reach`. A frente vai até o canino."""
        d = np.abs(self.sd_up.query(apply_transform(self.lo_pts, m), reach))
        out = []
        for z in (self.zone_of_lo_pts < 2, self.zone_of_lo_pts == 2):
            x = d[z & np.isfinite(d)]
            out.append(float(x.min()) if len(x) else None)
        return tuple(out)

    # ---------- poses ----------
    def _closest(self, m: np.ndarray, reach: float, most: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Vértices das duas arcadas (todos, não só a amostra) a menos de `reach` do contato em `m`; com `most`, só os mais fundos."""
        lo, up = self._all["lo"], self._all["up"]
        dl = self._to("up", self.sd_lo.vertices[lo], self.sd_lo.vertex_normals[lo], m, 1.5)
        du = self._to("lo", self.sd_up.vertices[up], self.sd_up.vertex_normals[up], np.linalg.inv(m), 1.5)
        a, b = np.flatnonzero(np.abs(dl) < reach), np.flatnonzero(np.abs(du) < reach)
        if most is not None:
            a, b = (k[np.argpartition(d[k], most)[:most]] if len(k) > most else k for k, d in ((a, dl), (b, du)))
        return lo[a], up[b]

    def _fine_gap(self, m, near) -> float:
        """Folga exata (ponto a triângulo) dos vértices `near`, sem os três mais fundos (ruído)."""
        lo, up = near
        d = np.concatenate([self.sd_up.query(apply_transform(self.sd_lo.vertices[lo], m), 1.5) if len(lo) else np.zeros(0),
                            self.sd_lo.query(apply_transform(self.sd_up.vertices[up], np.linalg.inv(m)), 1.5) if len(up) else np.zeros(0)])
        return float(np.partition(np.minimum(d, 1.5), 3)[3]) if len(d) > 3 else 1.5

    def tightness(self, m: np.ndarray | None = None) -> float:
        """Aperto entre as arcadas em `m`, medido em todos os vértices (mm)."""
        m = np.eye(4) if m is None else m
        return max(0.0, -self._fine_gap(m, self._closest(m, 0.8, 400)))

    def _guided(self, base: np.ndarray, axis_point: np.ndarray, axis_dir: np.ndarray, theta0: float | None = None,
                fine: bool = True, tol: float | None = None) -> tuple[np.ndarray, float]:
        """Gira a mandíbula no eixo entre os côndilos, já no lugar, até os dentes encostarem: a menor abertura em que o aperto
        não passa da tolerância. `theta0` (o ângulo do passo anterior) é só por onde a busca começa."""
        tol = self.s.tolerance if tol is None else tol
        if axis_dir @ self.open_axis < 0:                  # θ positivo sempre abre a boca
            axis_dir = -axis_dir
        lim_lo, lim_hi = np.radians(-6.0), np.radians(20.0)
        pose = lambda th: _axis_rotation(axis_point, axis_dir, th) @ base  # noqa: E731

        def solve(f, lo, hi, eps):
            """Raiz de f (crescente ao abrir) por falsa posição com bisseção: poucas medidas."""
            flo, fhi = f(lo), f(hi)
            side = 0
            for n in range(24):
                if hi - lo < eps:
                    break
                x = (lo * fhi - hi * flo) / (fhi - flo) if n % 4 != 3 else (lo + hi) / 2
                x = min(max(x, lo + 0.02 * (hi - lo)), hi - 0.02 * (hi - lo))
                fx = f(x)
                if abs(fx) < 0.0015:
                    return x
                if fx > 0:
                    hi, fhi = x, fx
                    if side == 1:
                        flo *= 0.5
                    side = 1
                else:
                    lo, flo = x, fx
                    if side == -1:
                        fhi *= 0.5
                    side = -1
            return hi
        rough = lambda th: self.gap(pose(th)) + tol  # noqa: E731
        lo = hi = float(np.clip(0.0 if theta0 is None else theta0, lim_lo, lim_hi)); step = np.radians(0.6)
        if rough(lo) > 0:
            while lo > lim_lo and rough(lo) > 0:
                hi, lo, step = lo, max(lim_lo, lo - step), step * 1.7
            if rough(lo) > 0:
                return pose(lo), lo                        # nem fechando mais encosta: fica no limite
        else:
            while hi < lim_hi and rough(hi) <= 0:
                lo, hi, step = hi, min(lim_hi, hi + step), step * 1.7
            if rough(hi) <= 0:
                return pose(hi), hi
        th = solve(rough, lo, hi, 2e-5)
        if fine:                                           # a amostra pode pular a ponta de uma cúspide: acerto com todos os vértices
            near = (np.zeros(0, int), np.zeros(0, int))
            for _round in range(4):                        # só os pontos mais fundos decidem; refaz a lista até ela não mudar nada
                near = tuple(np.union1d(a, b) for a, b in zip(near, self._closest(pose(th), 0.8, 250)))
                exact = lambda x: self._fine_gap(pose(x), near) + tol  # noqa: E731
                now = exact(th)
                if abs(now) < 0.004:
                    break
                w = np.radians(0.12); lo = hi = th
                for _ in range(8):                         # anda até trocar de lado; a amostra erra poucos décimos de grau
                    lo, hi = (hi, hi + w) if now <= 0 else (lo - w, lo)
                    if (exact(hi) > 0) if now <= 0 else (exact(lo) <= 0):
                        th = solve(exact, lo, hi, 1e-5)
                        break
                    w *= 1.5
                else:
                    break
        return pose(th), th

    def _transform_two_points(self, a, b, a2, b2) -> np.ndarray:
        """Transformação rígida que leva o segmento a–b em a2–b2 com a menor rotação."""
        r = _rotation_between(b - a, b2 - a2)
        m = np.eye(4)
        m[:3, :3] = r
        m[:3, 3] = a2 - r @ a
        return m

    def path(self, side: int, t: float) -> float:
        """Inclinação (rad) da reta que vai da fossa até onde o côndilo está depois de `t` mm."""
        a = self.s.inclination(side)
        return a if not self.s.curve else max(a + (CHORD - t) / (2.0 * self.s.curve), 0.0)

    def condyles_at(self, left: float, right: float) -> dict:
        """Onde ficam os côndilos quando cada um anda `left` / `right` mm na sua trajetória."""
        t = {1: float(left), -1: float(right)}
        both = min(t.values())
        out = {}
        for sd in (1, -1):
            a = self.path(sd, t[sd])
            p = self.condyles[sd] + (self.h_front * np.cos(a) - self.h_up * np.sin(a)) * t[sd]
            more = (t[sd] - both) * np.cos(a)              # só o que passa do outro lado vai para dentro
            if more > 0:
                p = p - self.lat * sd * (np.tan(self.s.bennett_of(sd)) * more + self.s.side_shift * min(more / 0.5, 1.0))
            out[sd] = p
        # a mandíbula é rígida: quem ficou para trás (o lado de trabalho) desliza para os lados até a distância fechar
        w = 1 if t[1] <= t[-1] else -1
        d = out[w] - out[-w]; n = self.lat * w; k = d @ n
        rest = max(self.s.intercondylar ** 2 - (d @ d - k * k), 0.0)
        out[w] = out[w] + (np.sqrt(rest) - k) * n
        return out

    def condyle_pose(self, left: float, right: float, theta0: float | None = None, fine: bool = True) -> tuple[np.ndarray, float]:
        """Qualquer excursão: os côndilos avançam `left` e `right` mm e a mandíbula fecha até os dentes encostarem.
        Iguais = protrusão; um só = lateralidade para o outro lado; os dois diferentes = lateroprotrusão."""
        c = self.condyles_at(left, right)
        base = self._transform_two_points(self.condyles[1], self.condyles[-1], c[1], c[-1])
        tol = self.s.tolerance
        if self.s.light is not None:                       # o aperto da oclusão some no primeiro milímetro
            tol += (min(self.s.light, tol) - tol) * min(max(left, right, 0.0), 1.0)
        return self._guided(base, c[1], c[-1] - c[1], theta0, fine, tol)

    def protrusion_pose(self, t: float, theta0: float | None = None) -> tuple[np.ndarray, float]:
        return self.condyle_pose(t, t, theta0)

    def retrusion_pose(self, t: float, theta0: float | None = None) -> tuple[np.ndarray, float]:
        """Recuo: os dois côndilos vão para trás no plano oclusal, e a mandíbula fecha até os dentes encostarem."""
        base = np.eye(4)
        base[:3, 3] = -self.front * t
        c1, c2 = self.condyles[+1] - self.front * t, self.condyles[-1] - self.front * t
        return self._guided(base, c1, c2 - c1, theta0)

    def lateral_pose(self, side: int, t: float, theta0: float | None = None) -> tuple[np.ndarray, float]:
        """`side`: +1 = movimento para a esquerda do paciente (côndilo de trabalho à esquerda)."""
        return self.condyle_pose(*((0.0, t) if side > 0 else (t, 0.0)), theta0)

    def opening_pose(self, opening_mm: float) -> np.ndarray:
        """Abre até o ponto incisal descer `opening_mm`: rotação nos côndilos, que na abertura natural também descem."""
        if opening_mm <= 0:
            return np.eye(4)
        s = self.s.opening_slide * opening_mm
        c = self.condyles_at(s, s)
        base = self._transform_two_points(self.condyles[1], self.condyles[-1], c[1], c[-1])
        axis = c[1] - c[-1]; axis = axis / np.linalg.norm(axis)
        if axis @ self.open_axis < 0:
            axis = -axis
        drop = lambda th: float((self.incisal - apply_transform(self.incisal[None], _axis_rotation(c[1], axis, th) @ base)[0]) @ self.up)  # noqa: E731
        a, b = 0.0, opening_mm / 80.0
        fa, fb = drop(a) - opening_mm, drop(b) - opening_mm
        for _ in range(12):
            if abs(fb) < 1e-6 or fb == fa:
                break
            a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
            fb = drop(b) - opening_mm
        return _axis_rotation(c[1], axis, b) @ base

    # ---------- movimentos ----------
    def _frame_info(self, m: np.ndarray, travel: float, reach: float = 6.0) -> MotionFrame:
        inc2 = apply_transform(self.incisal[None], m)[0]
        drop = float((self.incisal - inc2) @ self.up)
        d_lo, _ = self.signed(m, min(reach, 3.0))
        # folga posterior com distância exata: a aproximação ponto-plano só vale perto da superfície
        post = self.zone_of_lo_pts == 2
        dp = self.sd_up.query(apply_transform(self.lo_pts[post], m), reach)
        dp = dp[np.isfinite(dp)]
        # sinal negativo só é penetração de verdade quando pequeno; longe da superfície o sinal não
        # tem significado (o ponto pode estar "atrás" de outra face), então vale a distância
        dp = np.where(dp < -1.0, -dp, dp)
        min_post = float(dp.min()) if len(dp) else float("inf")
        contacts = {}
        touch = np.isfinite(d_lo) & (d_lo <= self.s.contact_distance)
        sides = self.side_of(apply_transform(self.lo_pts, np.eye(4)))
        for z, zname in ((0, "anterior"), (1, "canino"), (2, "posterior")):
            for sd, sname in SIDE_NAMES.items():
                contacts[f"{zname} {sname}"] = int((touch & (self.zone_of_lo_pts == z) & (sides == sd)).sum())
        return MotionFrame(m, travel, drop, min_post, contacts)

    def compute(self, kind: str, progress=lambda msg: None) -> Motion:
        s = self.s
        n = max(2, s.steps)
        frames = []
        if kind == PROTRUSION:
            ts = np.linspace(0, s.protrusion, n)
            theta = None
            for i, t in enumerate(ts):
                progress(f"{MOVEMENT_LABELS[kind]}: {i + 1}/{n}")
                m, theta = self.protrusion_pose(t, theta)
                frames.append(self._frame_info(m, t))
        elif kind == RETRUSION:
            theta = None
            for i, t in enumerate(np.linspace(0, s.retrusion, n)):
                progress(f"{MOVEMENT_LABELS[kind]}: {i + 1}/{n}")
                m, theta = self.retrusion_pose(t, theta)
                frames.append(self._frame_info(m, t))
        elif kind in (LATERAL_POS, LATERAL_NEG):
            side = 1 if kind == LATERAL_POS else -1
            # escala do côndilo de balanceio para o deslocamento incisal pedido (giro em torno do de trabalho)
            work = self.condyles[side]
            lever = np.linalg.norm((self.incisal - work) - ((self.incisal - work) @ self.up) * self.up)
            t_max = s.laterotrusion * s.intercondylar / max(lever, 1e-6)
            m, _th = self.condyle_pose(*((0.0, t_max) if side > 0 else (t_max, 0.0)), fine=False)
            got = float((apply_transform(self.incisal[None], m)[0] - self.incisal) @ self.lat * side)
            t_max *= s.laterotrusion / max(got, 1e-6)      # o desvio de Bennett soma no caminho dos incisivos
            theta = None
            for i, t in enumerate(np.linspace(0, t_max, n)):
                progress(f"{MOVEMENT_LABELS[kind]}: {i + 1}/{n}")
                m, theta = self.lateral_pose(side, t, theta)
                inc2 = apply_transform(self.incisal[None], m)[0]
                frames.append(self._frame_info(m, float((inc2 - self.incisal) @ self.lat * side)))
        elif kind == OPENING:
            for i, o in enumerate(np.linspace(0, s.max_opening, n)):
                frames.append(self._frame_info(self.opening_pose(o), o, reach=s.max_opening + 10))
        else:
            raise ValueError(f"movimento desconhecido: {kind}")
        path = np.array([apply_transform(self.incisal[None], f.matrix)[0] for f in frames])
        return Motion(kind, frames, self._summarize(kind, frames), path)

    def _summarize(self, kind, frames: list[MotionFrame]) -> dict:
        s = self.s
        last = frames[-1]
        out = {"movimento": MOVEMENT_LABELS[kind], "deslocamento_final_mm": round(last.travel, 2),
               "abertura_incisal_final_mm": round(last.incisal_drop, 2),
               "folga_posterior_final_mm": round(last.min_gap_posterior, 2)}
        if kind == OPENING:
            out["achados"] = [f"Abertura de {s.max_opening:.0f} mm nos incisivos deixa {last.min_gap_posterior:.2f} mm "
                              f"de espaço mínimo na região posterior."]
            return out
        # avalia a partir de 1 mm de excursão: perto da intercuspidação todos os dentes ainda tocam
        active = [f for f in frames if f.travel >= 1.0] or frames[-1:]

        def any_contact(key):
            return any(f.contacts.get(key, 0) > 0 for f in active)

        notes = []
        if kind == RETRUSION:
            zones = [z for z in ("anterior", "canino", "posterior")
                     if any(any_contact(f"{z} {n}") for n in SIDE_NAMES.values())]
            guide = "Contato em " + ", ".join(zones) if zones else "Sem contato dentário"
            notes.append("Contatos durante o recuo da mandíbula." if zones else
                         "Os dentes não se tocam durante o recuo.")
        elif kind == PROTRUSION:
            post = any(any_contact(f"posterior {n}") for n in SIDE_NAMES.values())
            ant = any(any_contact(f"{z} {n}") for z in ("anterior", "canino") for n in SIDE_NAMES.values())
            if ant and not post:
                guide = "Guia anterior"
                notes.append("Os dentes anteriores guiam a protrusão e os posteriores se separam.")
            elif post:
                guide = "Interferência posterior"
                notes.append("Há contato em dentes posteriores durante a protrusão.")
            else:
                guide = "Sem guia dentária"
                notes.append("Sem contatos dentários durante a protrusão (guia só condilar).")
            rise = last.incisal_drop
            ang = np.degrees(np.arctan2(rise, max(last.travel, 1e-6)))
            out["angulo_guia_incisal_graus"] = round(float(ang), 1)
        else:
            side = SIDE_NAMES[1] if kind == LATERAL_LEFT else SIDE_NAMES[-1]
            other = SIDE_NAMES[-1] if kind == LATERAL_LEFT else SIDE_NAMES[1]
            canine = any_contact(f"canino {side}")
            post_w = any_contact(f"posterior {side}")
            ant_w = any_contact(f"anterior {side}") or any_contact(f"anterior {other}")
            balancing = any_contact(f"posterior {other}") or any_contact(f"canino {other}")
            if canine and not post_w:
                guide = "Guia canina"
            elif canine and post_w:
                guide = "Função em grupo"
            elif post_w:
                guide = "Guia posterior (sem guia canina)"
            elif ant_w:
                guide = "Guia anterior"
            else:
                guide = "Sem guia dentária"
            notes.append(f"Lado de trabalho {side}: {guide.lower()}.")
            if balancing:
                notes.append(f"Interferência no lado de balanceio ({other}).")
                out["interferencia_balanceio"] = True
            else:
                out["interferencia_balanceio"] = False
            ang = np.degrees(np.arctan2(last.incisal_drop, max(last.travel, 1e-6)))
            out["angulo_guia_graus"] = round(float(ang), 1)
        if np.isfinite(last.min_gap_posterior) and last.min_gap_posterior > s.contact_distance:
            notes.append(f"Desoclusão posterior de {last.min_gap_posterior:.2f} mm no fim do movimento.")
        out["guia"] = guide
        out["achados"] = notes
        return out

    # ---------- mapas para exibição ----------
    def vertex_fields(self, m: np.ndarray, upper_vertices: np.ndarray, lower_vertices: np.ndarray,
                      max_range: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
        """Distâncias (aproximadas) de todos os vértices, com a inferior na pose `m`."""
        d_up = self.sd_lo.query_fast(apply_transform(upper_vertices, np.linalg.inv(m)), max_range)
        d_lo = self.sd_up.query_fast(apply_transform(lower_vertices, m), max_range)
        return d_up, d_lo


def motions(art: Articulator, kinds=tuple(MOVEMENT_LABELS), progress=lambda _m: None) -> dict:
    """{movimento: {"matrizes": (n, 4, 4), "resumo": {...}, "caminho": (n, 3)}}. O passo 0 é a posição do caso."""
    out = {}
    for k in kinds:
        m = art.compute(k, progress)
        M = np.array([f.matrix for f in m.frames]); M[0] = np.eye(4)
        path = np.array([q[:3, :3] @ art.incisal + q[:3, 3] for q in M])
        out[k] = {"matrizes": M, "resumo": m.summary, "caminho": path, "folga": [f.min_gap_posterior for f in m.frames]}
    return out


def pose_at(M: np.ndarray, u: float, pivot: np.ndarray) -> np.ndarray:
    """Matriz da mandíbula em `u` (0 a 1) do movimento, entre os passos calculados; `pivot` anda em linha reta entre eles."""
    x = float(np.clip(u, 0.0, 1.0)) * (len(M) - 1)
    i = min(int(x), len(M) - 2); k = x - i
    A, B = M[i], M[i + 1]
    R = A[:3, :3] @ Rotation.from_rotvec(k * Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()).as_matrix()
    c = (1 - k) * (A[:3, :3] @ pivot + A[:3, 3]) + k * (B[:3, :3] @ pivot + B[:3, 3])
    out = np.eye(4); out[:3, :3] = R; out[:3, 3] = c - R @ pivot
    return out


def compute_all(upper, lower, settings: ArticulatorSettings | None = None, kinds=None,
                with_fields: bool = True, progress=lambda msg: None) -> dict:
    """Calcula os movimentos e, opcionalmente, os mapas de distância por quadro e o mapa dinâmico."""
    art = Articulator(upper, lower, settings)
    kinds = kinds or [PROTRUSION, LATERAL_POS, LATERAL_NEG, OPENING]
    uv, lv = np.asarray(upper.vertices), np.asarray(lower.vertices)
    out = {"articulator": art, "motions": {}, "fields": {}, "dynamic": None}
    dyn_up = np.full(len(uv), np.inf)
    dyn_lo = np.full(len(lv), np.inf)
    for k in kinds:
        motion = art.compute(k, progress)
        out["motions"][k] = motion
        if with_fields:
            progress(f"{MOVEMENT_LABELS[k]}: mapas de contato…")
            per = []
            for f in motion.frames:
                du, dl = art.vertex_fields(f.matrix, uv, lv)
                per.append((du.astype(np.float32), dl.astype(np.float32)))
                if k != OPENING:
                    dyn_up = np.minimum(dyn_up, du)
                    dyn_lo = np.minimum(dyn_lo, dl)
            out["fields"][k] = per
    if with_fields:
        out["dynamic"] = (dyn_up, dyn_lo)
    return out

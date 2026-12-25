"""Articulador com as medidas do paciente: a mandíbula escaneada numa posição (protrusão ou lateralidade) mostra para onde cada
côndilo foi, e daí saem a inclinação condilar e o ângulo de Bennett de cada lado.

O registro pode ser um escaneamento vestibular que pega as duas arcadas, ou as duas arcadas completas exportadas nessa
posição. A mordida em oclusão é o ponto de partida. O que não se mede assim: onde o eixo dos côndilos fica de verdade (continua
o do triângulo de Bonwill), e a curva do caminho, porque um registro só dá dois pontos. Por isso cada ângulo sai com a sua margem."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .articulator import CHORD, LATERAL_LEFT, LATERAL_RIGHT, PROTRUSION, Articulator
from .registration import _apply, icp_point_to_plane

MIN_TRAVEL = 2.0           # mm que o côndilo precisa andar: com menos, o erro do escaneamento vira muitos graus
AXIS_DOUBT = 5.0           # mm de dúvida na posição do côndilo médio, que entra na margem


class RecordError(ValueError):
    """`code` diz o motivo: "fit" (não casou com as arcadas), "short" (andou pouco), "odd" (ângulo impossível)."""

    def __init__(self, code: str, value: float = 0.0):
        super().__init__(code); self.code, self.value = code, value


@dataclass
class JawRecord:
    matrix: np.ndarray         # da oclusão para a posição do registro (arcada inferior)
    error: float               # mm entre o registro e as arcadas, depois de encaixado
    spread: list               # a mesma matriz refeita sem um quarto dos pontos por vez: quanto o encaixe balança


def _some(mesh, n, seed=3):
    k = len(mesh.vertices)
    i = np.arange(k) if k <= n else np.sort(np.random.default_rng(seed).choice(k, n, replace=False))
    return np.asarray(mesh.vertices, float)[i], np.asarray(mesh.vertex_normals, float)[i]


def _fit(S, V, N, M, steps=(3.0, 1.0, 0.4)):
    for d in steps:                                        # de longe bastam poucos pontos dos dois lados; o acerto final usa todos
        k, j = (1, 1) if d < 0.5 else (4, 4)
        M = icp_point_to_plane(S[::k], V[::j], N[::j], M, max_dist=d, iterations=40, tol=2e-5 if d < 0.5 else 1e-3, sample=1.0).matrix
    return M


def _sweep(S, NS, V, N, keep=6):
    """Melhores posições de `S` sobre `V` partindo de todas as orientações: poucos pontos, e a face dos dois tem de olhar para o
    mesmo lado (um registro virado do avesso também encosta)."""
    rng = np.random.default_rng(4)
    a = rng.choice(len(S), min(260, len(S)), replace=False); b = rng.choice(len(V), min(5000, len(V)), replace=False)
    P, NP, T, NT = S[a], NS[a], V[b], N[b]; tree = cKDTree(T); c = P.mean(0)
    # onde o meio do registro pode cair: o meio da arcada e um ponto de cada lado
    e = np.linalg.svd(T - T.mean(0), full_matrices=False)[2]; x = (T - T.mean(0)) @ e[0]
    spots = [T.mean(0)] + [T[(x > np.quantile(x, q)) & (x <= np.quantile(x, q + 0.3))].mean(0) for q in (0.0, 0.35, 0.7)]
    out = []
    for R in Rotation.random(220, random_state=7).as_matrix():
        for g in spots:
            M = np.eye(4); M[:3, :3] = R; M[:3, 3] = g - R @ c
            for it in range(14):
                A = P @ M[:3, :3].T + M[:3, 3]; d, k = tree.query(A)
                ok = (d < (12.0 if it < 5 else 6.0 if it < 10 else 3.0)) & (np.einsum("ij,ij->i", NP @ M[:3, :3].T, NT[k]) > 0.3)
                if ok.sum() < 40:
                    break
                r = np.einsum("ij,ij->i", A[ok] - T[k[ok]], NT[k[ok]]); o = A[ok].mean(0)
                J = np.c_[np.cross(A[ok] - o, NT[k[ok]]), NT[k[ok]]]; w = 1.0 / (1.0 + (r / 2.0) ** 2)
                dx = -np.linalg.solve((J * w[:, None]).T @ J + 1e-3 * np.eye(6), (J * w[:, None]).T @ r)
                Q = np.eye(4); Q[:3, :3] = Rotation.from_rotvec(dx[:3]).as_matrix(); Q[:3, 3] = o - Q[:3, :3] @ o + dx[3:]; M = Q @ M
                if it == 4 and np.minimum(d, 6.0).mean() > 3.0:
                    break
            else:
                A = P @ M[:3, :3].T + M[:3, 3]; d, k = tree.query(A)
                fit = np.einsum("ij,ij->i", NP @ M[:3, :3].T, NT[k]) > 0.5
                out.append((float(np.where(fit, np.maximum(0, 1.5 - d), 0).sum()), M))
    return [M for _v, M in sorted(out, key=lambda q: -q[0])[:keep]]


def _pull(P, NP, M, T, NT, tree, reach, mine):
    """(distâncias de `P` em `M` à arcada, `M` um passo mais perto dela, só com os pontos `mine`)."""
    A = P @ M[:3, :3].T + M[:3, 3]; d, k = tree.query(A)
    d = np.where(np.einsum("ij,ij->i", NP @ M[:3, :3].T, NT[k]) > 0.3, d, 99.0)
    ok = mine & (d < reach)
    if ok.sum() < 30:
        return d, M
    r = np.einsum("ij,ij->i", A[ok] - T[k[ok]], NT[k[ok]]); o = A[ok].mean(0)
    s = max(float(np.median(np.abs(r))) * 3.0, 0.02); w = 1.0 / (1.0 + (r / s) ** 2)
    J = np.c_[np.cross(A[ok] - o, NT[k[ok]]), NT[k[ok]]]
    dx = -np.linalg.solve((J * w[:, None]).T @ J + 1e-6 * np.eye(6), (J * w[:, None]).T @ r)
    Q = np.eye(4); Q[:3, :3] = Rotation.from_rotvec(dx[:3]).as_matrix(); Q[:3, 3] = o - Q[:3, :3] @ o + dx[3:]
    return d, Q @ M


def _two(S, NS, M, U, L):
    """Encaixa as duas arcadas ao mesmo tempo, cada uma com a sua posição: cada ponto do registro fica com a arcada em que
    encaixa melhor. Devolve (posição na superior, na inferior, fração dos pontos que encaixou em cada uma)."""
    A = B = M; n = len(S); du = dl = None
    for reach in (*np.linspace(7.0, 1.0, 30), *[0.6] * 12):
        if du is None:
            du, dl = _pull(S, NS, A, *U, 0.0, np.zeros(n, bool))[0], _pull(S, NS, B, *L, 0.0, np.zeros(n, bool))[0]
        up = du <= dl
        du, A = _pull(S, NS, A, *U, reach, up); dl, B = _pull(S, NS, B, *L, reach, ~up)
    return A, B, float(((du < 0.25) & (du <= dl)).mean()), float(((dl < 0.25) & (dl < du)).mean())


def _near(S, M, tree, d):
    return tree.query(_apply(M, S), distance_upper_bound=d)[0] < d


def jaw_record(upper: trimesh.Trimesh, lower: trimesh.Trimesh, scans: list, progress=lambda _m: None) -> JawRecord:
    """Onde a mandíbula está em `scans` (um escaneamento com as duas arcadas, ou as duas em separado). `lower` já em oclusão."""
    (Vu, Nu), (Vl, Nl) = _some(upper, 60000), _some(lower, 60000)
    tu, tl = cKDTree(Vu), cKDTree(Vl)
    S, NS = (np.concatenate(x) for x in zip(*(_some(m, 14000 // len(scans)) for m in scans)))
    # 1) onde o registro está: as duas arcadas juntas, cada uma livre para andar
    few = np.random.default_rng(5).choice(len(S), min(2500, len(S)), replace=False)
    U, L = (Vu, Nu, tu), (Vl, Nl, tl)

    def tries():
        yield np.eye(4)                                    # o escâner costuma guardar tudo no mesmo lugar
        yield from _sweep(S, NS, np.r_[Vu, Vl], np.r_[Nu, Nl])
    best = None
    for M in tries():
        progress("record")
        got = _two(S[few], NS[few], M, U, L)
        if best is None or min(got[2:]) > min(best[2:]):
            best = got
        if min(best[2:]) > 0.3:
            break
    A, B, a, b = best
    if min(a, b) < 0.15:
        raise RecordError("fit")
    # 2) acerto fino de cada uma, só com os pontos dela
    A = _fit(S[_near(S, A, tu, 0.3) & ~_near(S, B, tl, 0.05)], Vu, Nu, A, (0.4,)); on = _near(S, A, tu, 0.25)
    P = _apply(A, S); B = B @ np.linalg.inv(A); mine = _near(P, B, tl, 0.3) & ~_near(S, A, tu, 0.1)
    rest = P[mine]; B = _fit(rest, Vl, Nl, B, (0.4,))
    low = _near(rest, B, tl, 0.25)
    r1 = _gap(S[on], A, Vu, Nu, tu); r2 = _gap(rest[low], B, Vl, Nl, tl)
    # 3) quanto o resultado balança: refaz sem um quarto da arcada por vez
    U, L = S[on], rest[low]
    along = lambda P: np.argsort(np.argsort((P - P.mean(0)) @ np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0])) * 4 // len(P)  # noqa: E731
    qu, ql = along(U), along(L); spread = []
    for q in range(4):
        dA = _fit(_apply(A, U[qu != q]), Vu, Nu, np.eye(4), (0.4,)); Bq = _fit(L[ql != q], Vl, Nl, B, (0.4,))
        spread += [np.linalg.inv(Bq), dA @ np.linalg.inv(B)]
    return JawRecord(np.linalg.inv(B), float(np.sqrt((r1 ** 2 + r2 ** 2) / 2)), spread)


def _gap(S, M, V, N, tree):
    P = _apply(M, S); _d, j = tree.query(P)
    return float(np.sqrt(np.mean(np.einsum("ij,ij->i", P - V[j], N[j]) ** 2)))


def _angles(art: Articulator, M: np.ndarray, off=0.0):
    """{lado: (para a frente, para baixo, para dentro)} do côndilo, com a mandíbula em `M`."""
    out = {}
    for sd in (1, -1):
        c = art.condyles[sd] + off; d = M[:3, :3] @ c + M[:3, 3] - c
        out[sd] = np.array([d @ art.h_front, -d @ art.h_up, -d @ art.lat * sd])
    return out


def measure(art: Articulator, rec: JawRecord) -> dict:
    """{"kind", "values": {nome em ArticulatorSettings: (graus, margem)}, "travel", "off"}: o que este registro diz do paciente.
    `off` é quanto o articulador, já com esses valores e fechando pelos dentes, fica longe do registro (mm, nos dentes)."""
    d = _angles(art, rec.matrix); left, right = d[1][0], d[-1][0]
    far = max(left, right)
    if far < MIN_TRAVEL:
        raise RecordError("short", far)
    kind = PROTRUSION if min(left, right) > 0.5 * far else LATERAL_LEFT if right > left else LATERAL_RIGHT
    sides = (1, -1) if kind == PROTRUSION else (-1,) if kind == LATERAL_LEFT else (1,)

    def read(x):
        out = {}
        for sd in sides:
            f, down, inside = x[sd]; r = "_right" if sd < 0 else ""
            out["condylar_right" if sd < 0 else "condylar_inclination"] = float(np.degrees(np.arctan2(down, max(f, 1e-6)) - (0.0 if not art.s.curve else (CHORD - np.hypot(f, down)) / (2.0 * art.s.curve))))
            if kind != PROTRUSION:
                out["bennett" + r] = float(np.degrees(np.arctan2(inside, max(f - max(x[-sd][0], 0.0), 1e-6))))
        return out
    got = read(d)
    jack = [read(_angles(art, M)) for M in rec.spread]
    axis = [read(_angles(art, rec.matrix, s * AXIS_DOUBT * v)) for v in (art.h_up, art.h_front, art.lat) for s in (1, -1)]
    values = {}
    for k, x in got.items():
        doubt = float(np.hypot(max(abs(j[k] - x) for j in jack), max(abs(j[k] - x) for j in axis)))
        if not (-10 if k.startswith("bennett") else 0) <= x <= (45 if k.startswith("bennett") else 75):
            raise RecordError("odd", x)
        values[k] = (max(x, 0.0), doubt)
    return {"kind": kind, "values": values, "travel": float(far), "error": rec.error}


def apply_values(settings, found: dict) -> None:
    """Põe em `settings` o que `measure` achou. Um lado só medido não muda o outro."""
    if settings.condylar_right is None:
        settings.condylar_right = settings.condylar_inclination
    if settings.bennett_right is None:
        settings.bennett_right = settings.bennett
    for k, (x, _d) in found["values"].items():
        setattr(settings, k, x)
        if k.startswith("bennett"):
            settings.side_shift = 0.0                      # um registro só não separa o desvio imediato: já está dentro do ângulo


def compare(art: Articulator, rec: JawRecord) -> float:
    """Quanto o articulador (com os côndilos onde o registro os pôs e fechando pelos dentes) fica longe do registro, em mm."""
    go = {}
    for sd, x in _angles(art, rec.matrix).items():
        f = go[sd] = max(x[0], 0.0)
        for _ in range(4):
            go[sd] = f / np.cos(art.path(sd, go[sd]))
    m, _th = art.condyle_pose(go[1], go[-1])
    P = art.lo_pts
    return float(np.linalg.norm(_apply(m, P) - _apply(rec.matrix, P), axis=1).mean())

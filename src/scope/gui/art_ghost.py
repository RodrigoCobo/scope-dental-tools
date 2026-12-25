"""Articulador fantasma: um aparelho moderno e transparente, sempre do mesmo tamanho, com as arcadas montadas nele. Os
côndilos e a inclinação de cada guia condilar são os de verdade; a base anda com a mandíbula e o braço de cima fica parado.

As peças são volumes simples (distância com sinal numa grade), unidos em curva. Eixos do aparelho: x para a esquerda do
paciente, y para a frente, z para o alto, com a origem no meio dos côndilos."""

from __future__ import annotations

import numpy as np

STEP = 1.0                 # mm da grade
# parte → (cor, opacidade de frente, opacidade no contorno). "up…" fica parado, "lo…" anda com a mandíbula
STYLE = {"body": ("#dcefff", 0.05, 0.52), "dark": ("#6f8ea6", 0.20, 0.60), "mark": ("#3fe0c0", 0.42, 0.45),
         "pin": ("#a9c4d8", 0.42, 0.55), "table": ("#3fe0c0", 0.34, 0.50), "spot": ("#ffd166", 0.95, 0.0)}
PIN = ("up_pin", "lo_table", "up_spot")                    # o pino, a mesa e o ponto onde ele toca: podem ser escondidos
NAMES = tuple(f"{side}_{k}" for side in ("up", "lo") for k in ("body", "dark", "mark")) + PIN


def _round(a, b, r=1.3):
    """Interseção de duas formas com a quina arredondada."""
    a, b = a + r, b + r
    return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r


def _blend(a, b, r=1.5):
    """União em curva de `r` mm."""
    h = np.clip(0.5 + 0.5 * (b - a) / r, 0.0, 1.0)
    return b + (a - b) * h - r * h * (1.0 - h)


def _curve(v, at, val):
    """Valor que passa por (`at`, `val`) sem quinas."""
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(at, val)(np.clip(v, at[0], at[-1])).astype(np.float32)


class _Grid:
    """Grade de uma peça; os métodos devolvem a distância até uma forma."""

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, float); self.shape = np.ceil((np.asarray(hi, float) - self.lo) / STEP).astype(int) + 1
        ax = [(self.lo[k] + STEP * np.arange(self.shape[k])).astype(np.float32) for k in range(3)]
        self.x, self.y, self.z = ax[0][:, None, None], ax[1][None, :, None], ax[2][None, None, :]

    def mesh(self, f):
        import pyvista as pv
        g = pv.ImageData(dimensions=self.shape, spacing=(STEP,) * 3, origin=self.lo)
        g.point_data["d"] = np.asarray(np.broadcast_to(f, self.shape), np.float32).ravel(order="F")
        m = g.contour([0.0], scalars="d", method="flying_edges", compute_normals=False); m.clear_data()
        return m

    def disc(self, x, y, z0, z1, r, edge=1.3):
        return _round(np.hypot(self.x - x, self.y - y) - r, np.maximum(z0 - self.z, self.z - z1), edge)

    def along_x(self, x0, x1, y, z, r):
        return _round(np.hypot(self.y - y, self.z - z) - r, np.maximum(x0 - self.x, self.x - x1))

    def slab(self, half, y0, y1, z0, z1, r=2.0):
        """Placa de contorno livre: `half` é a meia largura ao longo de y."""
        return _round(_round(np.abs(self.x) - half, np.maximum(y0 - self.y, self.y - y1), 6.0), np.maximum(z0 - self.z, self.z - z1), r)

    def tri(self, mid, z0, z1, r):
        """Plaquinha triangular de cantos redondos, com a ponta para a frente."""
        x, y = np.abs(self.x - mid[0]), self.y - mid[1]
        return _round(_round(np.maximum(0.866 * x + 0.5 * y, -y) - r * 0.72, np.hypot(x, y) - r * 1.08, 5.0), np.maximum(z0 - self.z, self.z - z1))


class _Guide(_Grid):
    """Grade deitada na trajetória de um côndilo: `t` ao longo dela, `n` para longe dela, `x` contado do côndilo."""

    def __init__(self, side, h, tilt, run):
        c = np.array([side * h, 0.0, 0.0]); super().__init__(c + (-24, -26, -26), c + (24, 34, 34))
        k, s = np.cos(tilt), np.sin(tilt)
        self.x = (self.x - side * h) * side; y, z = self.y, self.z
        self.t, self.n = k * y - s * z, s * y + k * z

    def block(self, x, t, n, r=2.0):
        q = [np.abs(v - (a + b) / 2) - (b - a) / 2 + r for v, (a, b) in ((self.x, x), (self.t, t), (self.n, n))]
        return np.sqrt(sum(np.maximum(a, 0) ** 2 for a in q)) + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - r

    def pin(self, x, t, n0, n1, r, knurl=0.0):
        """Cilindro apoiado na guia; `knurl` faz o recartilhado."""
        a = np.arctan2(self.t - t, self.x - x)
        return _round(np.hypot(self.x - x, self.t - t) - r - knurl * np.cos(20 * a), np.maximum(n0 - self.n, self.n - n1), 1.0)


def _world(parts, art):
    """Junta as peças e leva do referencial do aparelho para o do caso."""
    parts = [p.triangulate() if not p.is_all_triangles else p for p in parts]
    m = parts[0].append_polydata(*parts[1:]) if len(parts) > 1 else parts[0]
    p = np.asarray(m.points, float); m.points = art.condyle_mid + p[:, :1] * art.lat + p[:, 1:2] * art.h_front + p[:, 2:3] * art.h_up
    m.clear_data()
    return m.compute_normals(cell_normals=False, split_vertices=False, consistent_normals=True, auto_orient_normals=True)


def _loop(P, w=0.35, close=True):
    import pyvista as pv
    P = np.asarray(P, float)
    return pv.lines_from_points(np.r_[P, P[:1]] if close else P).tube(radius=w, n_sides=10)


def _circle(c, r, a=(1, 0, 0), b=(0, 1, 0), n=72):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)[:, None]
    return np.asarray(c, float) + r * (np.cos(t) * np.asarray(a, float) + np.sin(t) * np.asarray(b, float))


ARM, BASE, PIN_AT = 21.0, -99.0, 114.0                     # mm a partir do eixo dos côndilos: braço de cima, base e pino


def ghost(art, progress=None):
    """{nome: malha do pyvista}, um item para cada parte de `NAMES`."""
    import pyvista as pv
    R = np.array([art.lat, art.h_front, art.h_up]); here = lambda v: (np.asarray(v, float) - art.condyle_mid) @ R.T  # noqa: E731
    h = art.s.intercondylar / 2; U, L = here(art.upper.vertices), here(art.lower.vertices)
    top, low = float(np.percentile(U[:, 2], 99.0)), float(np.percentile(L[:, 2], 1.0))
    # as medidas do aparelho são fixas; só cede se o escaneamento não couber nele
    arm, base = max(ARM, top + 10.0), min(BASE, low - 12.0)
    pin = max(PIN_AT, float(np.percentile(np.r_[U, L][:, 1], 99.8)) + 14.0); mid = (0.0, float(np.median(U[:, 1])) - 2.0)
    run = art.s.protrusion + 1.0                           # até onde o côndilo corre dentro da guia
    tilt = {sd: art.s.inclination(sd) for sd in (1, -1)}
    out = {n: [] for n in NAMES}

    # ---- braço de cima: uma peça só, estreita na frente e larga atrás, com os dois tambores que seguram as guias
    g = _Grid((-h + 4, -26, -6), (h - 4, pin + 17, arm + 9))
    half = _curve(g.y, (-22, -8, 12, 34, 62, pin + 14), (22, 25, 19, 13.5, 12.0, 11.5))
    f = g.slab(half, -20, pin + 13, arm - 4.5, arm + 4.5, 3.0)
    f = _blend(f, _round(_round(np.abs(g.x) - 11.5, np.abs(g.y - pin - 10.0) - 3.0, 2.0), np.maximum(arm - 14 - g.z, g.z - arm), 1.5), 5.0)     # a aba da frente
    drum = g.along_x(-h + 15.5, h - 15.5, -3, 11, 11.0)
    neck = _round(np.abs(g.x) - 21.0, np.maximum(np.abs(g.y + 5) - 9.0, np.maximum(8 - g.z, g.z - arm)), 3.0)
    f = _blend(f, _blend(drum, neck, 6.0), 9.0)
    f = np.maximum(f, -(np.hypot(g.x, g.y - pin) - 3.4))
    out["up_body"].append(g.mesh(f))
    # manípulos do braço e a trava do pino
    g = _Grid((-22, -20, arm + 2), (22, 8, arm + 15))
    a = [np.hypot(g.x - s * 13.0, g.y + 7) - 6.4 - 0.3 * np.cos(20 * np.arctan2(g.y + 7, g.x - s * 13.0)) for s in (1, -1)]
    out["up_dark"].append(g.mesh(np.minimum(*[_round(q, np.maximum(arm + 4.7 - g.z, g.z - arm - 11.5), 1.0) for q in a])))
    out["up_mark"] += [_loop(_circle((s * 13.0, -7, arm + 11.6), 4.7)) for s in (1, -1)]
    g = _Grid((6, pin - 9, arm - 16), (26, pin + 9, arm + 2))
    q = np.hypot(g.y - pin, g.z - arm + 7.5) - 6.0 - 0.3 * np.cos(20 * np.arctan2(g.z - arm + 7.5, g.y - pin))
    out["up_dark"].append(g.mesh(np.minimum(_round(q, np.maximum(15 - g.x, g.x - 22), 1.0), g.along_x(2, 16, pin, arm - 7.5, 2.0))))
    out["up_mark"].append(_loop(_circle((22.1, pin, arm - 7.5), 4.3, (0, 1, 0), (0, 0, 1))))
    # guias condilares, com o manípulo, o leque dos graus e a alavanca
    for sd in (1, -1):
        g = _Guide(sd, h, tilt[sd], run); far = run + 9.5
        f = g.block((-9.5, 9.5), (-10.0, far), (-3.0, 11.5), 2.2)
        f = np.maximum(f, -(np.sqrt(g.x ** 2 + (g.t - np.clip(g.t, -0.5, run)) ** 2 + g.n ** 2) - 6.8))                     # onde o côndilo corre
        f = np.maximum(f, -np.maximum(np.maximum(np.abs(g.x) - 6.8, g.n), np.maximum(-7.3 - g.t, g.t - run - 6.3)))        # aberta por baixo
        f = _blend(f, g.block((-15.5, -8.0), (-7.0, 7.0), (0.0, 11.0), 3.0), 2.0)                                           # encaixe no tambor
        out["up_dark"].append(g.mesh(f))
        fan = _round(np.hypot(g.x, g.t - 1.0) - 14.0, np.maximum(11.7 - g.n, g.n - 14.0), 0.9)
        out["up_body"].append(g.mesh(_blend(np.maximum(fan, np.abs(g.x) - 11.0), g.pin(0, 1.0, 13.0, 16.5, 8.0), 1.5)))
        out["up_dark"].append(g.mesh(g.pin(0, 1.0, 16.7, 24.5, 6.8, 0.3)))
        k, s = np.cos(tilt[sd]), np.sin(tilt[sd]); at = lambda x, t, n, sd=sd, k=k, s=s: np.array([sd * (h + x), k * t + s * n, -s * t + k * n])  # noqa: E731
        e1, e2 = at(1, 0, 0) - at(0, 0, 0), at(0, 1, 0) - at(0, 0, 0)
        out["up_mark"].append(_loop(_circle(at(0, 1.0, 24.6), 5.0, e1, e2)))
        lever = g.block((11.0, 13.4), (-3.2, 3.2), (4.0, 23.0), 1.1); lever = _blend(lever, g.block((9.0, 12.5), (-4.5, 4.5), (2.0, 9.0), 1.1), 1.5)
        out["up_mark"].append(g.mesh(lever))
        # graus no tambor, com o ponteiro na inclinação deste lado
        x = sd * (h - 15.3); on = lambda a, r, x=x: np.array([x, -3 + r * np.sin(a), 11 + r * np.cos(a)])  # noqa: E731
        for d in range(0, 61, 15):
            out["up_mark"].append(pv.Tube(pointa=on(np.radians(d), 11.1) - (sd * 6.0, 0, 0), pointb=on(np.radians(d), 11.1) - (sd * 1.0, 0, 0), radius=0.28, n_sides=8))
        p = on(tilt[sd], 13.2) - (sd * 1.0, 0, 0)
        out["up_mark"].append(pv.Cone(center=p, direction=on(tilt[sd], 0.0) - on(tilt[sd], 1.0), height=3.4, radius=1.3, resolution=20))
    # pino incisal: a ponta redonda encosta na mesa. Uma peça só, para poder alongar com a mordida aberta
    top_of = base + 15.0; art.pin = np.array([0.0, pin, top_of])
    prof = [(0.0, 0.0), (0.7, 0.12), (1.2, 0.5), (1.5, 1.1), (1.7, 2.0), (2.7, 7.0), (2.7, arm + 13 - top_of), (0.0, arm + 13 - top_of)]
    rod = pv.lines_from_points(np.array([(r, 0.0, z) for r, z in prof])).extrude_rotate(resolution=48, capping=False).triangulate(); rod.translate((0, pin, top_of), inplace=True)
    out["up_pin"] = [rod.clean()] + [_loop(_circle((0, pin, z), 2.8), 0.28) for z in np.arange(top_of + 13, arm - 12, 5.0)]
    out["up_spot"] = [_loop(_circle((0, pin, top_of + 0.2), 3.0), 0.4)]

    # ---- base: o braço e, atrás, o "U" que sobe até os côndilos
    g = _Grid((-h - 13, -32, base - 6), (h + 13, pin + 21, 7))
    half = _curve(g.y, (-20, 2, 20, 40, 66, pin + 18), (h - 2, h - 8, 27, 17.5, 15.5, 14.0))
    arm_lo = g.slab(half, -18, pin + 17, base - 4.5, base + 4.5, 3.0)
    arm_lo = np.maximum(arm_lo, -_round(np.abs(g.x) - 1.3, pin + 9.0 - g.y + 0 * g.z, 0.4))                                # o rasgo da frente
    H = -base; back = _curve(g.z, (base - 5, base + 0.25 * H, base + 0.6 * H, 6), (-8, -13, -12, 0))                     # visto de lado, arqueia para trás
    deep = _curve(g.z, (base - 5, base + 0.4 * H, -12, 6), (11, 9.5, 7.5, 7.0))
    outer = _curve(g.z, (base - 5, base + 0.12 * H, base + 0.45 * H, -8, 6), (h - 6, h + 3, h + 9, h + 7.5, h + 6.5))
    zc = -0.40 * H; inner = np.where(g.z > zc, np.abs(g.x) - (h - 7.0),
                                    (np.hypot(g.x / (h - 7.0), (g.z - zc) / (zc - base - 5.0)) - 1.0) * (zc - base - 5.0))      # por dentro é redondo
    u = _round(_round(np.abs(g.x) - outer, -inner, 3.0), np.maximum(np.abs(g.y - back) - deep, np.maximum(base - 4.5 - g.z, g.z + 7.5)), 3.0)
    f = _blend(arm_lo, u, 9.0)
    for sd in (1, -1):
        f = _blend(f, g.disc(sd * h, 0, -12, 0, 2.9), 2.0)                                                                  # o colo do côndilo
        f = np.minimum(f, g.disc(sd * (h - 15), -10, base - 6, base - 3, 5.5))
    out["lo_body"].append(g.mesh(f))
    strip = _round(_round(np.abs(g.x) - outer - 0.9, outer - 2.0 - np.abs(g.x), 0.8), np.maximum(np.abs(g.y - back) - deep * 0.55, np.maximum(base + 8 - g.z, g.z + 18)), 1.0)
    out["lo_dark"].append(g.mesh(strip))                   # a empunhadura nas laterais
    for sd in (1, -1):
        out["lo_mark"] += [pv.Sphere(radius=5.6, center=(sd * h, 0, 0), theta_resolution=48, phi_resolution=48),
                           _loop(_circle((sd * h, 0, -7.4), 4.4), 0.35)]
    # mesa incisal: bloco translúcido com a canaleta
    g = _Grid((-15, pin - 13, base + 2), (15, pin + 13, base + 18))
    f = _round(_round(np.abs(g.x) - 11.5, np.maximum(np.hypot(g.x, np.maximum(g.y - pin, 0)) - 11.5, pin - 9 - g.y), 2.0), np.maximum(base + 4.7 - g.z, g.z - base - 15.0), 1.2)
    far = 5.0 - np.hypot(g.x, g.y - pin)                   # a canaleta não passa no meio: é ali que o pino encosta
    for v in (g.x, g.y - pin):
        f = np.maximum(f, -np.maximum(np.maximum(np.abs(v) - 1.2, base + 12.5 - g.z), far))
    out["lo_table"] = [g.mesh(f)]

    # ---- as plaquinhas de montagem
    for side, z in (("up", arm - 4.6), ("lo", base + 4.6)):
        s = 1.0 if side == "lo" else -1.0; z0, z1 = sorted((z, z + s * 5.0))
        g = _Grid((-28, mid[1] - 28, z0 - 2), (28, mid[1] + 28, z1 + 2))
        f = g.tri(mid, z0, z1, 23.0)
        for y in (-9.0, 0.0, 9.0):
            f = np.maximum(f, -np.maximum(np.abs(g.y - mid[1] - y) - 1.3, np.minimum(z1 - 1.8 - g.z, 99) if s > 0 else np.minimum(g.z - z0 - 1.8, 99)))
        out[side + "_dark"].append(g.mesh(f))
    return {n: _world(p, art) for n, p in out.items() if p}


def reach(art, M):
    """(quanto a ponta do pino desce, em mm, para encostar na mesa com a mandíbula em `M`; se ela encosta). Longe da mesa, como na
    boca bem aberta, o pino volta ao tamanho dele."""
    R = np.array([art.lat, art.h_front, art.h_up]); M = np.asarray(M, float); T = art.pin
    p = R @ (M[:3, :3] @ (art.condyle_mid + T @ R) + M[:3, 3] - art.condyle_mid); n = R @ M[:3, :3] @ art.h_up
    if n[2] < 0.3:
        return 0.0, False
    z = p[2] - (n[0] * (T[0] - p[0]) + n[1] * (T[1] - p[1])) / n[2]; off = float(np.linalg.norm([T[0] - p[0], T[1] - p[1], z - p[2]]))
    w = float(np.clip((11.0 - off) / 2.0, 0.0, 1.0))
    return float(z - T[2]) * w, w >= 1.0


def paint(actor, name):
    """Vidro fino: quase nada de frente, brilho onde a superfície vira de lado e um reflexo de luz por cima."""
    color, face, rim = STYLE[name.split("_")[1]]
    p = actor.GetProperty(); p.SetOpacity(0.2); p.SetBackfaceCulling(True); p.SetInterpolationToPhong(); actor.prop.color = color
    actor.GetShaderProperty().AddFragmentShaderReplacement(
        "//VTK::Light::Impl", True,
        "//VTK::Light::Impl\n"
        "  vec3 gn = normalize(normalVCVSOutput);\n"
        "  float rim = pow(1.0 - clamp(abs(gn.z), 0.0, 1.0), 1.8);\n"
        "  float shine = pow(max(dot(gn, normalize(vec3(-0.35, 0.65, 0.68))), 0.0), 90.0);\n"
        f"  gl_FragData[0] = vec4(diffuseColor * (0.7 + 0.5 * rim) + 0.3 * shine, {face} + {rim} * rim + 0.07 * shine);\n", False)
    actor.SetUseBounds(False)                              # os botões de vista continuam enquadrando os dentes
    actor.SetPickable(False)

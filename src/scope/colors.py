"""Mapas de cor por vértice (paleta própria do Scope)."""

from __future__ import annotations

import numpy as np

BASE = np.array([226, 220, 208])  # marfim neutro
BASE_UPPER = np.array([170, 192, 214])  # azul-acinzentado claro
BASE_LOWER = np.array([236, 224, 198])  # marfim

# (distância com sinal em mm, cor RGB). Negativo = penetração.
_PROXIMITY_STOPS = [
    (-0.30, (150, 0, 60)),
    (-0.10, (230, 30, 50)),
    (-0.05, (245, 120, 40)),
    (0.00, (250, 210, 60)),
    (0.10, (90, 200, 110)),
    (0.25, (60, 170, 210)),
    (0.50, (80, 90, 200)),
]

_LOAD_STOPS = [(0.0, (70, 190, 90)), (0.5, (250, 215, 60)), (1.0, (220, 40, 40))]


def _interp(values: np.ndarray, stops) -> np.ndarray:
    xs = np.array([s[0] for s in stops])
    cs = np.array([s[1] for s in stops], dtype=float)
    v = np.clip(values, xs[0], xs[-1])
    return np.stack([np.interp(v, xs, cs[:, k]) for k in range(3)], axis=1)


def proximity_colors(signed: np.ndarray, scale_penetration: float = 0.05, proximity_range: float = 0.5,
                     base: np.ndarray = BASE) -> np.ndarray:
    """Cores pela distância com sinal. As faixas de penetração são relativas ao alvo de penetração."""
    s = np.asarray(signed, dtype=float)
    scaled = s.copy()
    neg = s < 0
    scaled[neg] = s[neg] * (0.05 / max(scale_penetration, 1e-6))
    pos = s > 0
    scaled[pos] = s[pos] * (0.5 / max(proximity_range, 1e-6))
    rgb = _interp(scaled, _PROXIMITY_STOPS)
    rgb[~np.isfinite(s) | (scaled > 0.5)] = base
    return rgb.astype(np.uint8)


def load_colors(density: np.ndarray, vmax: float | None = None, base: np.ndarray = BASE) -> np.ndarray:
    d = np.asarray(density, dtype=float)
    vmax = vmax if vmax else (d.max() if d.max() > 0 else 1.0)
    t = d / vmax
    rgb = _interp(t, _LOAD_STOPS)
    rgb[t < 0.02] = base
    return rgb.astype(np.uint8)


def legend_proximity(scale_penetration: float = 0.05, proximity_range: float = 0.5) -> list[tuple[str, tuple]]:
    p, r = scale_penetration * 1000, proximity_range * 1000
    return [
        (f"penetração > {2 * p:.0f} µm", _PROXIMITY_STOPS[1][1]),
        (f"penetração {p:.0f} µm", _PROXIMITY_STOPS[2][1]),
        ("contato (0 µm)", _PROXIMITY_STOPS[3][1]),
        (f"folga {r / 5:.0f} µm", _PROXIMITY_STOPS[4][1]),
        (f"folga {r / 2:.0f} µm", _PROXIMITY_STOPS[5][1]),
        (f"folga {r:.0f} µm", _PROXIMITY_STOPS[6][1]),
    ]


# mapa de calor do encaixe de scanbody: fração da escala (0 = encostado, 1 = longe) → cor
_FIT_STOPS = [(0.00, (28, 70, 235)), (0.18, (40, 150, 240)), (0.38, (60, 200, 120)), (0.60, (250, 222, 60)),
              (0.80, (245, 130, 40)), (1.00, (225, 40, 40))]
FIT_HIDDEN = (150, 156, 162)  # parte sem escaneamento (enterrada na gengiva)


def fit_colors(distance: np.ndarray, vmax: float = 0.30) -> np.ndarray:
    """Azul onde a malha da biblioteca bate com o escaneamento, passando por verde e amarelo até vermelho
    (distância ≥ `vmax` mm). NaN (enterrado) fica cinza."""
    d = np.asarray(distance, dtype=float)
    rgb = _interp(d / max(vmax, 1e-6), _FIT_STOPS)
    rgb[~np.isfinite(d)] = FIT_HIDDEN
    return rgb.astype(np.uint8)


def fit_gradient_css(vmax: float = 0.30) -> str:
    stops = ", ".join(f"stop:{p:.2f} rgb({c[0]},{c[1]},{c[2]})" for p, c in _FIT_STOPS)
    return f"qlineargradient(x1:0, y1:0, x2:1, y2:0, {stops})"

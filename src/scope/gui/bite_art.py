"""Articulador do ajuste oclusal: abrir a mordida em milímetros e deslizar a mandíbula com os dentes encostados. A posição
que está na tela é a que é exportada. O painel é o de `art_dock`; aqui está de onde ele tira as arcadas."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..articulator import Articulator, midline
from ..i18n import t
from .art_dock import FINE, SLIDES, VALUES, ArtDock  # noqa: F401


def face_frame(data, turn: float = 0.0) -> SimpleNamespace:
    """Direções do paciente: para cima, para a esquerda e para a frente, com o centro na linha média. A linha média sai do
    espelhamento das duas arcadas em oclusão; `turn` (°) é a correção de quem olha."""
    kept = data.setdefault("face", {})
    if data["option"] not in kept:
        a, lo = data["fit"].arches["upper"], data["fit"].arches["lower"]
        up = -np.asarray(a.up, float) / np.linalg.norm(a.up)
        f = a.out.mean(0); f = f - (f @ up) * up
        f /= np.linalg.norm(f)
        M = np.asarray(data["result"].matrix); P = np.r_[a.points, lo.points @ M[:3, :3].T + M[:3, 3]]
        kept[data["option"]] = (up, P.mean(0), f) if data["hemi"] else (up, *midline(P, up, f))
    up, c, f = kept[data["option"]]
    r = np.radians(turn)
    f = np.cos(r) * f + np.sin(r) * np.cross(up, f)
    return SimpleNamespace(center=c, up=up, front=f, lateral=np.cross(up, f))


def _build(data, matrix, settings, turn=0.0, progress=None):
    """Articulador com a inferior já em oclusão. Os scanbodies ficam de fora, como no encaixe."""
    lower = data["fit"].arches["lower"].mesh.copy(); lower.apply_transform(matrix)
    f = face_frame(data, turn); art = Articulator(data["fit"].arches["upper"].mesh, lower, settings, frame=f); art.pivot = np.asarray(f.center, float)
    art.s.tolerance = float(np.clip(art.tightness(), art.s.tolerance, 0.35))    # parte do contato que o encaixe deixou
    return art


def _fields(data, matrix, reach, progress=None):
    """Contato na posição `matrix` e o menor espaço na frente e atrás (None = longe)."""
    f = data["contacts"].fields(matrix, reach)
    fr = face_frame(data); v = np.asarray(data["lower0"].vertices, float) @ matrix[:3, :3].T
    ids = data["fit"].arches["lower"].keep; at = v @ fr.front
    ahead = at > (np.percentile(at[ids], 1) + np.percentile(at[ids], 99)) / 2
    d = f["lower"].signed
    low = lambda s: float(d[s].min()) if s.any() and np.isfinite(d[s]).any() else None  # noqa: E731
    return f, (low(ahead), low(~ahead))


def _whole(data, matrix):
    """As duas arcadas em oclusão, para encaixar o registro do paciente em cima."""
    lower = data["lower0"].copy(); lower.apply_transform(matrix)
    return data["upper"], lower


class BiteArt(ArtDock):
    def tx(self, key, **kw):
        return t("bite.art." + key, **kw)

    def ready(self):
        return self.view.data is not None and not self.view.data["hemi"]      # a hemiarcada não tem os dois lados para montar

    def job(self, settings, turn):
        d = self.view.data
        return _build, (d, np.array(d["result"].matrix), settings, turn)

    def arches(self):
        d, M = self.view.data, np.array(self.view.data["result"].matrix)
        return lambda: _whole(d, M)

    def pose_key(self):
        return id(self.view.data), np.asarray(self.view.data["result"].matrix).tobytes()

    def view_key(self):
        return id(self.view.data)

    def space_job(self, matrix, reach):
        return _fields, (self.view.data, matrix @ np.asarray(self.view.data["result"].matrix), reach)

    def case_key(self):
        return tuple(sorted(str(p) for p in self.view.paths.values() if p))

    def solo(self, on):
        self.view._look("upper" if on else "bite")

    def straight_up(self):
        return face_frame(self.view.data).up

    def front(self):
        self.view._buccal(self.view.data["upper"])

    def show_pose(self):
        self.view.art_moved()

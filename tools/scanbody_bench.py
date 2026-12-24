"""Teste artificial da identificação de scanbodies, com gabarito.

Monta arcadas sintéticas: um rebordo de gengiva (superfície), alguns "dentes" e scanbodies DA PRÓPRIA BIBLIOTECA em
posições, inclinações e giros conhecidos, com a base enterrada na gengiva e ruído de escaneamento. Roda a
identificação e mede, para cada scanbody colocado:

  - achado ou não;
  - modelo exato / modelo de formato idêntico (está nos equivalentes) / errado;
  - erro de posição da plataforma (mm) e do eixo (graus);
  - erro do giro, medido nos pontos de indexação (chanfro/entalhe): deslocamento médio em mm.

Uso:
  python tools/scanbody_bench.py --arches 20 --seed 1 --out bench.json [--library library]
O resultado também sai em texto no fim. Com a mesma semente, as arcadas são as mesmas: dá para comparar versões.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scope.scanbody import detect  # noqa: E402
from scope.scanbody.library import default_root, scan_library, usable  # noqa: E402

NOISE = 0.012  # mm (desvio do ruído do escaneamento)


def _ridge(rng) -> tuple[trimesh.Trimesh, callable]:
    """Rebordo em ferradura como superfície de altura z = g(x, y). Devolve a malha e g."""
    R0, W = 24.0, 6.5

    def g(x, y):
        r = np.hypot(x, y + 8.0)
        d = (r - R0) / W
        return 2.5 * np.exp(-d * d) - 2.5 + 0.25 * np.sin(x * 0.4) * np.cos(y * 0.3)

    xs = np.arange(-34, 34.01, 0.45)
    ys = np.arange(-36, 22.01, 0.45)
    X, Y = np.meshgrid(xs, ys)
    keep = np.abs(np.hypot(X, Y + 8.0) - R0) < 11.0
    Z = g(X, Y)
    idx = -np.ones(X.shape, int)
    idx[keep] = np.arange(keep.sum())
    v = np.c_[X[keep], Y[keep], Z[keep]]
    f = []
    for i in range(X.shape[0] - 1):
        for j in range(X.shape[1] - 1):
            a, b, c, d = idx[i, j], idx[i, j + 1], idx[i + 1, j], idx[i + 1, j + 1]
            if min(a, b, c, d) >= 0:
                f += [(a, b, d), (a, d, c)]
    return trimesh.Trimesh(v, np.array(f), process=False), g


def _tooth(center, g, rng) -> trimesh.Trimesh:
    s = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    s.apply_scale([rng.uniform(3.0, 4.2), rng.uniform(3.0, 4.2), rng.uniform(3.5, 5.0)])
    s.apply_translation([center[0], center[1], g(center[0], center[1]) + 1.0])
    return s


def _with_body(entry) -> trimesh.Trimesh:
    """Muitas bibliotecas só modelam o topo do scanbody (a malha começa mm acima da plataforma). A peça de verdade
    continua até a plataforma: completa com um corpo cilíndrico do raio da borda de baixo."""
    m = entry.mesh
    v = np.asarray(m.vertices)
    z0 = float(v[:, 2].min())
    if z0 <= entry.platform_z + 0.3:
        return m
    ring = v[v[:, 2] < z0 + 0.3]
    r = float(np.median(np.linalg.norm(ring[:, :2], axis=1)))
    h = z0 - entry.platform_z + 0.05
    cyl = trimesh.creation.cylinder(radius=r, height=h, sections=72)
    cyl.apply_translation([0, 0, entry.platform_z + h / 2])
    # só a parede (as tampas ficariam escondidas de qualquer jeito)
    n = np.asarray(cyl.face_normals)
    cyl.update_faces(np.abs(n[:, 2]) < 0.5)
    return trimesh.util.concatenate([m, cyl])


def _place(entry, pose, g) -> trimesh.Trimesh:
    """O scanbody na pose; os triângulos abaixo da gengiva somem (enterrados)."""
    m = _with_body(entry).copy()
    m.apply_transform(pose)
    v = np.asarray(m.vertices)
    below = v[:, 2] < g(v[:, 0], v[:, 1]) - 0.05
    keep = ~below[m.faces].all(1)
    return trimesh.Trimesh(v, np.asarray(m.faces)[keep], process=False)


def make_arch(entries, rng, n_sb: int):
    ridge, g = _ridge(rng)
    angs = np.linspace(-150, -30, 13)  # vagas ao longo do arco (a cada ~4,2 mm)
    spots = [(24.0 * np.cos(np.radians(a)), 24.0 * np.sin(np.radians(a)) - 8.0) for a in angs]
    rng.shuffle(spots)
    # implantes a pelo menos 7 mm de centro a centro (na boca, menos que isso os scanbodies se encostam)
    sb_spots = []
    for sp in spots:
        if len(sb_spots) < n_sb and all(np.hypot(sp[0] - q[0], sp[1] - q[1]) >= 7.0 for q in sb_spots):
            sb_spots.append(sp)
    spots = sb_spots + [sp for sp in spots if sp not in sb_spots]
    parts, truth = [ridge], []
    for (x, y) in spots[:n_sb]:
        e = entries[rng.integers(len(entries))]
        tilt = np.radians(rng.choice([0, 0, 8, 15, 25]) * rng.uniform(0.8, 1.0))
        az = rng.uniform(0, 2 * np.pi)
        axis = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
        rot = Rotation.align_vectors([axis], [[0, 0, 1]])[0] * Rotation.from_rotvec([0, 0, rng.uniform(0, 2 * np.pi)])
        pose = np.eye(4)
        pose[:3, :3] = rot.as_matrix()
        plat = np.array([x, y, g(x, y) - rng.uniform(1.0, 3.0)])  # plataforma 1–3 mm abaixo da gengiva
        pose[:3, 3] = plat - pose[:3, :3] @ np.array([0, 0, e.platform_z])
        parts.append(_place(e, pose, g))
        truth.append((e, pose))
    for (x, y) in spots[n_sb:n_sb + 3]:
        parts.append(_tooth((x, y), g, rng))
    scan = trimesh.util.concatenate(parts)
    v = np.asarray(scan.vertices) + rng.normal(0, NOISE, (len(scan.vertices), 3))
    return trimesh.Trimesh(v, scan.faces, process=False), truth


def _plat(entry, m):
    return m[:3, :3] @ np.array([0, 0, entry.platform_z]) + m[:3, 3]


def _top(entry, m):
    return m[:3, :3] @ np.array([0, 0, float(entry.mesh.vertices[:, 2].max())]) + m[:3, 3]


def _visible_same(e, pose, f, scan_tree) -> bool:
    """A parte da peça verdadeira que aparece no escaneamento coincide com a peça achada (na pose achada)? Então
    a diferença entre as duas está só sob a gengiva: o escaneamento não tem como separá-las."""
    from scipy.spatial import cKDTree
    tp = e.samples()[0] @ pose[:3, :3].T + pose[:3, 3]
    tp = tp[scan_tree.query(tp)[0] < 0.06]  # só o que foi escaneado
    if len(tp) < 50:
        return False
    fv = np.asarray(f.entry.mesh.vertices)
    m = trimesh.Trimesh(fv @ f.matrix[:3, :3].T + f.matrix[:3, 3], f.entry.mesh.faces, process=False)
    d = np.abs(trimesh.proximity.ProximityQuery(m).signed_distance(tp))
    return float(np.percentile(d, 95)) < 0.06


def score_arch(found, truth, scan=None):
    from scipy.spatial import cKDTree as _KD
    scan_tree = _KD(np.asarray(scan.vertices)) if scan is not None else None
    rows = []
    # cada achado vale para um scanbody só (o mais perto, pela ponta: a plataforma fica sob a gengiva e muda com o
    # comprimento da variante); pares mais perto primeiro
    pairs = sorted((float(np.linalg.norm(_top(f.entry, f.matrix) - _top(e, pose))), i, j)
                   for i, (e, pose) in enumerate(truth) for j, f in enumerate(found))
    match, used = {}, set()
    for d, i, j in pairs:
        if d < 3.0 and i not in match and j not in used:
            match[i] = j
            used.add(j)
    for i, (e, pose) in enumerate(truth):
        p_true = _plat(e, pose)
        best = found[match[i]] if i in match else None
        bd = 0.0
        if best is not None:
            bd = np.linalg.norm(_plat(best.entry, best.matrix) - p_true)
        row = {"model": f"{e.manufacturer} {e.name}", "path": str(e.path)}
        if best is None:
            row.update(found=False)
            rows.append(row)
            continue
        same = str(best.entry.path) == str(e.path)
        equiv = same or any(str(x.path) == str(e.path) for x in (best.equivalents or []))
        ang = np.degrees(np.arccos(np.clip(best.matrix[:3, 2] @ pose[:3, 2], -1, 1)))
        # giro: pontos de indexação (chanfro/entalhe) da peça ACHADA, na pose achada, até a superfície da peça
        # verdadeira na pose verdadeira. Vale também quando o modelo achado é outro de formato idêntico.
        from scipy.spatial import cKDTree
        fe = detect._feature_points(best.entry)
        fp = fe if fe is not None and len(fe) else best.entry.samples()[0][::20]
        vis = fp[:, 2] > best.entry.mesh.vertices[:, 2].max() - 5.0  # só a parte à vista (os 5 mm de cima)
        fp = fp[vis] if vis.sum() > 10 else fp
        a = fp @ best.matrix[:3, :3].T + best.matrix[:3, 3]
        tp = e.samples()[0]
        tree = cKDTree(tp @ pose[:3, :3].T + pose[:3, 3])
        idx_err = float(np.mean(tree.query(a)[0]))
        row.update(found=True, exact=same, equivalent=equiv, chosen=f"{best.entry.manufacturer} {best.entry.name}",
                   pos_mm=float(bd), axis_deg=float(ang), index_mm=idx_err,
                   rms=float(best.fit.rms), uncertain=bool(getattr(best, "uncertain", False)),
                   hidden_only=bool(scan_tree is not None and not same and _visible_same(e, pose, best, scan_tree)))
        rows.append(row)
    return rows


def summarize(rows) -> str:
    n = len(rows)
    fnd = [r for r in rows if r.get("found")]
    ex = sum(r["exact"] for r in fnd)
    eq = sum(r["equivalent"] for r in fnd)
    hidden = [r for r in fnd if r.get("hidden_only") and (not r["equivalent"] or r["pos_mm"] > 0.15)]
    wrong = [r for r in fnd if not r["equivalent"] and r not in hidden]
    spin_bad = [r for r in fnd if r["equivalent"] and r["index_mm"] > 0.15]
    pos_bad = [r for r in fnd if r["equivalent"] and r["pos_mm"] > 0.15 and r not in hidden]
    unc = [r for r in fnd if r.get("uncertain")]
    lines = [
        f"scanbodies colocados: {n}",
        f"achados:              {len(fnd)} ({100 * len(fnd) / max(n, 1):.0f}%)",
        f"modelo exato:         {ex} ({100 * ex / max(n, 1):.0f}%)",
        f"exato ou idêntico:    {eq} ({100 * eq / max(n, 1):.0f}%)",
        f"modelo errado:        {len(wrong)}",
        f"giro errado (>0,15 mm nos pontos de indexação, modelo certo): {len(spin_bad)}",
        f"posição errada (>0,15 mm na plataforma, modelo certo):        {len(pos_bad)}",
        f"variante só difere sob a gengiva (impossível pelo escaneamento): {len(hidden)}, "
        f"marcados 'confira': {sum(1 for r in hidden if r.get('uncertain'))}",
    ]
    if fnd:
        lines.append(f"erro mediano: posição {np.median([r['pos_mm'] for r in fnd]):.3f} mm · eixo "
                     f"{np.median([r['axis_deg'] for r in fnd]):.2f}° · indexação {np.median([r['index_mm'] for r in fnd]):.3f} mm")
    bad = wrong + spin_bad + pos_bad
    if bad:
        flagged = sum(1 for r in bad if r.get("uncertain"))
        lines.append(f"dos {len(bad)} com problema, {flagged} foram marcados como 'confira este'")
    if unc:
        lines.append(f"marcados como incertos: {len(unc)} (dos quais {sum(1 for r in unc if r in bad)} tinham problema de verdade)")
    for r in wrong[:15]:
        lines.append(f"  ERRADO  {r['model']}  →  {r['chosen']}  (rms {r['rms']:.3f})")
    for r in [r for r in rows if not r.get("found")][:10]:
        lines.append(f"  NÃO ACHOU  {r['model']}")
    for r in pos_bad[:10]:
        lines.append(f"  POSIÇÃO  {r['model']}  →  {r['chosen']}  ({r['pos_mm']:.2f} mm)")
    for r in hidden[:10]:
        lines.append(f"  SOB A GENGIVA  {r['model']}  →  {r['chosen']}  ({r['pos_mm']:.2f} mm)")
    for r in spin_bad[:10]:
        lines.append(f"  GIRO  {r['model']}  ({r['index_mm']:.2f} mm)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arches", type=int, default=20)
    ap.add_argument("--per", type=int, default=3, help="scanbodies por arcada")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--library", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--arch-dir", default=None,
                    help="pasta das arcadas: grava na primeira vez e reusa depois (compara versões nas mesmas arcadas)")
    a = ap.parse_args()
    root = Path(a.library) if a.library else default_root()
    # só scanbodies de verdade (capas de cicatrização e pilares baixos não são marcadores de escaneamento)
    entries = [e for e in detect._unique(usable(scan_library(root))[0]) if e.height >= 4.0 and e.radius <= 3.6]
    all_entries = usable(scan_library(root))[0]
    rng = np.random.default_rng(a.seed)
    rows, t0 = [], time.time()
    by_path = {str(e.path): e for e in all_entries}
    for k in range(a.arches):
        f = Path(a.arch_dir) / f"arcada_{a.seed}_{k}.npz" if a.arch_dir else None
        if f is not None and f.exists():
            z = np.load(f, allow_pickle=False)
            scan = trimesh.Trimesh(z["v"], z["f"], process=False)
            truth = [(by_path[str(pth)], pose) for pth, pose in zip(z["paths"], z["poses"])]
        else:
            scan, truth = make_arch(entries, rng, a.per)
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(f, v=np.asarray(scan.vertices), f=np.asarray(scan.faces),
                                    paths=np.array([str(e.path) for e, _ in truth]),
                                    poses=np.array([p for _, p in truth]))
        t = time.time()
        found = detect.identify(scan, all_entries)
        r = score_arch(found, truth, scan)
        for x in r:
            x["arch"] = k
        rows += r
        ok = sum(1 for x in r if x.get("equivalent"))
        print(f"arcada {k + 1}/{a.arches}: {ok}/{len(r)} certos, {time.time() - t:.0f} s", flush=True)
    text = summarize(rows)
    print("\n" + text + f"\n\ntempo total {time.time() - t0:.0f} s")
    if a.out:
        Path(a.out).write_text(json.dumps({"rows": rows, "summary": text}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

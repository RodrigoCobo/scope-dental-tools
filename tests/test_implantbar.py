"""Barra sobre implantes: canais, margem automática, separação sem retenção, espaço de cimento e parede mínima."""

import numpy as np
import pytest
import trimesh

from scope import implantbar


def _prosthesis():
    """Peça curva de 36 × 11 × 12 mm com dois canais de parafuso (conexão larga embaixo), um deles inclinado 12°."""
    import manifold3d as mf
    body = mf.Manifold.sphere(1.0, 96).scale([19, 6.5, 7]) ^ mf.Manifold.cube([60, 60, 12], True)
    body = body ^ mf.Manifold.cube([60, 60, 20], True).translate([0, 0, 6])  # base plana em z = -4
    for x, tilt in ((-9, 0), (8, 12)):
        hole = mf.Manifold.cylinder(30, 1.1, 1.1, 48, True) + mf.Manifold.cylinder(4, 2.0, 1.1, 48).translate([0, 0, -4])
        body = body - hole.rotate([0, tilt, 0]).translate([x, 0, 0])
    r = body.to_mesh64()
    return trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts))


@pytest.fixture(scope="module")
def case():
    m = implantbar.prepare(_prosthesis())
    axis = implantbar.find_axis(m)
    imps = implantbar.find_implants(m, axis)
    ins = implantbar.mean_axis(imps, axis)
    margin = implantbar.auto_margin(m, ins, imps)
    return m, axis, imps, ins, margin, implantbar.separate(m, ins, imps, margin)


def test_finds_the_implants_and_the_occlusal_side(case):
    _m, axis, imps, _ins, _mg, _r = case
    assert axis @ [0, 0, 1] > 0.99
    assert len(imps) == 2
    a, b = sorted(imps, key=lambda i: i.base[0])
    assert abs(a.base[0] + 9) < 0.3 and a.axis[2] > 0.998
    assert abs(np.degrees(np.arccos(b.axis[2])) - 12) < 3
    assert min(a.base_radius, b.base_radius) > 2.0  # cobre a conexão


def test_works_in_any_orientation():
    T = trimesh.transformations.random_rotation_matrix(np.array([0.3, 0.7, 0.2]))
    m = _prosthesis(); m.apply_transform(T)
    m = implantbar.prepare(m)
    axis = implantbar.find_axis(m)
    assert axis @ T[:3, 2] > 0.97
    assert len(implantbar.find_implants(m, axis)) == 2


def test_the_parts_come_apart_without_undercuts(case):
    m, _a, _i, ins, _mg, r = case
    assert r.bar.is_watertight and r.top.is_watertight
    assert r.bar_parts == r.top_parts == 1
    assert r.bar.volume > 100 and r.bar.volume + r.top.volume < m.volume
    bar, top = implantbar._solid(r.bar), implantbar._solid(r.top)
    for k in (0.0, 0.3, 1.5, 4.0, 8.0):
        assert (bar.translate(list(-ins * k)) ^ top).volume() < 0.01


def test_cement_gap_and_minimum_wall(case):
    m, _a, imps, ins, _mg, r = case
    st = implantbar.Settings()
    assert r.thickness > st.min_thickness - 0.1
    # o topo da barra até a supraestrutura: o espaço pedido
    n = r.bar.face_normals @ ins
    c = r.bar.triangles_center
    far = np.all([np.linalg.norm(np.cross(c - i.base, i.axis), axis=1) > 3.5 for i in imps], axis=0)
    up = implantbar._sample(r.cache.up, c @ r.cache.R.T, *r.cache.grid)
    top = far & (r.bar.area_faces > 1e-3)
    for on, want in ((top & (n > 0.95) & (up > 2), st.cement), (top & (n > 0.5) & (up < 0.4) & (up > 0.1), st.margin_cement)):
        pts = c[on]
        pts = pts[np.random.default_rng(0).permutation(len(pts))[:400]]
        assert len(pts) > 50
        assert abs(np.median(trimesh.proximity.closest_point(r.top, pts)[1]) - want) < 0.025  # no corpo e na borda


def test_the_connection_stays_untouched(case):
    m, _a, imps, _ins, _mg, r = case
    for i in imps:  # todo vértice original dentro da conexão continua na barra
        q = m.vertices - i.base
        s = q @ i.axis
        d = np.linalg.norm(q - s[:, None] * i.axis, axis=1)
        v = m.vertices[(d < i.base_radius - 0.3) & (s < 2.5)]
        assert len(v) and trimesh.proximity.closest_point(r.bar, v)[1].max() < 1e-3


def test_grooves_take_material_only_from_the_bar(case):
    m, _a, imps, ins, mg, r = case
    g = implantbar.separate(m, ins, imps, mg, implantbar.Settings(grooves=True))
    assert g.bar.volume < r.bar.volume - 1
    assert abs(g.top.volume - r.top.volume) < 1


def test_clear_errors(case):
    m, _a, imps, ins, mg, _r = case
    with pytest.raises(implantbar.BarError) as e:
        implantbar.separate(m, ins, imps, mg[:2])
    assert e.value.key == "implantbar.err.margin"
    with pytest.raises(implantbar.BarError) as e:
        implantbar.separate(m, ins, imps, mg[[0, 7, 2, 9, 4]])
    assert e.value.key in ("implantbar.err.cross", "implantbar.err.margin")


def test_sculpted_bar_still_comes_apart(case):
    """Um calombo no lado da barra faria retenção: o corte preenche embaixo dele."""
    m, _a, imps, ins, mg, r = case
    b = implantbar.Brush(r.design)
    side = np.argmin(np.linalg.norm(b.V - [0, -4, -1.5], axis=1))
    face = int(np.nonzero((b.F == side).any(1))[0][0])
    idx, w = b.region(face, b.V[side], 2.0)
    for _ in range(6):
        b.push(idx, w, 0.1)
    out = implantbar.separate(m, ins, imps, mg, shape=b.mesh())
    assert out.bar.volume > r.bar.volume + 0.5
    bar, top = implantbar._solid(out.bar), implantbar._solid(out.top)
    for k in (0.0, 0.3, 1.5, 4.0):
        assert (bar.translate(list(-ins * k)) ^ top).volume() < 0.01


def test_the_insertion_axis_can_be_tilted(case):
    m, _a, imps, ins, _mg, _r = case
    ax = implantbar.unit(ins + [0, 0.17, 0])
    out = implantbar.separate(m, ax, imps, implantbar.auto_margin(m, ax, imps))
    bar, top = implantbar._solid(out.bar), implantbar._solid(out.top)
    for k in (0.3, 1.5, 4.0):
        assert (bar.translate(list(-ax * k)) ^ top).volume() < 0.01


def test_offset_moves_the_surface_by_the_given_amount(case):
    d = case[5].design
    for v in (0.3, -0.3):
        o = implantbar.offset(d, v)
        assert o.is_watertight
        gap = trimesh.proximity.closest_point(d, o.triangles_center[::50])[1]
        assert abs(np.median(gap) - abs(v)) < 0.04


def test_thicken_fixes_thin_walls_and_keeps_the_connections(case):
    m, _a, imps, ins, mg, r = case
    grown = implantbar.offset(r.design, 1.2)  # barra perto demais da face de fora
    walls = implantbar.Walls(m, ins, imps, grown, mg)
    every = np.arange(len(m.vertices))
    before = walls.lack_outside(m.vertices, every, 0.8).max()
    new, mm = implantbar.thicken(m, ins, imps, grown, mg, 0.8)
    assert before > 0.2 and 0.1 < mm <= 2 and new.is_watertight and new.volume > m.volume
    after = implantbar.Walls(new, ins, imps, grown, mg)
    lack = after.lack_outside(new.vertices, np.arange(len(new.vertices)), 0.8)
    full = after.rise(new.vertices) > 1.2  # abaixo disso a parede afina até zero na margem
    assert lack[full].max() < 0.1 and lack.max() < 0.2
    keep = m.vertices[implantbar.locked(m, ins, imps)]
    assert len(keep) and trimesh.proximity.closest_point(new, keep)[1].max() < 0.01


def test_edge_profile_and_top_width(case):
    """Borda fina e parede inclinada: a barra é larga na margem e estreita em cima."""
    m, _a, imps, ins, mg, _r = case
    wide = implantbar.design(m, ins, imps, mg, implantbar.Settings(taper=2, edge_width=0))
    slim = implantbar.design(m, ins, imps, mg, implantbar.Settings(taper=20, edge_width=0.8, edge_height=0.2))
    def width(d, z):
        p = d.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1]).vertices
        return np.ptp(p[np.abs(p[:, 0]) < 0.5, 1])
    assert abs(width(wide, -3.9) - width(slim, -3.9)) < 0.9  # junto da margem quase a mesma: a borda sobe em rampa
    assert width(slim, -1.0) < width(wide, -1.0) - 2.5


def test_grooves_and_cement_can_be_redone_at_the_end(case):
    m, _a, _i, _ins, _mg, r = case
    g = implantbar.refinish(r, implantbar.Settings(grooves=True, groove_depth=0.3))
    assert g.bar.volume < r.bar.volume - 0.5 and abs(g.top.volume - r.top.volume) < 1e-6
    assert g.retention < 0.01 and r.retention < 0.01
    # lisas: o STL segue o perfil da ranhura que a tela mostra, e continua uma peça fechada
    assert g.bar.is_watertight and g.bar.body_count == 1 and implantbar._solid(g.bar).volume() > 0
    shown = implantbar.Retention(r, implantbar.Settings(grooves=True, groove_depth=0.3)).bar(implantbar.Settings(grooves=True, groove_depth=0.3))
    d = trimesh.proximity.closest_point(g.bar, np.asarray(shown.points)[shown.point_data["deep"] > 0.1][::40])[1]
    assert len(d) > 50 and np.percentile(d, 95) < 0.02


def test_local_height(case):
    m, _a, imps, ins, mg, r = case
    pts = implantbar.Studio(m, ins, imps, mg, 0.3).stations()
    k = max(range(len(pts)), key=lambda j: min(np.linalg.norm((pts[j] - i.base)[:2]) for i in imps))
    end = pts[k]
    d = implantbar.design(m, ins, imps, mg, implantbar.Settings(heights=tuple((p, -2.0 if j == k else 0.0) for j, p in enumerate(pts))))
    near = lambda q: q.vertices[np.linalg.norm(q.vertices[:, :2] - end[:2], axis=1) < 0.7][:, 2].max()  # noqa: E731
    assert near(d) < near(r.design) - 1.0


def test_bar_keeps_its_own_minimum_thickness(case):
    """Bem inclinada e com ranhura funda, a barra não fica mais fina que o mínimo pedido, e ele muda o desenho."""
    m, _a, imps, ins, mg, _r = case
    st = implantbar.Settings(taper=30, grooves=True, groove_depth=0.5)
    r = implantbar.separate(m, ins, imps, mg, st)
    assert r.bar_thickness > st.bar_thickness - 0.1 and "implantbar.warn.thin_bar" not in r.warnings
    thick = implantbar.design(m, ins, imps, mg, implantbar.Settings(taper=30, bar_thickness=2.0))
    assert thick.volume > r.design.volume * 1.03


def test_thin_edge_is_allowed_with_a_milling_warning(case):
    m, _a, imps, ins, mg, r = case
    assert "implantbar.warn.mill" not in r.warnings
    assert "implantbar.warn.mill" in implantbar.separate(m, ins, imps, mg, implantbar.Settings(edge_height=0.15)).warnings


def test_parts_stay_closed_in_the_stl(case):
    import io
    for part in (case[-1].bar, case[-1].top):
        assert trimesh.load(io.BytesIO(part.export(file_type="stl")), file_type="stl").is_watertight


def test_construction_info_round_trip(case, tmp_path):
    """O arquivo gerado descreve os STL gravados e devolve os mesmos implantes; o de outra peça não serve."""
    from scope import construction
    from scope.meshes import save_mesh
    m, _a, imps, ins, _mg, r = case
    bar, top, out = tmp_path / "b.stl", tmp_path / "t.stl", tmp_path / "b.constructionInfo"
    save_mesh(r.bar, bar); save_mesh(r.top, top)
    imps = [implantbar.Implant(i.base, i.axis, i.base_radius, i.top_radius, i.height, tooth=n) for i, n in zip(imps, (36, 46))]
    construction.write(out, [("Bar", "Bar", bar, r.bar), ("MergedWaxup", "Top", top, r.top)], imps, ins)
    info = construction.read(out)
    assert [i.tooth for i in info.implants] == [36, 46]
    for a, b in zip(info.implants, imps):
        assert np.allclose(a.base, b.base) and np.allclose(a.axis, b.axis)
    assert construction.belongs(info, bar) and construction.belongs(info, top) and construction.fits(info, m)
    assert construction.beside(bar).path == str(out)
    far = m.copy(); far.apply_translation([200, 0, 0])
    assert not construction.fits(info, far)
    (tmp_path / "ruim.constructionInfo").write_text("<a>")
    with pytest.raises(implantbar.BarError):
        construction.read(tmp_path / "ruim.constructionInfo")


@pytest.fixture(scope="module")
def teeth():
    """Ponte sintética sobre três dentes, em arco, como o CAD salva: a face de fora e cada interior em cascas soltas."""
    import trimesh
    from scope import implantbar
    c = np.array([[-14.0, 0, 0], [0, 8.0, 0], [14.0, 0, 0]])
    bar = [trimesh.creation.capsule(6, 5.5) for _ in range(9)]
    t = np.linspace(-14, 14, 9)
    for b, x in zip(bar, t):
        b.apply_translation([x, 8 * (1 - (x / 14) ** 2), 1])
    m = trimesh.boolean.union(bar, engine="manifold")
    m = trimesh.boolean.intersection([m, trimesh.creation.box(bounds=[[-40, -40, -1], [40, 40, 9]])], engine="manifold")
    pits = []
    for p in c:
        k = trimesh.creation.cone(3.6, 14, sections=48)
        k = trimesh.boolean.intersection([k, trimesh.creation.box(bounds=[[-9, -9, -1], [9, 9, 5]])], engine="manifold")
        k.apply_translation(p + [0, 0, -1.5])
        pits.append(k)
    m = trimesh.boolean.difference([m, *pits], engine="manifold")
    r = implantbar._solid(m).refine_to_length(0.6).to_mesh64()
    m = trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts))
    q = m.triangles_center
    inner = (np.linalg.norm(q[:, None, :2] - c[None, :, :2], axis=2).min(1) < 3.7) & (q[:, 2] > -0.99) & (q[:, 2] < 4)
    a, b = m.submesh([~inner], append=True), m.submesh([inner], append=True)
    b.apply_translation([0.01, 0, 0])  # as cascas não dividem vértices
    return trimesh.util.concatenate([a, b]), c


def test_bridge_on_teeth(teeth, tmp_path):
    from scope import construction, implantbar
    from scope.meshes import save_mesh
    raw, centers = teeth
    m = implantbar.prepare(raw)
    assert m.is_watertight and len(implantbar.finish_lines(m)) == 3
    axis = implantbar.find_axis(m)
    assert axis[2] > 0.95 and not implantbar.find_implants(m, axis)
    found = np.array(implantbar.abutments(m, axis))
    assert all(np.linalg.norm(found[:, :2] - c[:2], axis=1).min() < 0.6 for c in centers)
    ins = implantbar.tooth_axis(m, axis)
    assert ins[2] > 0.99
    margin = implantbar.auto_margin(m, ins, [])
    r = implantbar.separate(m, ins, [], margin, implantbar.Settings(height=3, voxel=0.25))
    assert r.bar_parts == r.top_parts == 1 and r.retention < 0.05
    assert r.bar.is_watertight and r.top.is_watertight
    assert r.coping > 0.35
    bar, out = tmp_path / "b.stl", tmp_path / "b.constructionInfo"
    save_mesh(r.bar, bar)
    construction.write(out, [("Bar", "Bar", bar, r.bar)], [], ins, preps=implantbar.finish_lines(m))
    info = construction.read(out)
    assert not info.implants and len(construction.pick(info, m).margins) == 3 and info.axis @ ins > 0.999
    assert "<IsScrewRetained>false" in out.read_text(encoding="utf-8")


def test_the_quick_drawing_is_the_same_bar(case):
    m, _a, imps, ins, mg, _r = case
    from scipy.spatial import cKDTree
    s = implantbar.Studio(m, ins, imps, mg, 0.3)
    st = implantbar.Settings(height=3.0)
    q, full = s.quick(st), s.shape(st)
    assert cKDTree(full.vertices).query(q["points"])[0].max() < 0.02
    n = trimesh.Trimesh(q["points"], q["faces"], process=False)
    assert n.volume > 0 and (n.face_normals * q["normals"][q["faces"][:, 0]]).sum(1).mean() > 0.8  # normais para fora
    assert np.isnan(q["body"]).all()  # ainda sem a prótese medida
    s.solid()
    assert np.nanmin(s.quick(st)["body"]) > 0.4
    coarse = s.coarser(0.5)
    coarse.solid()
    c = coarse.quick(st, 1.2)
    assert len(c["points"]) < len(q["points"]) / 2
    # distância à superfície, não aos vértices
    assert abs(trimesh.proximity.signed_distance(full, c["points"][::20])).mean() < 0.08


def test_a_flat_top_is_one_plane_through_its_points(case):
    m, _a, imps, ins, mg, _r = case
    s = implantbar.Studio(m, ins, imps, mg, 0.2)
    spots, more = s.level(s.stations(), [0.0] * len(s.stations()))
    assert len(spots) == 2 and np.allclose(more, 0)  # barra reta: as duas pontas
    R = implantbar.frame(ins)

    def top(lift):
        d = s.shape(implantbar.Settings(height=3.0, flat=True, respect=False, heights=tuple(zip(spots, lift))))
        v, n = d.vertices @ R.T, d.vertex_normals @ R.T
        far = np.all([np.linalg.norm(v[:, :2] - (R @ i.base)[:2], axis=1) > 4.5 for i in imps], axis=0)
        v = v[(n[:, 2] > 0.95) & far]
        A = np.column_stack([v[:, :2], np.ones(len(v))])
        k = np.linalg.lstsq(A, v[:, 2], rcond=None)[0]
        assert len(v) > 100 and np.percentile(np.abs(A @ k - v[:, 2]), 95) < 0.05  # menos o canto redondo
        return [float(np.array([*(R @ p)[:2], 1.0]) @ k - (R @ p)[2]) for p in spots]
    assert np.allclose(top([0.0, 0.0]), [3.0, 3.0], atol=0.06)
    assert np.allclose(top([1.0, 0.0]), [4.0, 3.0], atol=0.06)  # um lado sobe: o plano inclina


def test_dots_are_round_dimples_only_in_the_wall_of_the_bar(case):
    m, _a, imps, ins, mg, r = case
    st = implantbar.Settings(dots=True, groove_depth=0.2, groove_step=1.4, dot_size=0.8)
    mark = implantbar.Retention(r, st)
    p, n, deep = mark.dots(st)
    assert len(p) > 20 and deep.max() <= 0.2 + 1e-6
    from scipy.spatial import cKDTree
    assert cKDTree(p).query(p, k=2)[0][:, 1].min() > 0.9  # nenhuma em cima da outra
    d = implantbar.refinish(r, st)
    assert d.bar.is_watertight and d.bar_parts == 1 and d.retention < 0.05
    cap = np.pi * deep * (3 * 0.4 ** 2 + deep ** 2) / 6
    assert abs((r.bar.volume - d.bar.volume) / cap.sum() - 1) < 0.2
    assert abs(d.top.volume - r.top.volume) < 0.01  # a supraestrutura não muda
    # na tela, parado o controle: uma malha só, soldada
    w = mark.solid(st).extract_surface(algorithm="dataset_surface").clean(tolerance=0, absolute=True)
    assert w.n_open_edges == 0 and w.is_manifold
    # a prévia mostra as mesmas covinhas
    show = np.asarray(mark.bar(st).points)
    bottom = (p - n * deep[:, None]) @ implantbar.frame(ins)
    assert cKDTree(show).query(bottom)[0].max() < 0.03
    # nas ranhuras a luz acompanha o relevo
    flat, wavy = (mark.bar(implantbar.Settings(grooves=g, groove_depth=0.2)) for g in (False, True))
    near = cKDTree(np.asarray(flat.points)).query(np.asarray(wavy.points))[1]
    assert ((np.asarray(flat.point_data["Normals"])[near] * np.asarray(wavy.point_data["Normals"])).sum(1) < 0.95).sum() > 500


def test_the_edge_is_smooth_and_follows_the_margin_line(case):
    m, _a, imps, ins, mg, r = case
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree
    R = implantbar.frame(ins)
    line = implantbar.closed_curve(mg, 0.1) @ R.T
    tree = cKDTree(line[:, :2])
    # o fio da borda: o ponto mais alto da parede reta em cada trecho da linha
    e = r.bar.vertices @ R.T
    e = e[r.bar.edges_unique]
    t = np.linspace(0, 1, 12)[:, None, None]
    p = (e[None, :, 0] * (1 - t) + e[None, :, 1] * t).reshape(-1, 3)
    d, i = tree.query(p[:, :2])
    ok = d < 0.055
    far = np.all([np.linalg.norm(line[:, :2] - (R @ q.base)[:2], axis=1) > q.base_radius + 1 for q in imps], axis=0)
    # numa ponta mais estreita que o corpo mínimo com as duas bordas, o corpo vai até a margem
    wide = implantbar._sample(r.cache.half()[:, :, None], np.column_stack([line[:, :2], np.full(len(line), r.cache.zs[0])]), *r.cache.grid)
    far &= wide > 0.8
    assert far.mean() > 0.6
    high = np.full(len(line), -np.inf)
    np.maximum.at(high, i[ok], p[ok, 2])
    high = high - line[:, 2]
    assert np.isfinite(high).all()  # contorno inteiro na linha, sem falha
    st = implantbar.Settings()
    assert np.median(high[far]) < 0.22 < st.edge_height  # morre na gengiva, sem degrau
    rough = high - gaussian_filter1d(high, 5, mode="wrap")
    assert np.percentile(np.abs(rough[far]), 95) < 0.04  # sem serrilhado


@pytest.mark.parametrize("tilt", [(0, 15), (-20, 0)])
def test_screw_channels_stay_open_when_the_anatomy_is_thickened(case, tilt):
    m, _a, imps, ins, mg, _r = case
    R = implantbar.frame(ins)
    d = implantbar.unit(ins + R[0] * np.tan(np.radians(tilt[0])) + R[1] * np.tan(np.radians(tilt[1])))
    shape = implantbar.design(m, d, imps, mg, implantbar.Settings(height=5.0, voxel=0.25))
    new, mm = implantbar.thicken(m, d, imps, shape, mg, 2.0)
    assert mm > 0.3
    for q in imps:
        o = q.base - q.axis * 5
        u = implantbar.frame(q.axis)
        at = np.array([o + u[0] * a + u[1] * b for a in (-0.4, 0, 0.4) for b in (-0.4, 0, 0.4)])
        ray = np.repeat(q.axis[None], len(at), 0)
        assert (new.ray.intersects_any(at, ray) <= m.ray.intersects_any(at, ray)).all()

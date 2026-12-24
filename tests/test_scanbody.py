"""Troca de scanbody: biblioteca, identificação automática, mapa de calor e substituição pela plataforma."""

import json
from pathlib import Path
from types import SimpleNamespace

import manifold3d as mf
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from scope.scanbody.detect import identify
from scope.scanbody.library import compatible, infer_group, scan_library, usable
from scope.scanbody.swap import (SaveCheckError, apply_swaps, check_swap, export_result, kept_faces, make_swap, new_pose,
                                 verify_export)


def _tri(man) -> trimesh.Trimesh:
    m = man.to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3].astype(float),
                           np.asarray(m.tri_verts).astype(np.int64), process=False)


def _body(radius, height, flat=1.0, z0=0.0) -> trimesh.Trimesh:
    """Cilindro com uma face plana de indexação, a plataforma em z=z0 (na malha)."""
    cyl = mf.Manifold.cylinder(height, radius, radius, 64).translate((0, 0, z0))
    cut = mf.Manifold.cube((3, 8, height)).translate((radius - flat, -4, z0 + 1.0))
    return _tri(cyl - cut)


def _write_libs(root):
    for name, (r, h) in {"Neodent/Multi-Unit/mu_reto": (2.2, 8.0), "Neodent/Multi-Unit/mu_largo": (2.9, 8.0),
                         "FGM/Mini Pilar/fgm_mini": (2.4, 7.0), "Neodent/Cone Morse/cm_scan": (2.6, 9.0)}.items():
        f = root / (name + ".stl")
        f.parent.mkdir(parents=True, exist_ok=True)
        _body(r, h).export(f)
    (root / "FGM" / "scanbodies.json").write_text(json.dumps(
        {"fabricante": "FGM", "tipo": "multi-unit", "itens": {"fgm_mini.stl": {"nome": "Mini pilar", "plataforma_z": 0.0}}}))


def _arch_with(body: trimesh.Trimesh, pose: np.ndarray) -> trimesh.Trimesh:
    """Rebordo de gengiva (z ≤ 0), um bloco largo de "dente" e o scanbody emergindo da gengiva."""
    gum = mf.Manifold.cube((44, 20, 8)).translate((-22, -10, -8))
    tooth = mf.Manifold.cube((9, 9, 6)).translate((10, -4, -1))
    b = mf.Manifold(mf.Mesh(np.asarray(body.vertices, np.float32) @ pose[:3, :3].T.astype(np.float32)
                            + pose[:3, 3].astype(np.float32), np.asarray(body.faces, np.uint32)))
    scan = _tri(gum + tooth + b)
    v, f = trimesh.remesh.subdivide_to_size(scan.vertices, scan.faces, max_edge=0.25)  # densidade de escaneamento
    return trimesh.Trimesh(v, f, process=False)


@pytest.fixture(scope="module")
def libs(tmp_path_factory):
    root = tmp_path_factory.mktemp("lib")
    _write_libs(root)
    entries, warns = usable(scan_library(root))
    assert not warns
    return entries


def test_library_inference(libs):
    by = {e.key: e for e in libs}
    assert by["Neodent/Multi-Unit/mu_reto.stl"].group == "multi-unit"
    assert by["Neodent/Cone Morse/cm_scan.stl"].group == "cone-morse"
    assert by["FGM/Mini Pilar/fgm_mini.stl"].group == "multi-unit" and by["FGM/Mini Pilar/fgm_mini.stl"].manufacturer == "FGM"
    assert infer_group("Neodent", "Mini-Pilar reto") == "multi-unit"
    assert infer_group("Straumann", "Bone Level") == ""


def test_compatible_only_same_family(libs):
    mu = next(e for e in libs if e.key.endswith("mu_reto.stl"))
    keys = {e.key for e in compatible(mu, libs)}
    assert keys == {"Neodent/Multi-Unit/mu_largo.stl", "FGM/Mini Pilar/fgm_mini.stl"}


def test_new_pose_keeps_platform_with_offsets(libs):
    old = libs[0]
    new = libs[1]
    old.platform_z, new.platform_z = 0.0, 1.5
    new.spin_deg = 30.0
    try:
        m_old = np.eye(4)
        m_old[:3, :3] = Rotation.from_euler("xyz", [8, -5, 40], degrees=True).as_matrix()
        m_old[:3, 3] = [3, 4, -2]
        m_new = new_pose(old, m_old, new)
        # o ponto da plataforma (z = platform_z na malha) tem de cair no mesmo lugar nos dois
        p_old = m_old @ np.array([0, 0, old.platform_z, 1.0])
        p_new = m_new @ np.array([0, 0, new.platform_z, 1.0])
        assert np.allclose(p_old, p_new, atol=1e-9)
        # o eixo também; e o giro da indexação compensa a diferença entre os dois (30°)
        assert np.allclose(m_old[:3, 2], m_new[:3, 2], atol=1e-9)
    finally:
        old.platform_z = new.platform_z = 0.0
        new.spin_deg = 0.0


def test_identify_swap_and_heatmap(libs):
    target = next(e for e in libs if e.key.endswith("mu_reto.stl"))
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [5, -4, 25], degrees=True).as_matrix()
    pose[:3, 3] = [-8.0, 1.0, -2.0]  # base enterrada 2 mm na gengiva
    scan = _arch_with(target.mesh, pose)

    found = identify(scan, libs)
    assert len(found) == 1
    f = found[0]
    assert f.entry.key == target.key
    # pose recuperada: ponto da plataforma e eixo
    assert np.linalg.norm(f.matrix[:3, 3] - pose[:3, 3]) < 0.25
    assert np.degrees(np.arccos(np.clip(f.matrix[:3, 2] @ pose[:3, 2], -1, 1))) < 2.5
    st = f.stats()
    assert st["rms"] < 0.12 and st["dentro_100"] > 0.7
    assert np.isfinite(f.gum_height) and abs(f.gum_height - 2.0) < 0.6  # a gengiva está a ~2 mm da plataforma

    # troca por outro da mesma família, respeitando a plataforma
    new = next(e for e in libs if e.key.endswith("fgm_mini.stl"))
    sw = make_swap(scan, f, new)
    chk = check_swap(f, sw)
    assert chk.ok and chk.platform_shift < 1e-6 and abs(chk.height_delta - (-1.0)) < 1e-6
    assert sw.removed.sum() > 50
    out = apply_swaps(scan, [sw])
    # o scanbody antigo saiu: nenhum ponto do escaneamento restante fica no topo do antigo; o novo está no lugar
    top_old = f.matrix @ np.array([0, 0, target.height - 0.3, 1.0])
    v = np.asarray(out.vertices)
    near_old_tip = np.linalg.norm(v - top_old[:3], axis=1) < 0.2
    top_new = sw.matrix @ np.array([0, 0, new.height - 0.3, 1.0])
    assert near_old_tip.sum() == 0 or np.linalg.norm(top_new[:3] - top_old[:3]) < 0.2
    # o bloco do "dente" continua inteiro
    assert (np.linalg.norm(v[:, :2] - [14.5, 0.5], axis=1) < 4).sum() > 100


def test_nothing_found_without_matching_library(libs):
    target = next(e for e in libs if e.key.endswith("mu_reto.stl"))
    pose = np.eye(4)
    pose[:3, 3] = [-8.0, 1.0, -2.0]
    scan = _arch_with(_body(1.6, 8.5), pose)  # um scanbody que não está na biblioteca
    assert identify(scan, libs) == []
    assert identify(scan, []) == []


def test_exocad_library_reading(tmp_path):
    """config.xml do exocad: só os scanbodies ("marker") que ele declara; mesma conexão = mesma família."""
    def lib(name, supplier, info, entries, root_marker=None):
        d = tmp_path / name
        d.mkdir()
        body = "".join(
            f"<ImplantTypeConfig><MarkerFilename>{m}</MarkerFilename><DisplayInformation>{disp}</DisplayInformation>"
            + "".join(f"<ImplantConnection><ID>{i}</ID></ImplantConnection>" for i in ids)
            + f"<ReferenceHeightOffset>{h}</ReferenceHeightOffset><ReferenceRotationOffset>{r}</ReferenceRotationOffset>"
            "</ImplantTypeConfig>" for m, disp, ids, h, r in entries)
        root = f"<MarkerFilename>{root_marker}</MarkerFilename>" if root_marker else ""
        (d / "config.xml").write_text(
            f'<?xml version="1.0" encoding="utf-8"?><ImplantLibraryEntry><Supplier>{supplier}</Supplier>{root}'
            f"<DisplayInformation>{info}</DisplayInformation><TypeConfig>{body}</TypeConfig></ImplantLibraryEntry>",
            encoding="utf-8")
        for m in {e[0] for e in entries} | ({root_marker} if root_marker else set()):
            _body(2.4, 9.0).export(d / m)
        _body(3.0, 4.0).export(d / "BASE_DE_TI.stl")  # peça que não é scanbody: tem de ficar de fora
        return d

    lib("nd_mu", "Neodent®", "Neodent - Abutment Level",
        [("S_Mini41.stl", "Mini Abutment 4.1 IO (x)", ["ND_MU-MI_P41"], -0.1, 30),
         ("S_Mini41.stl", "Mini Abutment 4.1 Lab", ["ND_MU-MI_P41"], -0.1, 30),
         ("S_CM.stl", "CM Base", ["ND_CM_P35"], 0, 0)])
    lib("fgm_mini", "FGM", "FGM - MiniPilar Arcsys", [("a.stl", "Sobre componente", [], 0, 0)], root_marker="SCANBODY_M_PILAR.stl")
    lib("fgm_pilar", "FGM", "FGM - Pilar Arcsys", [("p.stl", "Sobre componente", [], 0, 0)])
    es = scan_library(tmp_path)
    names = sorted(e.name for e in es)
    assert "BASE_DE_TI" not in names
    assert names.count("S_Mini41") == 1  # variantes iguais viram uma só
    mini = next(e for e in es if e.name == "S_Mini41")
    assert mini.platform_z == -0.1 and mini.spin_deg == 30 and mini.group == "mini-pilar" and mini.manufacturer == "Neodent"
    fgm_mini = next(e for e in es if e.name == "a")
    assert fgm_mini.group == "mini-pilar"  # sem ID de conexão: pelo nome (mini pilar)
    assert next(e for e in es if e.name == "p").group != "mini-pilar"  # "FGM Pilar" não é "mini pilar"
    ok, _ = usable(es)
    assert {e.name for e in compatible(mini, ok)} == {"a"}


# ---------------------------------------------------------------- instalação de bibliotecas e idiomas

def _make_exocad(folder, marker="S_X.stl"):
    folder.mkdir(parents=True)
    (folder / "config.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?><ImplantLibraryEntry><Supplier>Acme</Supplier>'
        "<DisplayInformation>Acme - Mini Pilar</DisplayInformation><TypeConfig><ImplantTypeConfig>"
        f"<MarkerFilename>{marker}</MarkerFilename><DisplayInformation>x</DisplayInformation>"
        "</ImplantTypeConfig></TypeConfig></ImplantLibraryEntry>", encoding="utf-8")
    _body(2.4, 9.0).export(folder / marker)


def test_install_folder_zip_and_container(tmp_path):
    import zipfile

    from scope.scanbody.install import InstallError, install, installed_libraries, remove_library

    root = tmp_path / "root"
    _make_exocad(tmp_path / "src" / "Acme_Mini")
    res = install(tmp_path / "src" / "Acme_Mini", root)
    assert res.names == ["Acme_Mini"] and res.added == 1
    with pytest.raises(FileExistsError):  # já existe: pergunta antes de substituir
        install(tmp_path / "src" / "Acme_Mini", root)
    assert install(tmp_path / "src" / "Acme_Mini", root, replace_names={"Acme_Mini"}).names == ["Acme_Mini"]

    # pasta que contém várias bibliotecas (como a pasta `library`)
    _make_exocad(tmp_path / "pack" / "Lib_A")
    _make_exocad(tmp_path / "pack" / "Lib_B")
    assert sorted(install(tmp_path / "pack", root).names) == ["Lib_A", "Lib_B"]

    # ZIP
    zpath = tmp_path / "Zipped.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for f in (tmp_path / "pack" / "Lib_A").iterdir():
            z.write(f, f"Zipped/{f.name}")
    assert install(zpath, root).names == ["Zipped"]
    assert {n for n, _ in installed_libraries(root)} == {"Acme_Mini", "Lib_A", "Lib_B", "Zipped"}

    # nada de scanbody / arquivo inválido / caminho malicioso no zip
    (tmp_path / "empty").mkdir()
    with pytest.raises(InstallError):
        install(tmp_path / "empty", root)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../../evil.txt", "x")
    with pytest.raises(InstallError):
        install(bad, root)
    assert not (tmp_path.parent / "evil.txt").exists()
    remove_library(root, "Zipped")
    assert not (root / "Zipped").exists()


def test_install_rar_needs_a_tool_or_fails_cleanly(tmp_path):
    from scope.scanbody.install import InstallError, install

    fake = tmp_path / "x.rar"
    fake.write_bytes(b"not a rar")
    with pytest.raises(InstallError):  # sem programa ou com arquivo inválido: erro claro, nunca travar
        install(fake, tmp_path / "root")


def test_languages_are_complete_and_formatted():
    import re

    from scope import i18n, modules

    for m in modules._dev_modules().values():  # os textos dos módulos do projeto (troca, mordida) entram também
        modules.activate(m)
    base = i18n.STR["en"]
    assert len(i18n.LANGUAGES) >= 12 and set(i18n.STR) == set(i18n.LANGUAGES)
    for code, table in i18n.STR.items():
        missing = set(base) - set(table) if code != "en" else set()
        assert not missing, f"{code}: {sorted(missing)}"
        for k, v in table.items():
            if code != "en":
                assert set(re.findall(r"\{(\w+)\}", v)) == set(re.findall(r"\{(\w+)\}", base[k])), f"{code}.{k}"
    i18n.set_language("pt-BR")
    assert i18n.num(1.5, 1) == "1,5" and i18n.t("btn.swap") == "Trocar"
    i18n.set_language("en")
    assert i18n.num(1.5, 1) == "1.5"
    i18n.set_language("zz")
    assert i18n.language() == "en"


def test_identify_in_a_large_library_uses_the_quick_screening(tmp_path, monkeypatch):
    """Com bem mais scanbodies que a lista curta, o resultado é o mesmo e os impostores não atrapalham."""
    from scope.scanbody import detect

    monkeypatch.setenv("SCOPE_CACHE", str(tmp_path / "cache"))
    root = tmp_path / "big"
    root.mkdir()
    sizes = [(round(1.9 + 0.04 * i, 2), 8.0) for i in range(48)]  # 48 formatos (só o raio muda: o que fica à vista)
    for r, h in sizes:
        _body(r, h).export(root / f"sb_{r}_{h}.stl")
    entries, _ = usable(scan_library(root))
    assert len(entries) > detect.SHORTLIST
    target = next(e for e in entries if e.name == "sb_2.58_8.0")
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [4, -3, 40], degrees=True).as_matrix()
    pose[:3, 3] = [-8.0, 1.0, -2.0]
    found = identify(_arch_with(target.mesh, pose), entries)
    assert len(found) == 1 and found[0].entry.name == "sb_2.58_8.0"
    assert np.linalg.norm(found[0].matrix[:3, 3] - pose[:3, 3]) < 0.25
    # segunda leitura vem do cache em disco e dá a mesma malha
    from scope.scanbody.library import _CACHE
    _CACHE.clear()
    again, _ = usable(scan_library(root))
    assert (tmp_path / "cache" / "scanbody").is_dir()
    assert np.allclose(again[0].mesh.vertices, entries[0].mesh.vertices)
    # nada parecido com um scanbody (só gengiva e dente): nada encontrado
    assert identify(_arch_with(_body(0.3, 0.5), np.eye(4)), entries) == []


def test_identify_finds_a_strongly_tilted_scanbody_and_keeps_the_best_accepted_fit(libs):
    """Implante muito inclinado (30°) em relação ao plano da arcada: o eixo vem da face plana do topo."""
    target = next(e for e in libs if e.key.endswith("mu_reto.stl"))
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [30, 0, 20], degrees=True).as_matrix()
    pose[:3, 3] = [-8.0, 1.0, -2.0]
    found = identify(_arch_with(target.mesh, pose), libs)
    assert len(found) == 1 and found[0].entry.key == target.key
    assert np.linalg.norm(found[0].matrix[:3, 3] - pose[:3, 3]) < 0.3
    assert np.degrees(np.arccos(np.clip(found[0].matrix[:3, 2] @ pose[:3, 2], -1, 1))) < 3.0


def test_find_at_a_clicked_spot_and_refit_with_another_model(libs):
    from scope.scanbody.detect import find_at, refit

    target = next(e for e in libs if e.key.endswith("mu_reto.stl"))
    other = next(e for e in libs if e.key.endswith("mu_largo.stl"))
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [5, -4, 25], degrees=True).as_matrix()
    pose[:3, 3] = [-8.0, 1.0, -2.0]
    scan = _arch_with(target.mesh, pose)
    top = pose[:3, 3] + pose[:3, 2] * 8.0
    f = find_at(scan, libs, top + [0.4, 0.3, -1.0], up=np.array([0, 0, 1.0]))  # clique perto do topo
    assert f is not None and f.entry.key == target.key
    assert np.linalg.norm(f.matrix[:3, 3] - pose[:3, 3]) < 0.3
    assert find_at(scan, libs, np.array([0.0, 0.0, 30.0]), up=np.array([0, 0, 1.0])) is None  # no ar: nada
    # troca manual do modelo: só este ponto é reencaixado e a plataforma continua no mesmo lugar
    g = refit(scan, f, other, libs)
    assert g.entry.key == other.key and g.index == f.index and g.heat_mesh is not None
    assert np.linalg.norm(g.matrix[:3, 3] - f.matrix[:3, 3]) < 1.0


def test_find_in_a_painted_area_and_swap_reuses_the_removed_triangles(libs):
    from scope.scanbody import swap as S
    from scope.scanbody.detect import find_in_area

    target = next(e for e in libs if e.key.endswith("mu_reto.stl"))
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [5, -4, 25], degrees=True).as_matrix()
    pose[:3, 3] = [-8.0, 1.0, -2.0]
    scan = _arch_with(target.mesh, pose)
    v = np.asarray(scan.vertices)
    painted = (np.linalg.norm(v[:, :2] - (pose[:3, 3] + pose[:3, 2] * 6.0)[:2], axis=1) < 2.5) & (v[:, 2] > 2.0)
    f = find_in_area(scan, libs, painted, up=np.array([0, 0, 1.0]))
    assert f is not None and f.entry.key == target.key
    assert np.linalg.norm(f.matrix[:3, 3] - pose[:3, 3]) < 0.3
    gum = (np.abs(v[:, 0]) < 3) & (v[:, 2] > -0.5)  # só gengiva lisa: nada para achar
    assert find_in_area(scan, libs, gum, up=np.array([0, 0, 1.0])) is None
    assert find_in_area(scan, libs, np.zeros(len(v), bool)) is None
    # a troca usa os triângulos já calculados na busca (refazer a conta travava a janela)
    f.removed = S.removal_mask(scan, f.entry, f.matrix)
    assert make_swap(scan, f, libs[0]).removed is f.removed


def test_flat_faces_with_few_vertices_count_as_seen():
    """O alto da barra aparece no escaneamento mesmo com vértices afastados (scanners simplificam faces planas)."""
    from scope.scanbody.wide import _grade, _Model
    from scipy.spatial import cKDTree

    class E:
        mesh = trimesh.creation.box((6, 18, 6), transform=trimesh.transformations.translation_matrix([0, 0, 5]))
        platform_z = 0.0
    x, y = np.meshgrid(np.arange(-3, 3.01, 0.3), np.arange(-9, 9.01, 0.3))
    loc = np.c_[x.ravel(), y.ravel(), np.full(x.size, 8.0)]
    err, seen, _ = _grade(_Model(E), np.eye(4), loc, np.tile([0, 0, 1.0], (len(loc), 1)), cKDTree(loc))
    assert err < 0.02 and seen > 0.95


def test_bars_of_the_same_shape_get_one_system():
    from types import SimpleNamespace as N

    from scope.scanbody.detect import _same_system

    def fit(folder, rms, seen=0.9):
        return N(entry=N(path=f"/{folder}/bar.stl"), rms=rms, inliers=seen, score=10 * rms + (1 - seen))
    groups = [[fit("a", 0.044), fit("b", 0.045)], [fit("b", 0.046), fit("a", 0.047)], [fit("c", 0.02), fit("a", 0.05)]]
    out = _same_system(groups)
    assert [g[0].entry.path for g in out[:2]] in (["/a/bar.stl"] * 2, ["/b/bar.stl"] * 2)
    assert out[2][0].entry.path == "/c/bar.stl"  # não empata: fica o que encaixa melhor
    assert _same_system(groups[:1], [N(path="/b/bar.stl")])[0][0].entry.path == "/b/bar.stl"


def test_library_click_center_and_asymmetric_axis_are_read(tmp_path):
    folder = tmp_path / "Lib"
    folder.mkdir()
    (folder / "config.xml").write_text(
        '<?xml version="1.0"?><ImplantLibraryEntry><Supplier>Acme</Supplier><DisplayInformation>Acme - X</DisplayInformation>'
        "<TypeConfig><ImplantTypeConfig><ImplantConnection><ID>AC_1</ID></ImplantConnection><SubtypeConfig>"
        "<ImplantSubtypeConfig><RegistrationClickCenter><x>0.1</x><y>-1.9</y><z>5.2</z></RegistrationClickCenter>"
        "<AxisAsymmetric><x>0</x><y>-1</y><z>0</z></AxisAsymmetric><MarkerFilename>m.stl</MarkerFilename>"
        "<DisplayInformation>sub</DisplayInformation></ImplantSubtypeConfig></SubtypeConfig>"
        "</ImplantTypeConfig></TypeConfig></ImplantLibraryEntry>", encoding="utf-8")
    _body(2.4, 9.0).export(folder / "m.stl")
    (e,) = scan_library(tmp_path)
    assert e.click == (0.1, -1.9, 5.2) and e.asym == (0.0, -1.0, 0.0)


def _real_cases():
    import os
    f = Path(__file__).with_name("scanbody_cases.json")
    root = Path(__file__).resolve().parents[1]
    out = []
    if not f.is_file():  # as arcadas conferidas são particulares: sem elas, o teste não roda
        return out
    for c in json.loads(f.read_text(encoding="utf-8"))["casos"]:
        p = Path(os.path.expanduser(c["arquivo"]))
        out.append(pytest.param(p if p.is_absolute() else root / p, c["scanbodies"], id=Path(c["arquivo"]).stem[:30]))
    return out


@pytest.mark.parametrize("scan_f,expected", _real_cases())
def test_real_arches_match_user_answers(scan_f, expected):
    """Arcadas reais com gabarito do usuário (tests/scanbody_cases.json): cada scanbody achado no lugar e com o
    modelo certo (ou um de formato idêntico)."""
    from scope.meshes import load_mesh
    from scope.scanbody.detect import identify
    from scope.scanbody.library import scan_library, usable

    lib = Path(__file__).resolve().parents[1] / "library"
    if not scan_f.is_file() or not lib.is_dir():
        pytest.skip("arcada ou biblioteca ausente nesta máquina")
    found = identify(load_mesh(scan_f), usable(scan_library(lib))[0])
    assert len(found) == len(expected)
    def top(f):
        return (f.matrix @ np.r_[0, 0, float(f.entry.mesh.vertices[:, 2].max()), 1.0])[:3]
    for exp in expected:
        f = min(found, key=lambda f: np.linalg.norm(top(f) - exp["topo"]))
        assert np.linalg.norm(top(f) - exp["topo"]) < 2.0, exp
        names = [e.name for e in (f.equivalents or [f.entry])] + [f.entry.name]
        assert any(exp["modelo"] in n for n in names), (exp, f.entry.name)


# ---------------------------------------------------------------- bibliotecas do exocad com outro eixo oclusal

def _exocad_lib(folder: Path, up=(0, 1, 0), supplier="ODONTOFIX IND. E COM. DE MAT. ODONTOLOGICO LTDA-EPP"):
    """Biblioteca mínima do exocad com o scanbody de pé no eixo `up` (como DSP e Odontofix, que usam Y)."""
    folder.mkdir(parents=True, exist_ok=True)
    m = trimesh.creation.cylinder(radius=2.0, height=10.0, sections=48)
    m.apply_translation([0, 0, 5.0])  # de pé em +Z, base na plataforma (z = 0)
    r = Rotation.align_vectors([up], [[0, 0, 1]])[0].as_matrix()
    m.vertices = m.vertices @ r.T
    m.export(folder / "sb.stl")
    (folder / "logo.png").write_bytes(b"")
    ux, uy, uz = up
    (folder / "config.xml").write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<ImplantLibraryEntry>
  <AxisOcclusal><x>{ux}</x><y>{uy}</y><z>{uz}</z></AxisOcclusal>
  <AxisAsymmetric><x>1</x><y>0</y><z>0</z></AxisAsymmetric>
  <DisplayInformation>Teste</DisplayInformation>
  <Supplier>{supplier}</Supplier>
  <SupplierV4IconFilename>logo.png</SupplierV4IconFilename>
  <TypeConfig><ImplantTypeConfig><MarkerFilename>sb.stl</MarkerFilename><DisplayInformation>A</DisplayInformation>
  </ImplantTypeConfig></TypeConfig>
</ImplantLibraryEntry>""", encoding="utf-8")


@pytest.mark.parametrize("up", [(0, 1, 0), (0, 0, 1), (1, 0, 0), (0, -1, 0)])
def test_exocad_axis_occlusal_any_direction(tmp_path, up):
    """O eixo oclusal declarado no config.xml vira +Z: o scanbody fica de pé, com a largura certa, qualquer que seja
    o eixo que a biblioteca usar."""
    from scope.scanbody.library import usable
    _exocad_lib(tmp_path / "lib", up)
    ents = scan_library(tmp_path)
    ok, warns = usable(ents)
    assert len(ok) == 1 and not warns
    e = ok[0]
    assert abs(e.height - 10.0) < 0.05 and abs(e.radius - 2.0) < 0.05
    assert e.manufacturer == "Odontofix" and e.logo is not None and e.logo.name == "logo.png"


def test_install_package_keeps_nested_libraries(tmp_path):
    """Um pacote com várias bibliotecas (inclusive com o mesmo nome de pasta em lugares diferentes) vira uma
    biblioteca só, sem uma sobrescrever a outra; malhas soltas do pacote não entram."""
    import zipfile
    from scope.scanbody.install import install, installed_libraries
    src = tmp_path / "pkg"
    _exocad_lib(src / "v1" / "implant" / "Lib_A")
    _exocad_lib(src / "v2" / "implant" / "Lib_A")
    trimesh.creation.box((30, 30, 30)).export(src / "demo_scan.stl")
    z = tmp_path / "Pacote.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in src.rglob("*"):
            zf.write(f, f.relative_to(src))
    res = install(z, tmp_path / "root")
    assert res.names == ["Pacote"] and res.added == 2
    assert installed_libraries(tmp_path / "root") == [("Pacote", 2)]


def _found(entry, scan, pose, k=0):
    """Um achado na pose conhecida, sem passar pela busca."""
    from scope.scanbody.detect import Fit, Found, Site, _build_found, _Region
    site = Site(pose[:3, :3] @ np.array([0, 0, float(entry.mesh.vertices[:, 2].max())]) + pose[:3, 3], pose[:3, 2].copy(), 1.0)
    f = _build_found(site, _Region(scan, site), [Fit(entry, pose, 0.02, 1.0, 1.0)], [entry], [entry], k, tie_fits=[])
    assert isinstance(f, Found)
    return f


def _case(libs, x=-10.0):
    old = next(e for e in libs if e.path.stem == "mu_reto")
    new = next(e for e in libs if e.path.stem == "fgm_mini")
    pose = np.eye(4); pose[:3, 3] = [x, 0, -2.0]
    scan = _arch_with(old.mesh, pose)
    return scan, [make_swap(scan, _found(old, scan, pose), new)]


def test_a_smooth_scanbody_without_indexing_is_identified(tmp_path):
    f = tmp_path / "Neodent" / "Multi-Unit" / "liso.stl"
    f.parent.mkdir(parents=True)
    _tri(mf.Manifold.cylinder(8.0, 2.2, 2.2, 64)).export(f)
    entries, _ = usable(scan_library(tmp_path))
    pose = np.eye(4); pose[:3, 3] = [-10, 0, -2.0]
    found = identify(_arch_with(entries[0].mesh, pose), entries)
    assert len(found) == 1 and np.linalg.norm(found[0].matrix[:3, 3] - pose[:3, 3]) < 0.1


def test_fits_are_compared_by_identity(libs):
    from scope.scanbody.detect import Fit
    a, b = (Fit(libs[0], np.eye(4), 0.1, 1.0, 1.0) for _ in range(2))
    assert a not in [b] and a in [a]  # comparar as matrizes derrubava a identificação


def test_only_debris_next_to_the_swap_is_removed(libs):
    scan, swaps = _case(libs)
    crumb = trimesh.creation.icosphere(subdivisions=1, radius=0.2)
    near, far = crumb.copy(), crumb.copy()
    near.apply_translation([-10, 3.4, 1.5]); far.apply_translation([18, 0, 9])
    n = len(scan.faces)
    both = trimesh.util.concatenate([scan, near, far])
    swaps[0].removed = np.r_[swaps[0].removed, np.zeros(2 * len(crumb.faces), bool)]
    keep = kept_faces(both, swaps)
    assert not keep[n:n + len(crumb.faces)].any()  # a sujeira ao lado do scanbody retirado sai
    assert keep[n + len(crumb.faces):].all()  # o resto da arcada não é tocado


@pytest.mark.parametrize("ext", [".stl", ".ply"])
def test_saving_is_checked_and_survives_degenerate_triangles(libs, tmp_path, ext):
    scan, swaps = _case(libs)
    bad = np.array([[5, 5, 6], [7, 8, 7]])  # arquivos de scanner trazem triângulos sem área
    scan = trimesh.Trimesh(scan.vertices, np.vstack([scan.faces, bad]), process=False)
    swaps[0].removed = np.r_[swaps[0].removed, [False, False]]
    out = tmp_path / f"arcada{ext}"
    assert export_result(scan, swaps, out)["ok"]
    assert [p.name for p in tmp_path.iterdir()] == [out.name]  # sem arquivo temporário para trás


def test_the_check_catches_a_damaged_file_and_the_old_one_survives(libs, tmp_path, monkeypatch):
    from scope.scanbody import swap as sw
    scan, swaps = _case(libs)
    good = apply_swaps(scan, swaps)
    f = tmp_path / "x.stl"
    moved = good.copy(); moved.apply_translation([0.05, 0, 0]); moved.export(f)
    assert not verify_export(scan, swaps, f)["ok"]
    trimesh.Trimesh(good.vertices, good.faces[:-40], process=False).export(f)
    assert not verify_export(scan, swaps, f)["ok"]
    f.write_bytes(b"o que ja estava aqui")
    monkeypatch.setattr(sw, "apply_swaps", lambda *_a: moved)
    with pytest.raises(SaveCheckError):
        export_result(scan, swaps, f)
    assert f.read_bytes() == b"o que ja estava aqui" and len(list(tmp_path.iterdir())) == 1


def test_scan_colors_are_kept(libs, tmp_path):
    from scope.meshes import load_mesh
    scan, swaps = _case(libs)
    scan.visual.vertex_colors = np.tile(np.array([200, 90, 80, 255], np.uint8), (len(scan.vertices), 1))
    export_result(scan, swaps, tmp_path / "cor.ply")
    col = np.asarray(load_mesh(tmp_path / "cor.ply").visual.vertex_colors)
    assert (np.all(col[:, :3] == [200, 90, 80], axis=1)).sum() == len(np.unique(scan.faces[kept_faces(scan, swaps)]))


def test_same_piece_with_another_triangulation_is_listed_as_identical(tmp_path):
    """A mesma peça gravada com outra malha (mais vértices num lado) continua entre as possíveis: sem ela, a troca
    avisaria à toa que a conexão é outra. Um chanfro diferente, de contorno igual, fica de fora."""
    a = _body(2.2, 8.0)
    n = a.face_normals
    top = np.flatnonzero((n[:, 2] > 0.9) & (a.triangles_center[:, 2] > 7.9))
    v, f = a.vertices, a.faces
    for _ in range(4):
        v, f = trimesh.remesh.subdivide(v, f, face_index=top)
        m = trimesh.Trimesh(v, f, process=False)
        top = np.flatnonzero((m.face_normals[:, 2] > 0.9) & (m.triangles_center[:, 2] > 7.9))
    for name, mesh in {"A/Cone Morse/a": a, "B/Hexagono/b": trimesh.Trimesh(v, f, process=False),
                       "C/Cone Morse/c": _body(2.2, 8.0, flat=1.9)}.items():
        q = tmp_path / (name + ".stl")
        q.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(q)
    entries = usable(scan_library(tmp_path))[0]
    from scope.scanbody import detect
    pa, pb = (detect._profile(next(e for e in entries if e.name == k)) for k in "ab")
    assert np.abs(pa[:, 0] - pb[:, 0]).max() < 0.01 and np.abs(pa[:, 1] - pb[:, 1]).max() > 0.16  # o caso do erro
    # numa biblioteca grande só o escolhido chega ao desempate: a outra malha tem de ser testada mesmo assim
    best = SimpleNamespace(entry=next(e for e in entries if e.name == "a"), matrix=np.eye(4))
    assert "b" in {job[2].name for job in detect._tie_jobs(None, None, [best], entries)}
    pose = np.eye(4)
    pose[:3, 3] = [-8, 0, -2.0]
    found = identify(_arch_with(a, pose), entries)
    assert len(found) == 1
    assert {e.name for e in found[0].equivalents} == {"a", "b"}


def test_click_never_returns_a_piece_far_from_it_and_weak_fits_ask_to_check(libs):
    """Um clique na gengiva não devolve o scanbody do lado; no próprio scanbody, acha; encaixe fraco pede conferência."""
    from scope.scanbody import detect
    body = next(e for e in libs if e.key.endswith("mu_reto.stl"))
    pose = np.eye(4)
    pose[:3, 3] = [-8, 0, -2.0]
    scan = _arch_with(body.mesh, pose)
    f = detect.find_at(scan, libs, [-8, 0, 6.0])
    assert f is not None and np.linalg.norm(f.matrix[:3, 3] - pose[:3, 3]) < 0.1
    for spot in ([-14.0, 0, 0], [0.0, 0, 0]):
        g = detect.find_at(scan, libs, spot)
        assert g is None or (g.uncertain and detect._touches(g.fit, np.array(spot, float)))

"""Biblioteca de scanbodies: uma pasta com os arquivos de malha dos fabricantes.

Cada malha fica no referencial do próprio scanbody: a plataforma do implante na altura `plataforma_z` (padrão 0)
do eixo z, e o eixo do implante em +z. É esse número que garante a altura certa na troca: o scanbody novo
é posicionado pela plataforma, nunca "por cima" do antigo.

Bibliotecas do exocad (pastas com `config.xml`) são lidas direto: os scanbodies são os "marker" do xml, a família de
conexão vem do ID de conexão do implante (ou do nome: mini pilar, micro pilar…), e `ReferenceHeightOffset` /
`ReferenceRotationOffset` viram a altura e o giro da plataforma. Scanbodies em `.sdfa` (formato protegido) ficam de fora.

A pasta pode ser só de arquivos STL/PLY/OBJ (o fabricante, o tipo e a plataforma saem dos nomes das pastas e
dos arquivos) ou ter um `scanbodies.json` em qualquer nível, que vale para aquela pasta e as de dentro:

    {
      "fabricante": "Neodent", "tipo": "multi-unit", "plataforma": "mini pilar",
      "plataforma_z": 0.0, "giro_graus": 0.0, "unidade": "mm",
      "itens": {"arquivo.stl": {"nome": "Scanbody MU reto", "plataforma_z": 1.2}}
    }

`tipo` é a família de conexão: só scanbodies da mesma família podem ser trocados entre si.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from ..meshes import SUPPORTED_MESH_EXTENSIONS, MeshLoadError, load_mesh

LIBRARY_META = "scanbodies.json"

# família → palavras que a identificam no texto (já sem acento, minúsculo)
GROUP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "multi-unit": ("multi unit", "multiunit", "multi-unit", "mini pilar", "minipilar", "mini-pilar", "mini abutment",
                   "miniabutment", "mua", "mu"),
    "cone-morse": ("cone morse", "conemorse", "cone-morse", "morse", "cm"),
    "hexagono-externo": ("hexagono externo", "hex externo", "external hex", "he"),
    "hexagono-interno": ("hexagono interno", "hex interno", "internal hex", "hi"),
}
GROUP_LABEL = {"mini-pilar": "Mini pilar (multi-unit)", "mini-pilar-5.0": "Mini pilar 5.0",
               "micro-pilar": "Micro pilar", "multi-unit": "Multi-unit / mini pilar", "cone-morse": "Cone Morse",
               "hexagono-externo": "Hexágono externo", "hexagono-interno": "Hexágono interno",
               "": "Tipo não identificado"}
_UNIT = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "um": 0.001}


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


def infer_group(*texts: str) -> str:
    """Família de conexão pelo texto dos nomes (pastas e arquivo). Vazio se nada indicar."""
    hay = " ".join(_plain(t) for t in texts)
    spaced = re.sub(r"[_./\\]+", " ", hay)
    tokens = set(re.split(r"[^a-z0-9]+", spaced))
    for group, words in GROUP_KEYWORDS.items():
        for w in words:
            if " " in w or "-" in w:
                if w in hay or w in spaced:
                    return group
            elif w in tokens:
                return group
    return ""


@dataclass
class ScanbodyEntry:
    key: str  # caminho relativo à raiz (único)
    name: str
    manufacturer: str
    group: str
    platform: str = ""
    platform_z: float = 0.0  # altura da plataforma do implante no referencial da malha (mm)
    spin_deg: float = 0.0  # giro da indexação em relação à referência da plataforma
    scale: float = 1.0
    click: tuple | None = None  # ponto central de registro da biblioteca (exocad: RegistrationClickCenter), no referencial da malha
    asym: tuple | None = None  # direção da face assimétrica/chanfro (exocad: AxisAsymmetric)
    path: Path | None = None
    implant_path: Path | None = None  # malha do implante (exocad: ImplantFilename), mesmo referencial do scanbody
    uses: list = field(default_factory=list, repr=False)  # para que serve na biblioteca (exocad)
    library: str = ""
    family: str = ""  # nome legível da família de conexão
    up: tuple | None = None  # eixo oclusal da malha (exocad: AxisOcclusal); a malha é girada para ele virar +Z
    logo: Path | None = None  # logo do fabricante que veio na biblioteca (exocad: SupplierV4IconFilename)
    fix: tuple | None = None  # ajuste automático do referencial de uma malha solta (4×4, com a unidade), ver usable()
    frame_guessed: bool = False  # o ajuste teve de estimar a plataforma (confira a altura)
    _mesh: trimesh.Trimesh | None = field(default=None, repr=False)
    _samples: tuple | None = field(default=None, repr=False)

    @property
    def label(self) -> str:
        parts = [self.manufacturer, self.name]
        if self.platform and self.platform.lower() not in self.name.lower():
            parts.append(self.platform)
        return " · ".join(p for p in parts if p)

    def frame(self) -> np.ndarray | None:
        """Rotação que leva o eixo oclusal da biblioteca para +Z (None quando ele já é +Z)."""
        return up_rotation(self.up)

    def _orient(self, m: trimesh.Trimesh) -> trimesh.Trimesh:
        r = self.frame()
        if self.scale != 1.0 or r is not None or self.fix is not None:
            m = m.copy()
            v = np.asarray(m.vertices, float) * self.scale
            v = v @ r.T if r is not None else v
            if self.fix is not None:
                f = np.asarray(self.fix, float).reshape(4, 4)
                v = v @ f[:3, :3].T + f[:3, 3]
            m.vertices = v
        return m

    def _cache_key(self) -> str | None:
        try:
            st = Path(self.path).stat()
        except (OSError, TypeError):
            return None
        fx = "" if self.fix is None else ",".join(f"{x:.6g}" for x in self.fix)
        raw = f"{Path(self.path).resolve()}|{st.st_size}|{st.st_mtime_ns}|{self.scale}|{self.up}|{fx}|v2"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    @property
    def mesh(self) -> trimesh.Trimesh:
        if self._mesh is None:
            key = self._cache_key()
            hit = _CACHE.get(key) if key else None
            if hit is None and key:
                hit = _disk_load(key)
                if hit is not None:
                    _CACHE[key] = hit
            if hit is not None:
                self._mesh = trimesh.Trimesh(hit["v"], hit["f"], process=False)
                if "p" in hit:
                    self._samples = (hit["p"], hit["n"])
                return self._mesh
            m = self._orient(load_mesh(self.path))
            self._mesh = m
            if key:
                _CACHE[key] = {"v": np.asarray(m.vertices, float), "f": np.asarray(m.faces)}
        return self._mesh

    @property
    def implant_mesh(self) -> trimesh.Trimesh | None:
        """Implante da biblioteca (só para referência visual), já na escala da malha do scanbody."""
        if self.implant_path is None:
            return None
        m = getattr(self, "_implant", None)
        if m is None:
            try:
                m = self._orient(load_mesh(self.implant_path))
            except Exception:  # noqa: BLE001
                m = False
            object.__setattr__(self, "_implant", m)
        return m or None

    def set_mesh(self, mesh: trimesh.Trimesh) -> None:
        self._mesh = mesh
        self._samples = None

    @property
    def height(self) -> float:
        """Altura do topo acima da plataforma."""
        return float(self.mesh.vertices[:, 2].max() - self.platform_z)

    @property
    def radius(self) -> float:
        v = np.asarray(self.mesh.vertices)
        return float(np.linalg.norm(v[:, :2], axis=1).max())

    def samples(self, count: int = 3000) -> tuple[np.ndarray, np.ndarray]:
        """Pontos e normais da superfície (amostra fixa, para a busca ser repetível)."""
        if self._samples is None:
            pts, fi = trimesh.sample.sample_surface_even(self.mesh, count, seed=4)
            if len(pts) < count // 3:  # malha pequena ou aberta: a amostra uniforme falha
                pts, fi = trimesh.sample.sample_surface(self.mesh, count, seed=4)
            self._samples = (np.asarray(pts, float), np.asarray(self.mesh.face_normals[fi], float))
            key = self._cache_key()
            if key and key in _CACHE and "p" not in _CACHE[key]:
                _CACHE[key].update(p=self._samples[0], n=self._samples[1])
                _disk_save(key, _CACHE[key])
        return self._samples


# ---------------------------------------------------------------- cache das malhas (leitura e amostras)

_CACHE: dict = {}  # por arquivo: vale para as várias variantes que usam a mesma malha


def _cache_dir() -> Path:
    base = os.environ.get("SCOPE_CACHE") or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache"), "Scope", "cache")
    return Path(base) / "scanbody"


def _disk_load(key: str):
    f = _cache_dir() / f"{key}.npz"
    try:
        with np.load(f) as z:
            return {k: z[k] for k in z.files}
    except (OSError, ValueError, KeyError):
        return None


def _disk_save(key: str, data: dict) -> None:
    try:
        d = _cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{key}.tmp.npz"
        np.savez(tmp, **data)
        os.replace(tmp, d / f"{key}.npz")
    except OSError:
        pass  # sem cache: só fica mais lento


# ---------------------------------------------------------------- bibliotecas do exocad (config.xml)

def up_rotation(up) -> np.ndarray | None:
    """Menor rotação que leva o vetor `up` para +Z. Vale para qualquer eixo que a biblioteca declarar."""
    if up is None:
        return None
    a = np.asarray(up, float)
    n = np.linalg.norm(a)
    if not np.isfinite(n) or n < 1e-9:
        return None
    a = a / n
    z = np.array([0.0, 0.0, 1.0])
    c = float(a @ z)
    if c > 1 - 1e-9:
        return None
    if c < -1 + 1e-9:  # de cabeça para baixo: meia volta em X
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(a, z)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


_COMPANY = re.compile(r"\s+(ind\.?|ind[uú]stria|com\.?|com[eé]rcio|ltda\.?|eireli|s\.?\s?a\.?|gmbh|ag|inc\.?|llc|ltd\.?|co\.)(\s|$|-).*"
                      r"|\s+-\s+.*|,.*", re.IGNORECASE)


def brand_name(supplier: str) -> str:
    """Nome curto e estável da marca: sem ®/™, sem razão social ("IND. E COM. … LTDA") e sem espaços repetidos;
    tudo maiúsculo vira "Odontofix" (siglas curtas como FGM ficam). Assim o mesmo fabricante escrito de jeitos
    diferentes nos config.xml vira uma marca só."""
    n = re.sub(r"[®™©]", "", supplier or "")
    n = re.sub(r"\s+", " ", n).strip()
    n = _COMPANY.sub("", n).strip(" -.,") or n.strip()
    if n.isupper() and len(n.replace(" ", "")) > 4:
        n = " ".join(w.capitalize() if len(w) > 3 else w for w in n.split())
    return n


def _num(text, default=0.0) -> float:
    try:
        return float(str(text).replace(",", "."))
    except (TypeError, ValueError):
        return default


def exocad_group(connections: list[str], *names: str) -> str:
    """Família de conexão de um scanbody do exocad: pelo ID de conexão do implante (Neodent) ou, sem ele, pelo
    tipo no nome (mini pilar, micro pilar…). Scanbodies da mesma família são trocáveis."""
    plain = " ".join(_plain(n) for n in names)
    spaced = re.sub(r"[_\-./]+", " ", plain)
    ids = [c.upper() for c in connections]
    if any(i.startswith("ND_MU-MI") and "P50" not in i for i in ids) or \
            (not ids and re.search(r"mini ?pilar|\\bm pilar\\b", spaced)):
        return "mini-pilar"
    if any("P50" in i and i.startswith("ND_MU-MI") for i in ids):
        return "mini-pilar-5.0"
    if any(i.startswith("ND_MU-MC") for i in ids) or (not ids and re.search(r"micro ?pilar", spaced)):
        return "micro-pilar"
    if ids:
        return ids[0]
    return infer_group(*names) or _plain(names[0] if names else "")


def _exocad_entries(folder: Path, root: Path) -> list["ScanbodyEntry"]:
    """Os scanbodies ("marker") de uma pasta de biblioteca do exocad, pelo config.xml."""
    import xml.etree.ElementTree as ET

    try:
        tree = ET.parse(folder / "config.xml").getroot()
    except (ET.ParseError, OSError):
        return []
    if not tree.tag.endswith("ImplantLibraryEntry"):
        return []
    # malhas da pasta; o xml às vezes aponta para uma subpasta ("meshes\\scan.stl"): vale o nome do arquivo, e as
    # da própria pasta têm preferência sobre as de subpastas
    files: dict[str, Path] = {}
    for f in sorted(folder.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if f.suffix.lower() in SUPPORTED_MESH_EXTENSIONS and f.is_file():
            files[f.name.lower()] = f
    supplier = brand_name(tree.findtext("Supplier") or folder.name.split("_")[0])
    root_marker = tree.findtext("MarkerFilename")
    root_info = (tree.findtext("DisplayInformation") or folder.name).replace("®", "").strip()
    unique: dict[tuple, ScanbodyEntry] = {}
    root_ref = _num(tree.findtext("ReferenceHeightOffset"))

    def vec(node, tag):
        n = node.find(tag)
        if n is None:
            return None
        try:
            return tuple(float(str(n.findtext(a)).replace(",", ".")) for a in "xyz")
        except ValueError:
            return None
    root_click, root_asym = vec(tree, "RegistrationClickCenter"), vec(tree, "AxisAsymmetric")
    root_up = vec(tree, "AxisOcclusal")
    logo = _find_logo(folder, root, tree.findtext("SupplierV4IconFilename"))

    def turn(p, up):  # ponto/direção da biblioteca no referencial já girado (oclusal = +Z)
        r = up_rotation(up)
        return p if (p is None or r is None) else tuple(float(x) for x in r @ np.asarray(p, float))
    for t in tree.iter("ImplantTypeConfig"):
        # o scanbody pode estar no próprio tipo (exocad padrão) ou em cada subtipo (ex.: Medentika)
        variants = [(t.findtext("MarkerFilename"), t.findtext("DisplayInformation"), t)]
        variants += [(st.findtext("MarkerFilename"), st.findtext("DisplayInformation") or t.findtext("DisplayInformation"), st)
                     for st in t.iter("ImplantSubtypeConfig")]
        conns = [(i.text or "").strip() for i in t.findall("ImplantConnection/ID") if (i.text or "").strip()]
        t_ref = t.findtext("ReferenceHeightOffset")
        ref_h = _num(t_ref) if t_ref is not None else root_ref
        rot = _num(t.findtext("ReferenceRotationOffset"))
        for mk, disp, node in variants:
            marker = (mk or root_marker or "").strip()
            f = files.get(Path(marker.replace("\\", "/")).name.lower())
            if f is None:
                continue
            st_ref = node.findtext("ReferenceHeightOffset")
            h = _num(st_ref) if st_ref is not None else ref_h
            info = (disp or "").replace("®", "").split("(")[0].strip()
            up = vec(node, "AxisOcclusal") or vec(t, "AxisOcclusal") or root_up
            click = turn(vec(node, "RegistrationClickCenter") or vec(t, "RegistrationClickCenter") or root_click, up)
            asym = turn(vec(node, "AxisAsymmetric") or vec(t, "AxisAsymmetric") or root_asym, up)
            imp_name = (node.findtext("ImplantFilename") or t.findtext("ImplantFilename") or tree.findtext("ImplantFilename") or "").strip()
            imp = files.get(Path(imp_name.replace("\\", "/")).name.lower())
            key = (f.name.lower(), tuple(conns), h, rot, up)
            if key in unique:
                unique[key].uses.append(info)
                continue
            group = exocad_group(conns, folder.name, root_info, f.stem)
            short = root_info.split("(")[0].split(" - ", 1)[-1].strip()
            family = GROUP_LABEL.get(group) or (f"{short} · {group}" if conns else short)
            unique[key] = ScanbodyEntry(
                key=f"{f.relative_to(root).as_posix()}#{len(unique)}", name=f.stem, manufacturer=supplier, group=group,
                platform=info, platform_z=h, spin_deg=rot, path=f, uses=[info], library=short, family=family,
                click=click, asym=asym, implant_path=imp, up=up, logo=logo)
    return list(unique.values())


_IMG = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".ico")


def _find_logo(folder: Path, root: Path, name: str | None = None) -> Path | None:
    """Logo que veio na biblioteca: o arquivo que o config.xml indica (procurado na pasta e nas de cima, sem
    diferenciar maiúsculas) ou, sem ele, uma imagem com "logo" no nome."""
    chain = [folder, *[a for a in folder.parents if a == root or root in a.parents]]
    name = (name or "").strip().lower()
    for d in chain:
        try:
            imgs = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in _IMG]
        except OSError:
            continue
        if name:
            hit = next((f for f in imgs if f.name.lower() == name), None)
            if hit:
                return hit
        hit = next((f for f in imgs if "logo" in f.stem.lower()), None)
        if hit:
            return hit
    return None


def library_logo(folder: Path) -> Path | None:
    """Logo de uma biblioteca instalada (pasta de topo): a do primeiro config.xml que indicar uma, ou uma imagem
    com "logo" no nome."""
    import xml.etree.ElementTree as ET
    for cfg in sorted(Path(folder).rglob("config.xml"))[:60]:
        try:
            name = ET.parse(cfg).getroot().findtext("SupplierV4IconFilename")
        except (ET.ParseError, OSError):
            continue
        hit = _find_logo(cfg.parent, Path(folder), name) if name else None
        if hit:
            return hit
    return _find_logo(Path(folder), Path(folder))


def _read_meta(folder: Path) -> dict:
    f = folder / LIBRARY_META
    if not f.is_file():
        return {}
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def scan_library(root: str | Path | None) -> list[ScanbodyEntry]:
    """Lê a pasta (sem carregar as malhas) e devolve os scanbodies encontrados."""
    if not root or not Path(root).is_dir():
        return []
    root = Path(root)
    metas: dict[Path, dict] = {}
    entries: list[ScanbodyEntry] = []
    # bibliotecas do exocad: só valem os scanbodies que os config.xml declaram. Malhas soltas no mesmo pacote
    # (arquivos para imprimir, escaneamentos de demonstração…) ficam de fora, a não ser com um scanbodies.json.
    exo_tops: set[str] = set()
    for cfg in root.rglob("config.xml"):
        rel = cfg.parent.relative_to(root).parts
        exo_tops.add(rel[0] if rel else "")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        folder = Path(dirpath)
        if (folder / "config.xml").is_file():  # biblioteca do exocad: só os scanbodies que o xml declara
            entries.extend(_exocad_entries(folder, root))
            continue
        meta = _read_meta(folder)
        if meta:
            metas[folder] = meta
        for fn in sorted(filenames):
            p = folder / fn
            if p.suffix.lower() not in SUPPORTED_MESH_EXTENSIONS:
                continue
            rel = p.relative_to(root)
            # metadados: o scanbodies.json mais próximo de cada campo (da pasta do arquivo até a raiz)
            chain = [metas[a] for a in [folder, *folder.parents] if a in metas and (a == root or root in a.parents)]
            def pick(k, default=None):
                for m in chain:
                    if k in m:
                        return m[k]
                return default
            item = {}
            for m in chain:
                it = (m.get("itens") or {}).get(fn)
                if it:
                    item = it
                    break
            parts = list(rel.parts[:-1])
            if (parts[0] if parts else "") in exo_tops and not chain:
                continue
            manufacturer = item.get("fabricante") or pick("fabricante") or (parts[0] if parts else "")
            group = item.get("tipo") or pick("tipo") or ""
            group = group if group in GROUP_LABEL else infer_group(group)
            if not group:
                group = infer_group(*parts, p.stem)
            unit = str(item.get("unidade") or pick("unidade", "mm")).lower()
            entries.append(ScanbodyEntry(
                key=rel.as_posix(), name=item.get("nome") or p.stem, manufacturer=str(manufacturer),
                group=group, platform=str(item.get("plataforma") or pick("plataforma", "")),
                platform_z=float(item.get("plataforma_z", pick("plataforma_z", 0.0))),
                spin_deg=float(item.get("giro_graus", pick("giro_graus", 0.0))),
                scale=_UNIT.get(unit, 1.0), path=p))
    return entries


MAX_RADIUS = 5.5  # mm: scanbodies ficam bem abaixo disso; peças de transferência e guias passam de 8


def _unit_scale(ext: float) -> float:
    """Fator para milímetros pelo tamanho da peça (um scanbody tem de 4 a 30 mm): cm, polegada, m ou µm."""
    if 3.0 <= ext <= 40.0:
        return 1.0
    for f in (10.0, 25.4, 1000.0, 0.001):
        if 4.0 <= ext * f <= 30.0:
            return f
    return 1.0


def _rot_to_z(a: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(a, z), float(a @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1.0 / (1.0 + c))


def _roundness(p: np.ndarray, c: np.ndarray, a: np.ndarray) -> float:
    z = (p - c) @ a
    r = np.linalg.norm((p - c) - np.outer(z, a), axis=1)
    b = np.digitize(z, np.linspace(z.min(), z.max(), 16))
    sc = [r[b == k].std() for k in np.unique(b) if (b == k).sum() > 30]
    return float(np.mean(sc)) if sc else np.inf


def _refine_axis(p: np.ndarray, c: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Busca local (cada vez mais fina) do eixo de simetria em volta de `a`."""
    best = (_roundness(p, c, a), a)
    for step in (6.0, 3.0, 1.5, 0.75, 0.3):
        improved = True
        while improved:
            improved = False
            u = np.cross(best[1], [1.0, 0, 0] if abs(best[1][0]) < 0.9 else [0, 1.0, 0])
            u /= np.linalg.norm(u)
            w = np.cross(best[1], u)
            for du, dw in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                t = np.radians(step)
                cand = best[1] * np.cos(t) + (u * du + w * dw) * np.sin(t)
                cand /= np.linalg.norm(cand)
                sc = _roundness(p, c, cand)
                if sc < best[0] - 1e-6:
                    best, improved = (sc, cand), True
    return best[1]


def _auto_frame(mesh: trimesh.Trimesh) -> tuple[np.ndarray, bool] | None:
    """Referencial de uma malha solta fora do padrão (deitada, de ponta-cabeça, em outra unidade): devolve a
    transformação 4×4 que põe o eixo em +Z e a plataforma em z=0, e se a plataforma teve de ser estimada.

    1) unidade pelo tamanho; 2) eixo pela simetria (a direção em que as seções são mais redondas); 3) se a origem
    do arquivo fica numa ponta desse eixo, ela é a plataforma (é assim que os fabricantes exportam; muda só a
    convenção de eixo, ex.: Y para cima) — sem estimativa; 4) se não, a ponta de cima é escolhida pela forma
    (topo mais fino, plano e com mais massa) e a plataforma fica na ponta de baixo: estimada, para conferir."""
    v = np.asarray(mesh.vertices, float)
    if len(v) < 10:
        return None
    f = _unit_scale(float(np.ptp(v, axis=0).max()))
    m = trimesh.Trimesh(v * f, mesh.faces, process=False)
    try:
        p, fi = trimesh.sample.sample_surface(m, 6000, seed=3)
    except Exception:  # noqa: BLE001
        return None
    p = np.asarray(p, float)
    n = np.asarray(m.face_normals)[fi]
    c = p.mean(0)
    _w, vecs = np.linalg.eigh(np.cov((p - c).T))
    best = None
    for i in range(3):  # eixo: a direção em que as fatias são mais redondas
        a = vecs[:, i]
        z = (p - c) @ a
        r = np.linalg.norm((p - c) - np.outer(z, a), axis=1)
        edges = np.linspace(z.min(), z.max(), 12)
        b = np.digitize(z, edges)
        sc = [r[b == k].std() / max(r[b == k].mean(), 1e-6) for k in np.unique(b) if (b == k).sum() > 30]
        score = float(np.mean(sc)) if sc else np.inf
        if best is None or score < best[0]:
            best = (score, a)
    a = best[1]
    k = int(np.argmax(np.abs(a)))
    if abs(a[k]) > np.cos(np.radians(10)):  # quase num eixo do arquivo: é ele (as malhas vêm alinhadas)
        a = np.eye(3)[k] * np.sign(a[k])
    else:  # refina: o eixo que deixa as fatias mais redondas, em volta da estimativa
        a = _refine_axis(p, c, a)
    z = (p - c) @ a
    zmin, zmax = float(z.min()), float(z.max())
    o = -c  # a origem do arquivo, vista do centro
    t0 = float(o @ a)
    off_axis = float(np.linalg.norm(o - t0 * a))
    guessed = False
    if off_axis < 1.5 and min(abs(t0 - zmin), abs(t0 - zmax)) < 1.5:
        if abs(t0 - zmax) < abs(t0 - zmin):  # a origem está na ponta "de cima": a peça vai para o outro lado
            a = -a
        base = np.zeros(3)  # a origem é a plataforma
    else:
        L = zmax - zmin
        r = np.linalg.norm((p - c) - np.outer(z, a), axis=1)
        top_thin = r[z > zmax - 0.15 * L].mean() < r[z < zmin + 0.15 * L].mean()
        top_flat = ((n @ a > 0.95) & (z > zmax - 0.15 * L)).sum() > ((n @ a < -0.95) & (z < zmin + 0.15 * L)).sum()
        top_mass = np.median(z) > (zmin + zmax) / 2
        if sum((top_thin, top_flat, top_mass)) < 2:
            a = -a
            z = -z
            zmin, zmax = -zmax, -zmin
        base = c + a * zmin  # plataforma estimada na ponta de baixo, no eixo
        guessed = True
    rot = _rot_to_z(a)
    out = np.eye(4)
    out[:3, :3] = rot * f
    out[:3, 3] = -rot @ base
    return out, guessed


def _fits_frame(e: ScanbodyEntry) -> str | None:
    """Motivo de a malha não estar no referencial de scanbody (None = está)."""
    v = np.asarray(e.mesh.vertices)
    if not e.uses and float(np.linalg.norm(v[:, :2], axis=1).max()) > MAX_RADIUS:
        return "largo demais para um scanbody (transferente, guia ou análogo)"
    if float(v[:, 2].max()) < e.platform_z + 2.0:
        return "fora do referencial (o scanbody não fica acima da plataforma)"
    return None


def usable(entries: list[ScanbodyEntry]) -> tuple[list[ScanbodyEntry], list[str]]:
    """Carrega as malhas; as ilegíveis ficam de fora e voltam como avisos. Uma malha solta (sem config.xml) fora
    do padrão — deitada, de ponta-cabeça, em cm ou polegada — é posta no referencial sozinha (_auto_frame)."""
    ok, warns = [], []
    for e in entries:
        try:
            _ = e.mesh
            if len(e.mesh.faces) < 20:
                raise MeshLoadError("malha muito pequena")
            why = _fits_frame(e)
            if why and not e.uses and e.fix is None and e.platform_z == 0.0:
                fr = _auto_frame(e.mesh)
                if fr is not None:
                    e.fix = tuple(float(x) for x in fr[0].ravel())
                    e.frame_guessed = fr[1]
                    e._mesh = None
                    e._samples = None
                    why = _fits_frame(e)
                    if why:  # nem ajustada serve: volta como estava
                        e.fix, e.frame_guessed, e._mesh, e._samples = None, False, None, None
                    elif e.frame_guessed:
                        warns.append(f"{e.key}: referencial estimado (arquivo sem a plataforma na origem): confira a altura")
            # o limite de largura só filtra malhas soltas (transferentes, guias); num config.xml do exocad a peça é
            # declarada como scanbody pelo fabricante, mesmo com a área de leitura deslocada do eixo (ex.: Axisbody)
            if why:
                raise MeshLoadError(why)
            ok.append(e)
        except MeshLoadError as exc:
            warns.append(f"{e.key}: {exc}")
    return ok, warns


def compatible(entry: ScanbodyEntry, entries: list[ScanbodyEntry]) -> list[ScanbodyEntry]:
    """Os scanbodies que podem substituir `entry`: a mesma família de conexão (nada de misturar tipos).
    Sem família identificada, só os do mesmo fabricante e plataforma — e nunca o próprio."""
    out = []
    for e in entries:
        if e.key == entry.key:
            continue
        if entry.group:
            if e.group == entry.group:
                out.append(e)
        elif not e.group and e.manufacturer == entry.manufacturer and e.platform == entry.platform:
            out.append(e)
    return sorted(out, key=lambda e: (e.manufacturer.lower(), e.name.lower()))


def compatible_many(group: list[ScanbodyEntry], entries: list[ScanbodyEntry]) -> list[ScanbodyEntry]:
    """Os que podem substituir um scanbody que pode ser qualquer um de `group` (formatos idênticos, de famílias
    diferentes): a união das opções de cada um, sem repetir e sem os próprios do grupo."""
    own = {str(e.path) for e in group}
    out: dict[str, ScanbodyEntry] = {}
    for g in group:
        for e in compatible(g, entries):
            if str(e.path) not in own:
                out.setdefault(e.key, e)
    return sorted(out.values(), key=lambda e: (e.manufacturer.lower(), e.name.lower()))


def default_root() -> Path:
    """Pasta das bibliotecas: SCOPE_SCANBODIES, a pasta do repositório (rodando do código) ou Documentos."""
    env = os.environ.get("SCOPE_SCANBODIES")
    if env:
        return Path(env)
    base = Path(__file__).resolve().parents[3]
    # só rodando pelo projeto (src/scope): instalado, o módulo fica na pasta de módulos, que a atualização troca;
    # as bibliotecas do usuário ficam em Documentos e não se perdem ao atualizar o Scope nem o módulo
    if (base / "src" / "scope").is_dir() and not getattr(sys, "frozen", False):
        for name in ("library", "bibliotecas/scanbodies"):  # a pasta `library` (bibliotecas do exocad) vem primeiro
            if (base / name).is_dir() and any((base / name).iterdir()):
                return base / name
    return Path.home() / "Documents" / "Scope Bibliotecas" / "Scanbodies"

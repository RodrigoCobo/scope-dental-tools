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
    _mesh: trimesh.Trimesh | None = field(default=None, repr=False)
    _samples: tuple | None = field(default=None, repr=False)

    @property
    def label(self) -> str:
        parts = [self.manufacturer, self.name]
        if self.platform and self.platform.lower() not in self.name.lower():
            parts.append(self.platform)
        return " · ".join(p for p in parts if p)

    def _cache_key(self) -> str | None:
        try:
            st = Path(self.path).stat()
        except (OSError, TypeError):
            return None
        raw = f"{Path(self.path).resolve()}|{st.st_size}|{st.st_mtime_ns}|{self.scale}|v1"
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
            m = load_mesh(self.path)
            if self.scale != 1.0:
                m = m.copy()
                m.vertices = np.asarray(m.vertices) * self.scale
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
                m = load_mesh(self.implant_path)
                if self.scale != 1.0:
                    m = m.copy(); m.vertices = np.asarray(m.vertices) * self.scale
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
    files = {f.name.lower(): f for f in folder.iterdir() if f.suffix.lower() in SUPPORTED_MESH_EXTENSIONS}
    supplier = (tree.findtext("Supplier") or folder.name.split("_")[0]).replace("®", "").strip()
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
            f = files.get(marker.lower())
            if f is None:
                continue
            st_ref = node.findtext("ReferenceHeightOffset")
            h = _num(st_ref) if st_ref is not None else ref_h
            info = (disp or "").replace("®", "").split("(")[0].strip()
            click = vec(node, "RegistrationClickCenter") or vec(t, "RegistrationClickCenter") or root_click
            asym = vec(node, "AxisAsymmetric") or vec(t, "AxisAsymmetric") or root_asym
            imp_name = (node.findtext("ImplantFilename") or t.findtext("ImplantFilename") or tree.findtext("ImplantFilename") or "").strip()
            imp = files.get(imp_name.lower())
            key = (f.name.lower(), tuple(conns), h, rot)
            if key in unique:
                unique[key].uses.append(info)
                continue
            group = exocad_group(conns, folder.name, root_info, f.stem)
            short = root_info.split("(")[0].split(" - ", 1)[-1].strip()
            family = GROUP_LABEL.get(group) or (f"{short} · {group}" if conns else short)
            unique[key] = ScanbodyEntry(
                key=f"{f.relative_to(root).as_posix()}#{len(unique)}", name=f.stem, manufacturer=supplier, group=group,
                platform=info, platform_z=h, spin_deg=rot, path=f, uses=[info], library=short, family=family,
                click=click, asym=asym, implant_path=imp)
    return list(unique.values())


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


def usable(entries: list[ScanbodyEntry]) -> tuple[list[ScanbodyEntry], list[str]]:
    """Carrega as malhas; as ilegíveis ficam de fora e voltam como avisos."""
    ok, warns = [], []
    for e in entries:
        try:
            _ = e.mesh
            if len(e.mesh.faces) < 20:
                raise MeshLoadError("malha muito pequena")
            if float(np.linalg.norm(np.asarray(e.mesh.vertices)[:, :2], axis=1).max()) > MAX_RADIUS:
                raise MeshLoadError("largo demais para um scanbody (transferente, guia ou análogo)")
            if float(e.mesh.vertices[:, 2].max()) < e.platform_z + 2.0:
                raise MeshLoadError("fora do referencial (o scanbody não fica acima da plataforma)")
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
    for name in ("library", "bibliotecas/scanbodies"):  # a pasta `library` (bibliotecas do exocad) vem primeiro
        if (base / name).is_dir() and any((base / name).iterdir()):
            return base / name
    return Path.home() / "Documents" / "Scope Bibliotecas" / "Scanbodies"

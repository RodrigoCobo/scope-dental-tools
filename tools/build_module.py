"""Gera o pacote .zip de um módulo do Scope e o catálogo modules.json (só local: não publica nada).

    python tools/build_module.py bite [--out build/modules]
    python tools/build_module.py libs [--out build/modules]    (os pacotes de bibliotecas, ver LIBS)

Sai em <out>/<key>-<versão>.zip e <out>/modules.json (o catálogo com todos os pacotes da pasta). Para testar a
instalação pelo Scope sem publicar: SCOPE_MODULES_CATALOG=<out>/modules.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scope.modules import dev_files  # noqa: E402

# Pacotes de bibliotecas: o hub não traz nenhuma; cada módulo pede as suas ("requires" no manifesto). Cada
# biblioteca entra num pacote só (o primeiro da lista que a puxa), então nada se repete entre pacotes; um pacote
# pode pedir outro. "version": suba quando as bibliotecas do Python do projeto mudarem.
LIBS = {
    "lib-math": {"version": "1.0.0", "roots": ["numpy", "scipy"], "requires": [],
                 "name": {"pt": "Cálculo", "en": "Math"}},
    "lib-mesh": {"version": "1.0.0", "roots": ["trimesh", "networkx", "rtree", "shapely", "manifold3d",
                                               "charset_normalizer"], "requires": ["lib-math"],
                 "name": {"pt": "Malhas 3D", "en": "3D meshes"}},
    "lib-3d": {"version": "1.0.0", "roots": ["pyvista", "pyvistaqt", "vtk", "matplotlib", "qtpy"],
               "requires": ["lib-math"], "name": {"pt": "Visualização 3D", "en": "3D view"}},
}
BUILD = "r2"  # mesmo conteúdo empacotado de outro jeito: muda o nome do arquivo, sem quem já instalou baixar de novo
HUB_DISTS = {"pyside6", "pyside6-essentials", "pyside6-addons", "shiboken6", "pip", "setuptools", "wheel"}


def _norm(name: str) -> str:
    import re
    return re.sub(r"[-_.]+", "-", name).lower()


def _dist_closure(roots: list[str]) -> list:
    """As distribuições instaladas de `roots` e tudo o que elas pedem (sem extras), menos as do hub."""
    from importlib import metadata
    from packaging.requirements import Requirement
    out, todo = {}, list(roots)
    while todo:
        name = _norm(todo.pop())
        if name in out or name in HUB_DISTS:
            continue
        try:
            d = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        out[name] = d
        for r in d.requires or []:
            req = Requirement(r)
            if req.marker is not None and not req.marker.evaluate({"extra": ""}):
                continue
            todo.append(req.name)
    return list(out.values())


def _compiled(src: Path, rel: str) -> bytes | None:
    """Bytecode sem conferência de data (a data muda ao extrair o pacote). Vale para o mesmo Python do executável."""
    import importlib._bootstrap_external as ext
    from importlib.util import source_hash
    import warnings
    data = src.read_bytes()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            code = compile(data, rel, "exec", dont_inherit=True, optimize=0)
        return bytes(ext._code_to_hash_pyc(code, source_hash(data), False))
    except (SyntaxError, ValueError):
        return None


def build_libs(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    taken: set[str] = set()
    pkgs = []
    for key, spec in LIBS.items():
        dists = [d for d in _dist_closure(spec["roots"]) if _norm(d.metadata["Name"]) not in taken]
        taken.update(_norm(d.metadata["Name"]) for d in dists)
        man = {"key": key, "kind": "lib", "version": spec["version"], "requires": spec["requires"],
               "name": spec["name"], "dists": sorted(f"{d.metadata['Name']}=={d.version}" for d in dists)}
        pkg = out / f"{key}-{spec['version']}-{BUILD}.zip"
        with zipfile.ZipFile(pkg, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.writestr("manifest.json", json.dumps(man, ensure_ascii=False, indent=1))
            seen = set()
            for d in dists:
                for f in d.files or []:
                    rel = str(f).replace("\\", "/")
                    if rel.startswith("..") or "__pycache__" in rel or rel.endswith(".pyc"):
                        continue
                    src = Path(d.locate_file(f))
                    if rel in seen or not src.is_file():
                        continue
                    seen.add(rel)
                    z.write(src, "site/" + rel)
                    if rel.endswith(".py"):  # já compilado: a primeira abertura não compila milhares de arquivos
                        head, _, name = rel.rpartition("/")
                        pyc = _compiled(src, rel)
                        if pyc:
                            tag = sys.implementation.cache_tag
                            z.writestr(f"site/{head + '/' if head else ''}__pycache__/{name[:-3]}.{tag}.pyc", pyc)
        pkgs.append(pkg)
        print(key, len(dists), "bibliotecas", f"{pkg.stat().st_size / 1e6:.1f} MB")
    return pkgs


def build(key: str, out: Path) -> Path:
    man = json.loads((ROOT / "modules" / key / "manifest.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    pkg = out / f"{key}-{man['version']}.zip"
    with zipfile.ZipFile(pkg, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(man, ensure_ascii=False, indent=1))
        for rel in dev_files(key):
            z.write(ROOT / "src" / rel, rel)
    return pkg


def write_catalog(out: Path) -> Path:
    mods, libs = {}, {}
    for pkg in sorted(out.glob("*.zip")):
        with zipfile.ZipFile(pkg) as z:
            man = json.loads(z.read("manifest.json").decode("utf-8"))
        data = pkg.read_bytes()
        info = {k: man[k] for k in ("key", "kind", "version", "icon", "min_scope", "name", "desc", "requires", "beta")
                if k in man}
        entry = dict(info, url=pkg.name, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
        box = libs if man.get("kind") == "lib" else mods
        old = box.get(man["key"])
        if old is None or tuple(map(int, man["version"].split("."))) > tuple(map(int, old["version"].split("."))):
            box[man["key"]] = entry
    cat = out / "modules.json"
    cat.write_text(json.dumps({"modules": list(mods.values()), "libs": list(libs.values())}, ensure_ascii=False,
                              indent=1), encoding="utf-8")
    return cat


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--out", default=str(ROOT / "build" / "modules"))
    a = ap.parse_args()
    out = Path(a.out)
    if a.key == "libs":
        build_libs(out)
    else:
        print(build(a.key, out))
    cat = write_catalog(out)
    print(cat)

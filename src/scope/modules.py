"""Módulos do Scope: o programa é um hub e cada ferramenta pode ser um módulo baixado à parte.

Um módulo é um .zip com:
  manifest.json   {"key", "version", "icon", "entry": "scope.gui.x:Classe", "min_scope",
                   "name": {idioma: texto}, "desc": {idioma: texto}, "texts": {idioma: {chave: texto}},
                   opcionais: "pages": [{"key", "entry", "icon", "tab", "title", "desc", "files"}] (módulo com mais de uma
                   tela; tab/title/desc são chaves dos textos) e "link": "scope.x:funcao" (recebe {key: tela} e
                   liga as telas entre si)}
  scope/...       os arquivos do módulo, nos mesmos caminhos do pacote `scope` (ex.: scope/occlusion.py,
                  scope/gui/bite_view.py). Ao ativar, a pasta entra no __path__ de `scope` e dos subpacotes: os
                  imports relativos do código funcionam sem mudar nada, no código-fonte e no executável.

O catálogo (lista do que dá para baixar) é um JSON {"modules": [{manifest..., "url", "sha256", "size"}]}, em
CATALOG_URL ou no arquivo/endereço da variável SCOPE_MODULES_CATALOG. Os módulos instalados ficam em
%LOCALAPPDATA%/Scope/modules/<key>/ (fora da pasta do programa: a atualização do Scope não apaga).

Bibliotecas: o hub traz só a interface (Qt) e o Python; nada de cálculo nem de 3D. Cada módulo diz no manifesto
de que pacotes de bibliotecas precisa ("requires": ["lib-math", ...]). Um pacote de bibliotecas é um .zip com
manifest.json ({"key", "kind": "lib", "version", "requires"}) e site/ (as bibliotecas Python como ficam instaladas).
Ao baixar um módulo, entram junto só os pacotes que ainda não estão no computador (outro módulo já pode ter
trazido); ao remover, sai o pacote que nenhum módulo usa mais. Ficam em <módulos>/_libs/<key>/.

O Scope em si não traz ferramenta nenhuma. Um módulo cujo código está no projeto aparece sem instalar no modo de
desenvolvimento (rodando pelo código-fonte; ver `dev_mode`).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__

CATALOG_URL = "https://github.com/RodrigoCobo/scope-dental-tools/releases/download/modules/modules.json"
UA = f"Scope/{__version__} (modules)"


@dataclass
class Module:
    key: str
    icon: str = "cube"
    version: str = ""
    entry: str = ""  # "pacote.modulo:Classe" da tela do módulo
    pages: list = field(default_factory=list)  # telas, quando o módulo tem mais de uma (ver o início do arquivo)
    link: str = ""
    name: dict = field(default_factory=dict)
    desc: dict = field(default_factory=dict)
    texts: dict = field(default_factory=dict)
    min_scope: str = ""
    url: str = ""
    sha256: str = ""
    size: int = 0
    kind: str = "module"  # "module" (tela no hub) ou "lib" (pacote de bibliotecas usado por módulos)
    requires: list = field(default_factory=list)  # pacotes de bibliotecas (chaves "lib-...")
    beta: bool = False  # ainda em teste: etiqueta no canto do cartão
    dev: bool = False  # código no projeto, só no modo de desenvolvimento

    def label(self, lang: str) -> str:
        return self.name.get(lang) or self.name.get("en") or self.key

    def text(self, lang: str) -> str:
        return self.desc.get(lang) or self.desc.get("en") or ""

    def page_list(self) -> list["Page"]:
        """As telas do módulo (uma só, quando o manifesto não tem "pages")."""
        if not self.pages:
            return [Page(self, self.key, self.entry, self.icon)]
        return [Page(self, p["key"], p["entry"], p.get("icon") or self.icon, p.get("tab", ""), p.get("title", ""),
                     p.get("desc", ""), bool(p.get("files"))) for p in self.pages]

    @staticmethod
    def from_json(d: dict) -> "Module":
        keys = Module.__dataclass_fields__
        return Module(**{k: v for k, v in d.items() if k in keys})


@dataclass
class Page:
    """Uma tela de um módulo: vira uma aba e um cartão no início."""
    module: Module
    key: str
    entry: str
    icon: str
    tab_key: str = ""
    title_key: str = ""
    desc_key: str = ""
    files: bool = False  # recebe os arquivos abertos pelo Windows (duplo clique, "Abrir com")

    def _t(self, key: str, fallback: str) -> str:
        from .i18n import t
        return t(key) if key else fallback

    def tab(self, lang: str) -> str:
        return self._t(self.tab_key, self.module.label(lang))

    def title(self, lang: str) -> str:
        return self._t(self.title_key, self.module.label(lang))

    def desc(self, lang: str) -> str:
        return self._t(self.desc_key, self.module.text(lang))


# módulos cujo código está no projeto: o manifesto fica em modules/<key>/manifest.json (na raiz do projeto) e os
# arquivos, no próprio src/scope. Aparecem sem instalar no modo de desenvolvimento; tools/build_module.py faz o .zip.
PROJECT = Path(__file__).resolve().parents[2]
DEV_FILES = {
    "scanbody": ["scope/scanbody/*.py", "scope/restoration/__init__.py", "scope/restoration/implants.py",
                 "scope/gui/scanbody_view.py", "scope/gui/area_paint.py", "scope/gui/library_view.py"],
    "bite": ["scope/occlusion.py", "scope/heightmap.py", "scope/distance.py", "scope/analysis.py", "scope/views.py",
             "scope/bite_report.py", "scope/bitefit.py", "scope/scanbody_strip.py", "scope/gui/bite_view.py",
             "scope/gui/bite_paint.py", "scope/gui/bite_art.py", "scope/gui/art_dock.py", "scope/gui/art_ghost.py",
             "scope/articulator.py", "scope/jaw_record.py", "scope/registration.py", "scope/patient.py"],
    "implantbar": ["scope/implantbar.py", "scope/construction.py", "scope/gui/implantbar_view.py"],
}


def dev_files(key: str) -> list[str]:
    """Os arquivos do módulo `key` (caminhos a partir de src/), com os padrões já expandidos."""
    out = []
    for pat in DEV_FILES[key]:
        out += sorted(str(p.relative_to(PROJECT / "src")).replace("\\", "/") for p in (PROJECT / "src").glob(pat))
    return out


def _dev_modules() -> dict[str, Module]:
    out = {}
    for key in DEV_FILES:
        mf = PROJECT / "modules" / key / "manifest.json"
        if _there(mf):
            m = Module.from_json(json.loads(mf.read_text(encoding="utf-8")))
            m.dev = True
            out[key] = m
    return out


def dev_mode() -> bool:
    """Mostra os módulos do projeto sem instalar: rodando pelo código-fonte (com a pasta modules/ do projeto), com
    SCOPE_DEV=1 ou com a chave "modules/dev". SCOPE_DEV=0 desliga (para ver o hub como o usuário vê)."""
    env = os.environ.get("SCOPE_DEV")
    if env is not None:
        return env not in ("", "0")
    if not getattr(sys, "frozen", False) and (PROJECT / "modules").is_dir():
        return True
    try:
        from PySide6.QtCore import QSettings
        return str(QSettings("Scope", "Scope").value("modules/dev", "")).lower() in ("1", "true")
    except Exception:  # noqa: BLE001
        return False


_home: dict[str, Path] = {}  # pasta dos módulos já escolhida nesta execução


def _locked(d: Path) -> list[str]:
    """Módulos e bibliotecas de `d` que este usuário não consegue ler."""
    out = []
    for home in (d, d / "_libs"):
        try:
            items = [x for x in home.iterdir() if not x.name.startswith((".", "_"))]
        except OSError:
            continue
        for x in items:
            try:
                os.listdir(x)
                with open(x / "manifest.json", "rb"):
                    pass
            except PermissionError:
                out.append(x.name)
            except OSError:
                pass
    return out


def modules_dir() -> Path:
    """Pasta dos módulos. Se nela houver algo que este usuário não pode ler nem apagar (instalado por uma versão antiga
    aberta como administrador), usa outra ao lado, e o que faltar é baixado de novo (ver `repair`)."""
    base = os.environ.get("SCOPE_MODULES_DIR") or os.environ.get("LOCALAPPDATA") or str(Path.home() / ".scope")
    if base not in _home:
        first = Path(base) / ("modules" if os.environ.get("SCOPE_MODULES_DIR") else "Scope/modules")
        for d in (first, *(first.with_name(f"modules{k}") for k in range(2, 10))):
            d.mkdir(parents=True, exist_ok=True)
            if not _locked(d):
                break
        _home[base] = d
    return _home[base]


def _ver(s: str) -> tuple:
    import re
    return tuple(int(n) for n in re.findall(r"\d+", s or "")[:4]) or (0,)


def _there(f: Path) -> bool:
    """O arquivo existe e dá para ler? Sem permissão conta como não estar ali (não pode impedir o Scope de abrir)."""
    try:
        with open(f, "rb"):
            return True
    except OSError:
        return False


def _workdir() -> Path:
    """Pasta de trabalho ao lado dos módulos. Não é a temporária do Python: a dele só libera o dono, e o que sai dela
    leva a trava junto. Instalado como administrador, o módulo ficava ilegível para o usuário comum."""
    import uuid
    d = modules_dir() / f".tmp-{uuid.uuid4().hex[:8]}"
    d.mkdir()
    return d


def _clear(d: Path) -> None:
    if d.exists():
        shutil.rmtree(d)


def _unlock(d: Path) -> None:
    """Como administrador: devolve às pastas a permissão da pasta dos módulos, para o usuário comum também as ler."""
    import subprocess
    for x in [*d.iterdir(), *((d / "_libs").iterdir() if (d / "_libs").is_dir() else ())]:
        if x.name.startswith((".", "_")) or not x.is_dir():
            continue
        run = lambda *a, x=x: subprocess.run(  # noqa: E731
            ["icacls", str(x), *a], capture_output=True, text=True, errors="ignore",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        if "(I)" not in run():
            run("/reset", "/T", "/C", "/Q")


def repair(admin: bool = False) -> list[str]:
    """Ao abrir: limpa sobras e devolve os módulos que estavam instalados e este usuário não consegue ler."""
    d = modules_dir()
    if admin:
        try:
            _unlock(d)
        except OSError:
            pass
    for x in d.glob(".tmp-*"):
        shutil.rmtree(x, ignore_errors=True)
    lost, here = [], installed()
    for old in d.parent.glob("modules*"):
        if old == d or not old.is_dir():
            continue
        try:
            names = [x.name for x in old.iterdir() if x.is_dir() and not x.name.startswith((".", "_"))]
        except OSError:
            continue
        if old.name < d.name:  # a pasta travada: o que havia nela volta por download
            lost += [n for n in names if n not in here]
        else:  # a de reserva: a principal voltou a funcionar
            shutil.rmtree(old, ignore_errors=True)
    return lost


def broken(cat: list[Module]) -> list[Module]:
    """Módulos do catálogo que estão instalados mas sem as bibliotecas de que precisam."""
    here, libs, out = installed(), installed_libs(), []
    for m in cat:
        if m.key in here and any(k not in libs for k in _needed_libs(here[m.key], {x.key: x for x in cat if x.kind == "lib"})):
            out.append(m)
    return out


def libs_dir() -> Path:
    d = modules_dir() / "_libs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_dir(base: Path) -> dict[str, Module]:
    out = {}
    for d in sorted(base.iterdir()):
        mf = d / "manifest.json"
        if d.is_dir() and not d.name.startswith((".", "_")) and _there(mf):
            try:
                out[d.name] = Module.from_json(json.loads(mf.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                continue
    return out


def installed_libs() -> dict[str, Module]:
    return _read_dir(libs_dir())


def _needed_libs(m: Module, cat: dict[str, Module]) -> list[str]:
    """Os pacotes de bibliotecas de `m`, com os que eles mesmos pedem, na ordem de instalação."""
    out: list[str] = []

    def add(key: str):
        if key in out:
            return
        lib = cat.get(key) or installed_libs().get(key)
        for r in (lib.requires if lib else []):
            add(r)
        out.append(key)
    for r in m.requires:
        add(r)
    return out


def missing_libs(m: Module, cat: list[Module]) -> list[Module]:
    """Pacotes de bibliotecas que `m` precisa e que ainda não estão instalados (ou estão em versão antiga)."""
    libs = {x.key: x for x in cat if x.kind == "lib"}
    have = installed_libs()
    out = []
    for key in _needed_libs(m, libs):
        want = libs.get(key)
        here = have.get(key)
        if want is None:
            if here is None:
                raise ValueError(f"pacote de bibliotecas fora do catálogo: {key}")
            continue
        if here is None or _ver(want.version) > _ver(here.version):
            out.append(want)
    return out


def download_size(m: Module, cat: list[Module]) -> int:
    """Bytes a baixar para usar `m`: o módulo e os pacotes de bibliotecas que faltam."""
    try:
        return m.size + sum(x.size for x in missing_libs(m, cat))
    except ValueError:
        return m.size


# ---------- instalados ----------
def installed() -> dict[str, Module]:
    out = {}
    for d in sorted(modules_dir().iterdir()):
        if d.name.startswith((".", "_")):  # .pending: atualizações da próxima abertura; _libs: bibliotecas
            continue
        mf = d / "manifest.json"
        if d.is_dir() and _there(mf):
            try:
                out[d.name] = Module.from_json(json.loads(mf.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                continue
    return out


def available() -> list[Module]:
    """O que aparece no início: os instalados e (no modo de desenvolvimento) os do projeto, que ganham do instalado
    quando são mais novos (os arquivos já seriam os do projeto; sem isto, os textos viriam do instalado)."""
    mods = installed()
    if dev_mode():
        for k, m in _dev_modules().items():
            if k not in mods or _ver(m.version) > _ver(mods[k].version):
                mods[k] = m
    return list(mods.values())


def enabled(key: str) -> bool:
    return any(m.key == key for m in available())


# ---------- catálogo, instalar, remover ----------
def catalog(timeout: float = 8.0) -> list[Module]:
    """Módulos que dá para baixar. Sem rede ou sem catálogo: lista vazia."""
    src = os.environ.get("SCOPE_MODULES_CATALOG") or CATALOG_URL
    try:
        if "://" in src:
            req = urllib.request.Request(src, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            base = src.rsplit("/", 1)[0]
        else:
            data = json.loads(Path(src).read_text(encoding="utf-8"))
            base = str(Path(src).parent)
    except (OSError, ValueError):
        return []
    out = []
    for d in data.get("modules", []) + data.get("libs", []):
        m = Module.from_json(d)
        if m.url and "://" not in m.url and not Path(m.url).is_absolute():
            m.url = f"{base}/{m.url}" if "://" in base else str(Path(base) / m.url)
        if not m.min_scope or _ver(m.min_scope) <= _ver(__version__):
            out.append(m)
    return out


def _fetch(url: str, dest: Path, progress=None) -> None:
    if "://" not in url:
        shutil.copyfile(url, dest)
        return
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while chunk := r.read(1 << 16):
            fh.write(chunk)
            got += len(chunk)
            if progress and total:
                progress(got / total)


def apply_pending() -> list[str]:
    """Põe no lugar as atualizações baixadas enquanto o módulo estava aberto. Chamar ao abrir o Scope, antes de
    carregar o código de qualquer módulo."""
    pend = modules_dir() / ".pending"
    done = []
    if not pend.is_dir():
        return done
    items = [(d, libs_dir() / d.name) for d in sorted((pend / "_libs").iterdir())] if (pend / "_libs").is_dir() else []
    items += [(d, modules_dir() / d.name) for d in sorted(pend.iterdir()) if d.name != "_libs"]
    for d, dest in items:
        if not _there(d / "manifest.json"):
            shutil.rmtree(d, ignore_errors=True)
            continue
        try:
            _clear(dest)
            shutil.move(str(d), str(dest))
            done.append(d.name)
        except OSError:
            continue  # algo segurando os arquivos: tenta de novo na próxima vez
    return done


def updates(cat: list[Module]) -> dict[str, Module]:
    """Módulos instalados que têm versão nova no catálogo (e ainda não foram baixados para a próxima abertura)."""
    inst = installed()
    pend = modules_dir() / ".pending"
    out = {}
    for m in cat:
        here = inst.get(m.key)
        if here is None or _ver(m.version) <= _ver(here.version):
            continue
        mf = pend / m.key / "manifest.json"
        if _there(mf):
            try:
                if _ver(json.loads(mf.read_text(encoding="utf-8")).get("version", "")) >= _ver(m.version):
                    continue
            except (OSError, ValueError):
                pass
        out[m.key] = m
    return out


def install(m: Module, progress=None, staged: bool = False, cat: list[Module] | None = None) -> Module:
    """Baixa, confere o SHA-256 e instala (troca a versão anterior, se houver), antes os pacotes de bibliotecas que
    faltam (os que outro módulo já trouxe não baixam de novo). `staged`: o módulo está em uso, então a versão nova
    fica em .pending e entra na próxima abertura do Scope (`apply_pending`). `cat`: o catálogo (sem ele, é lido)."""
    if m.requires:
        libs = missing_libs(m, cat if cat is not None else catalog())
    else:
        libs = []
    total = sum(max(1, x.size) for x in libs) + max(1, m.size)
    done = 0

    def part(size):
        if progress is None:
            return None
        return lambda f: progress((done + f * size) / total)

    for lib in libs:
        busy = staged or lib.key in _active_libs
        _install_pkg(lib, part(max(1, lib.size)), staged=busy)
        done += max(1, lib.size)
    return _install_pkg(m, part(max(1, m.size)), staged=staged)


def _install_pkg(m: Module, progress=None, staged: bool = False) -> Module:
    is_lib = m.kind == "lib"
    allowed = "site/" if is_lib else "scope/"
    tmp = _workdir()
    try:
        pkg = tmp / f"{m.key}.zip"
        _fetch(m.url, pkg, progress)
        if m.sha256:
            h = hashlib.sha256(pkg.read_bytes()).hexdigest()
            if h.lower() != m.sha256.lower():
                raise ValueError(f"pacote do módulo corrompido ({m.key})")
        out = tmp / "x"
        with zipfile.ZipFile(pkg) as z:
            for info in z.infolist():  # sem sair da pasta (zip-slip) e só dentro de scope/
                target = (out / info.filename).resolve()
                if not str(target).startswith(str(out.resolve())):
                    raise ValueError(f"caminho inválido no pacote: {info.filename}")
                if info.filename != "manifest.json" and not info.filename.startswith(allowed):
                    raise ValueError(f"arquivo fora do lugar no pacote: {info.filename}")
            z.extractall(out)
        man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if man.get("key") != m.key:
            raise ValueError("o pacote não é deste módulo")
        home = "_libs/" if is_lib else ""
        dest = modules_dir() / (f".pending/{home}{m.key}" if staged else f"{home}{m.key}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        _clear(dest)
        shutil.move(str(out), str(dest))
        return Module.from_json(man)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def uninstall(key: str) -> None:
    for d in (modules_dir() / key, modules_dir() / ".pending" / key):
        _clear(d)
    prune_libs()


def prune_libs() -> list[str]:
    """Apaga os pacotes de bibliotecas que nenhum módulo instalado usa mais (e os que estão em uso agora ficam:
    os arquivos estão abertos; saem na próxima vez)."""
    libs = installed_libs()
    keep: set[str] = set()
    for m in installed().values():
        keep.update(_needed_libs(m, libs))
    gone = []
    for key in libs:
        if key in keep or key in _active_libs:
            continue
        try:
            shutil.rmtree(libs_dir() / key)
            gone.append(key)
        except OSError:
            pass
    return gone


# ---------- carregar ----------
_active: set[str] = set()
_active_libs: set[str] = set()


def use_lib_path(site: str) -> None:
    """Põe uma pasta de bibliotecas no caminho de import (e das DLLs que vêm nela). Também chamado pelos processos
    paralelos, pela variável SCOPE_LIB_PATHS (ver `scope._module_paths`)."""
    if site not in sys.path:
        sys.path.insert(0, site)
    if hasattr(os, "add_dll_directory"):
        for d in [Path(site), *Path(site).glob("*.libs"), *Path(site).glob("*/.libs")]:
            try:
                os.add_dll_directory(str(d))
            except OSError:
                pass


def _activate_libs(m: Module) -> None:
    libs = installed_libs()
    for key in _needed_libs(m, libs):
        if key in _active_libs or key not in libs:
            continue  # fora do disco: no modo de desenvolvimento as bibliotecas já estão no Python
        site = str(libs_dir() / key / "site")
        use_lib_path(site)
        paths = [x for x in os.environ.get("SCOPE_LIB_PATHS", "").split(os.pathsep) if x]
        if site not in paths:
            os.environ["SCOPE_LIB_PATHS"] = os.pathsep.join([*paths, site])
        _active_libs.add(key)
    importlib.invalidate_caches()


def activate(m: Module) -> None:
    """Põe os arquivos do módulo instalado no caminho de import de `scope` e junta os textos dele aos idiomas."""
    if m.key in _active:
        return
    if not m.dev:
        _activate_libs(m)
        root = modules_dir() / m.key / "scope"
        for sub in [root] + [p for p in root.rglob("*") if p.is_dir() and p.name != "__pycache__"]:
            pkg = ".".join(["scope", *sub.relative_to(root).parts])
            try:
                mod = importlib.import_module(pkg)
            except ImportError:
                continue  # subpacote que só existe no módulo: os imports normais acham pela pasta pai
            if str(sub) not in list(getattr(mod, "__path__", [])):
                mod.__path__.append(str(sub))
        importlib.invalidate_caches()
        paths = [x for x in os.environ.get("SCOPE_MODULE_PATHS", "").split(os.pathsep) if x]
        if str(root) not in paths:  # para os processos paralelos (ver scope._module_paths)
            os.environ["SCOPE_MODULE_PATHS"] = os.pathsep.join([*paths, str(root)])
    if m.texts:
        from . import i18n
        for lang, tx in m.texts.items():
            i18n.STR.setdefault(lang, {}).update(tx)
    _active.add(m.key)


def _attr(spec: str):
    mod_name, _, name = spec.partition(":")
    return getattr(importlib.import_module(mod_name), name)


def view_class(m: Module, page: Page | None = None):
    """A classe de uma tela do módulo (QWidget com o sinal `back`); sem `page`, a primeira."""
    activate(m)
    return _attr((page or m.page_list()[0]).entry)


def link(m: Module, views: dict) -> None:
    """Liga as telas do módulo entre si (o "link" do manifesto), se ele tiver."""
    if m.link:
        _attr(m.link)(views)


def get(key: str) -> Module | None:
    return next((m for m in available() if m.key == key), None)


if __name__ == "__main__" and len(sys.argv) > 1:  # python -m scope.modules list|catalog
    if sys.argv[1] == "list":
        for m in available():
            print(m.key, m.version, "(projeto)" if m.dev else "(instalado)")
    elif sys.argv[1] == "catalog":
        for m in catalog():
            print(m.key, m.version, m.url)

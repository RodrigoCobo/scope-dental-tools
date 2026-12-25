"""Hub de módulos: pacote, catálogo, instalar, conferir o pacote e remover (sem rede)."""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scope.modules import DEV_FILES, dev_files

ROOT = Path(__file__).resolve().parents[1]


def _fake_lib(out: Path, key: str, requires=()):
    """Pacote de bibliotecas de mentira (o de verdade tem ~100 MB): um .py dentro de site/."""
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / f"{key}-1.0.0.zip", "w") as z:
        z.writestr("manifest.json", json.dumps({"key": key, "kind": "lib", "version": "1.0.0",
                                                "requires": list(requires)}))
        z.writestr(f"site/fake_{key.replace('-', '_')}.py", "OK = True\n")


def _catalog(out: Path):
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        from build_module import write_catalog
    finally:
        sys.path.pop(0)
    write_catalog(out)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    out = tmp_path / "build"
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_module.py"), "bite", "--out", str(out)], check=True,
                   capture_output=True)
    _fake_lib(out, "lib-math"); _fake_lib(out, "lib-mesh", ["lib-math"]); _fake_lib(out, "lib-3d", ["lib-math"])
    _catalog(out)
    monkeypatch.setenv("SCOPE_MODULES_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("SCOPE_MODULES_CATALOG", str(out / "modules.json"))
    monkeypatch.delenv("SCOPE_DEV", raising=False)
    from scope import modules
    monkeypatch.setattr(modules, "dev_mode", lambda: False)
    monkeypatch.setattr(modules, "_home", {})
    return out, modules


def test_install_and_remove_a_module(hub):
    out, modules = hub
    assert modules.available() == []  # o hub sozinho não traz ferramenta nenhuma
    cat = modules.catalog()
    mods = [m for m in cat if m.kind == "module"]
    assert [m.key for m in mods] == ["bite"] and mods[0].sha256 and mods[0].size > 0
    with zipfile.ZipFile(Path(mods[0].url)) as z:
        names = set(z.namelist())
    assert {"manifest.json", "scope/occlusion.py", "scope/gui/bite_view.py"} <= names
    m = modules.install(mods[0], cat=cat)
    assert m.key == "bite" and "bite" in [x.key for x in modules.available()]
    man = json.loads((modules.modules_dir() / "bite" / "manifest.json").read_text(encoding="utf-8"))
    langs = set(man["texts"])
    from scope import i18n
    assert langs == set(i18n.LANGUAGES)  # o módulo traz os textos em todos os idiomas do Scope
    base = set(man["texts"]["en"])
    assert all(set(tx) == base for tx in man["texts"].values())
    modules.uninstall("bite")
    assert modules.available() == []


def test_a_tampered_package_is_refused(hub, tmp_path):
    out, modules = hub
    m = next(x for x in modules.catalog() if x.key == "bite")
    m.requires = []
    m.sha256 = hashlib.sha256(b"outro").hexdigest()
    with pytest.raises(ValueError):
        modules.install(m)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("manifest.json", json.dumps({"key": "bite", "version": "9"}))
        z.writestr("../fora.py", "x = 1")
    m.url, m.sha256 = str(bad), ""
    with pytest.raises(ValueError):
        modules.install(m)
    assert "bite" not in modules.installed()


def test_libraries_come_with_the_module_and_are_shared(hub, monkeypatch):
    """O hub não traz bibliotecas: o primeiro módulo baixa os pacotes que pede; o segundo, que pede os mesmos, não
    baixa nada de novo; o pacote sai quando nenhum módulo usa mais."""
    out, modules = hub
    import shutil
    man = json.loads((ROOT / "modules" / "bite" / "manifest.json").read_text(encoding="utf-8"))
    other = dict(man, key="other", name={"en": "Other"})
    with zipfile.ZipFile(out / "other-0.2.0.zip", "w") as z:
        z.writestr("manifest.json", json.dumps(other))
        z.writestr("scope/other_tool.py", "X = 1\n")
    _catalog(out)
    cat = modules.catalog()
    c = {m.key: m for m in cat}
    assert c["bite"].requires and set(c["bite"].requires) <= {m.key for m in cat if m.kind == "lib"}
    assert {x.key for x in modules.missing_libs(c["bite"], cat)} == {"lib-math", "lib-mesh", "lib-3d"}
    assert modules.download_size(c["bite"], cat) > c["bite"].size
    modules.install(c["bite"], cat=cat)
    assert set(modules.installed_libs()) == {"lib-math", "lib-mesh", "lib-3d"}
    # o segundo módulo pede as mesmas bibliotecas: baixa só ele
    assert modules.missing_libs(c["other"], cat) == []
    assert modules.download_size(c["other"], cat) == c["other"].size
    calls = []
    real = modules._install_pkg
    monkeypatch.setattr(modules, "_install_pkg", lambda m, *a, **k: (calls.append(m.key), real(m, *a, **k))[1])
    modules.install(c["other"], cat=cat)
    assert calls == ["other"]
    # ativar põe as bibliotecas baixadas no caminho de import
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(modules, "_active_libs", set())
    monkeypatch.setattr(modules, "_active", set())
    modules.activate(modules.installed()["other"])
    import importlib
    assert importlib.import_module("fake_lib_math").OK
    modules._active_libs.clear()  # (no programa, saem na próxima abertura)
    modules.uninstall("bite")
    assert set(modules.installed_libs()) == {"lib-math", "lib-mesh", "lib-3d"}  # o outro ainda usa
    modules.uninstall("other")
    assert modules.installed_libs() == {} and modules.installed() == {}
    sys.modules.pop("fake_lib_math", None)
    shutil.rmtree(out / "x", ignore_errors=True)


def test_updating_a_module_keeps_the_libraries(hub, tmp_path, monkeypatch):
    """Atualizar um módulo troca só o código dele: os pacotes de bibliotecas baixados e as bibliotecas de scanbody
    que o usuário importou (em Documentos) continuam."""
    out, modules = hub
    cat = modules.catalog()
    bite = next(m for m in cat if m.key == "bite")
    modules.install(bite, cat=cat)
    marker = modules.libs_dir() / "lib-3d" / "site" / "fake_lib_3d.py"
    assert marker.exists()
    docs = tmp_path / "home" / "Documents" / "Scope Bibliotecas" / "Scanbodies" / "Marca" / "sb.stl"
    docs.parent.mkdir(parents=True); docs.write_text("solid x\nendsolid x\n")
    newer = json.loads((ROOT / "modules" / "bite" / "manifest.json").read_text(encoding="utf-8"))
    newer["version"] = "9.0.0"
    with zipfile.ZipFile(out / "bite-9.0.0.zip", "w") as z:
        z.writestr("manifest.json", json.dumps(newer))
        z.writestr("scope/occlusion.py", "NEW = True\n")
    _catalog(out)
    cat = modules.catalog()
    up = modules.updates(cat)
    assert up["bite"].version == "9.0.0"
    modules.install(up["bite"], cat=cat)
    assert modules.installed()["bite"].version == "9.0.0"
    assert marker.exists() and set(modules.installed_libs()) == {"lib-math", "lib-mesh", "lib-3d"}
    assert docs.exists()
    # a pasta das bibliotecas de scanbody não depende de onde o módulo está instalado
    from scope.scanbody import library
    monkeypatch.setattr(library.Path, "home", staticmethod(lambda: tmp_path / "home"))
    monkeypatch.delenv("SCOPE_SCANBODIES", raising=False)
    monkeypatch.setattr(library, "__file__", str(modules.modules_dir() / "scanbody" / "scope" / "scanbody" / "library.py"))
    assert library.default_root() == docs.parent.parent


@pytest.mark.parametrize("key", ["scanbody", "bite"])
def test_project_modules_are_complete(key):
    """Cada módulo do projeto: textos em todos os idiomas, as chaves que as telas usam e as telas existem."""
    from scope import i18n, modules
    man = json.loads((ROOT / "modules" / key / "manifest.json").read_text(encoding="utf-8"))
    assert set(man["texts"]) == set(i18n.LANGUAGES) == set(man["name"]) == set(man["desc"])
    base = set(man["texts"]["en"])
    assert all(set(tx) == base for tx in man["texts"].values())
    m = modules.Module.from_json(man)
    for pg in m.page_list():
        mod_name = pg.entry.partition(":")[0]
        assert (ROOT / "src" / (mod_name.replace(".", "/") + ".py")).exists()
        for k in (pg.tab_key, pg.title_key, pg.desc_key):
            assert not k or k in base
    files = modules.dev_files(key)
    assert files and all((ROOT / "src" / f).exists() for f in files)
    # nenhum texto do módulo ficou no hub, nem falta
    import re
    used = set()
    for f in files:
        used |= set(re.findall(r"""\bt\(\s*["']([^"']+)["']""", (ROOT / "src" / f).read_text(encoding="utf-8")))
    used = {k for k in used if not k.endswith(".")}  # t("fam." + nome): prefixo, não chave
    ns: dict = {}  # os textos do próprio hub, lidos do arquivo (i18n.STR já pode ter os de módulos ativados)
    exec((ROOT / "src" / "scope" / "i18n.py").read_text(encoding="utf-8"), ns)
    hub = set(ns["STR"]["en"])
    assert used <= base | hub, sorted(used - base - hub)
    assert not (base & hub), sorted(base & hub)  # o módulo não redefine textos do hub


@pytest.mark.skipif(sys.platform != "win32", reason="permissões do Windows")
def test_a_locked_module_does_not_stop_the_hub_and_is_replaced(hub):
    """Instalado como administrador por uma versão antiga: a pasta não deixa o usuário comum ler, renomear nem apagar."""
    _out, modules = hub
    def icacls(*a):
        return subprocess.run(["icacls", *map(str, a)], capture_output=True, text=True, errors="ignore").stdout
    cat = modules.catalog()
    bite = next(m for m in cat if m.key == "bite")
    modules.install(bite, cat=cat)
    first = modules.modules_dir()
    d = first / "bite"
    assert "(I)" in icacls(d)  # o que é instalado herda a permissão da pasta dos módulos
    icacls(d, "/inheritance:r", "/grant:r", "*S-1-5-18:(OI)(CI)F", "*S-1-3-4:(OI)(CI)(RC,WDAC)")
    try:
        with pytest.raises(PermissionError):
            (d / "manifest.json").read_text()
        modules._home.clear()  # o programa abre de novo
        assert modules.available() == [] and modules.repair() == ["bite"]
        assert modules.modules_dir().name == "modules2"
        modules.install(bite, cat=cat)
        assert [m.key for m in modules.available()] == ["bite"] and modules.repair() == []
        modules._home.clear()
        assert [m.key for m in modules.available()] == ["bite"]
        # aberto como administrador, a pasta antiga volta a valer e a de reserva sai
        modules._home.clear(); modules._home[__import__("os").environ["SCOPE_MODULES_DIR"]] = first
        modules.repair(admin=True)
        assert "(I)" in icacls(d) and (d / "manifest.json").exists() and not first.with_name("modules2").exists()
    finally:
        icacls(d, "/reset", "/T"); icacls(d, "/reset", "/T")


def test_a_module_without_its_libraries_is_found(hub):
    _out, modules = hub
    import shutil
    cat = modules.catalog()
    modules.install(next(m for m in cat if m.key == "bite"), cat=cat)
    assert modules.broken(cat) == []
    shutil.rmtree(modules.libs_dir() / "lib-math")
    assert [m.key for m in modules.broken(cat)] == ["bite"]


@pytest.mark.skipif(sys.platform != "win32", reason="mensagens do Windows")
def test_files_dropped_on_an_administrator_window_reach_the_screen(tmp_path):
    """O Windows manda WM_DROPFILES; a tela recebe o mesmo evento de soltar de sempre, até numa janela filha."""
    code = r'''
import ctypes, struct, sys
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from scope.gui.admin_drop import AdminDrop
app = QApplication([]); got = []
class W(QWidget):
    def dragEnterEvent(self, e): e.acceptProposedAction()
    def dropEvent(self, e): got.extend(u.toLocalFile() for u in e.mimeData().urls())
keep = AdminDrop(app)
w = W(); w.setAcceptDrops(True); w.resize(500, 400)
kid = QWidget(); kid.setAttribute(Qt.WA_NativeWindow); QVBoxLayout(w).addWidget(kid)
w.setWindowFlag(Qt.WindowStaysOnTopHint); w.show()
def send():
    app.widgetAt = None
    import scope.gui.admin_drop as d
    d.QApplication.widgetAt = staticmethod(lambda p: kid)
    data = struct.pack("<IiiII", 20, 5, 5, 0, 1) + "C:/a b/lib.rar|C:/x.zip||".replace("|", chr(0)).encode("utf-16-le")
    k = ctypes.windll.kernel32; k.GlobalAlloc.restype = k.GlobalLock.restype = ctypes.c_void_p
    k.GlobalLock.argtypes = k.GlobalUnlock.argtypes = [ctypes.c_void_p]
    h = k.GlobalAlloc(0x42, len(data)); p = k.GlobalLock(h); ctypes.memmove(p, data, len(data)); k.GlobalUnlock(h)
    style = [ctypes.windll.user32.GetWindowLongW(int(x.winId()), -20) & 0x10 for x in (w, kid)]
    assert all(style), style
    ctypes.windll.user32.PostMessageW(ctypes.c_void_p(int(kid.winId())), 0x233, ctypes.c_void_p(h), None)
QTimer.singleShot(400, send); QTimer.singleShot(1200, app.quit); app.exec()
print(got); sys.exit(got != ["C:/a b/lib.rar", "C:/x.zip"])
'''
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**__import__("os").environ, "QT_QPA_PLATFORM": "windows", "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0, r.stdout + r.stderr


# código comum que vai dentro do Scope, além do que o hub importa
SHARED = {"scope/colors.py", "scope/meshes.py"}


def _imports(rel: str) -> set[str]:
    """Arquivos de scope que `rel` importa, também dentro das funções."""
    import ast
    src, pkg, out = ROOT / "src", rel.split("/")[:-1], set()
    for n in ast.walk(ast.parse((src / rel).read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").startswith("scope")):
            base = pkg[:len(pkg) - n.level + 1] if n.level else []
            base = base + (n.module.split(".") if n.module else [])
            for name in [None, *(a.name for a in n.names)]:
                p = "/".join(base + ([name] if name else []))
                out |= {c for c in (p + ".py", p + "/__init__.py") if (src / c).is_file()}
    return out


def _reach(start) -> set[str]:
    seen, todo = set(), list(start)
    while todo:
        f = todo.pop()
        if f not in seen:
            seen.add(f)
            todo += _imports(f)
    return seen


@pytest.mark.parametrize("key", sorted(DEV_FILES))
def test_package_has_every_file_it_needs(key):
    """Cada módulo funciona sozinho: o que ele importa vai no pacote dele ou já está no Scope."""
    own = set(dev_files(key))
    hub = _reach(["scope/gui/scanbody_app.py"]) | SHARED
    assert not hub & own
    assert not _reach(own) - own - hub

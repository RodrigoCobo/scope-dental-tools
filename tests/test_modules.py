"""Hub de módulos: pacote, catálogo, instalar, conferir o pacote e remover (sem rede)."""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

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

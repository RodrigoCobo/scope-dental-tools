# PyInstaller: gera dist/Scope Scanbody/ com "Scope Scanbody.exe": o hub, sem ferramentas (elas são módulos baixados).
# Uso: pyinstaller packaging/scope_scanbody.spec --noconfirm
from PyInstaller.utils.hooks import collect_submodules

HERE = SPECPATH
# O hub é puro: só a interface (Qt) e o Python. As bibliotecas de cálculo e 3D (numpy, scipy, VTK, pyvista...)
# vêm nos pacotes de bibliotecas que os módulos baixam (ver scope/modules.py). Como elas são carregadas de fora do
# executável, o Python dele vai com a biblioteca padrão inteira (o que elas importarem tem de estar aqui).
import sys
_skip = {"tkinter", "_tkinter", "idlelib", "test", "turtledemo", "turtle", "ensurepip", "lib2to3", "pydoc_data",
         "curses", "_curses", "readline", "venv", "antigravity", "this"}
hidden = []
for _name in sorted(sys.stdlib_module_names - _skip):
    if _name.startswith("_") and _name not in ("__future__",):
        hidden.append(_name)
        continue
    try:
        hidden += collect_submodules(_name, filter=lambda n: ".test" not in n and "tests" not in n)
    except Exception:
        hidden.append(_name)
# partes do Qt que as bibliotecas 3D usam (a janela 3D dentro da tela)
hidden += ["PySide6.QtSvg", "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets", "PySide6.QtPrintSupport"]
# o código das ferramentas fica fora do executável: vem nos módulos baixados
# (a lista sai dos arquivos de cada módulo, scope/modules.py DEV_FILES: o que estiver lá não pode ir no hub, ou a cópia
# do hub passaria na frente da versão baixada)
sys.path.insert(0, f"{HERE}/../src")
from scope.modules import DEV_FILES, dev_files  # noqa: E402
excludes_scope = sorted({f[:-3].replace("/", ".").removesuffix(".__init__") for k in DEV_FILES for f in dev_files(k)})
heavy = ["numpy", "scipy", "vtk", "vtkmodules", "pyvista", "pyvistaqt", "trimesh", "matplotlib", "PIL", "networkx",
         "rtree", "shapely", "qtpy", "scooby", "pooch", "contourpy", "kiwisolver", "fontTools", "requests"]
excludes = heavy + [
    "tkinter", "IPython", "jupyter", "notebook", "pytest", "skimage", "manifold3d", "pyacvd",
    "torch", "torchvision", "torchaudio", "sympy",  # instalados no ambiente para outras partes; a troca não usa
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml",
    "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs",
]
# o código compartilhado do Scope que só os módulos usam (malhas, cores, telas e widgets comuns) vai no hub; o código
# das ferramentas, não. Só entram os arquivos .py: as bibliotecas que eles importam vêm com os módulos
_tool = tuple(excludes_scope)
hidden += collect_submodules("scope", filter=lambda n: not n.startswith(_tool))
a = Analysis([f"{HERE}/scope_scanbody_gui.py"], pathex=[f"{HERE}/../src"], hiddenimports=hidden, excludes=excludes + excludes_scope,
             datas=[(f"{HERE}/../src/scope/gui/assets/logo.png", "scope/gui/assets"),
                    (f"{HERE}/scope.ico", "scope/gui/assets"),
                    (f"{HERE}/../src/scope/gui/assets/fonts", "scope/gui/assets/fonts"),
                    (f"{HERE}/../src/scope/gui/assets/icons", "scope/gui/assets/icons")])
exe = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name="Scope Scanbody", console=False,
          icon=f"{HERE}/scope.ico", upx=False)
COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="Scope Scanbody")

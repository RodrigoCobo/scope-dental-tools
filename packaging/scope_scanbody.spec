# PyInstaller: gera dist/Scope Scanbody/ com "Scope Scanbody.exe" (só o módulo de troca de scanbody).
# Uso: pyinstaller packaging/scope_scanbody.spec --noconfirm
from PyInstaller.utils.hooks import collect_submodules

HERE = SPECPATH
hidden = collect_submodules("vtkmodules") + ["pyvistaqt", "PySide6.QtSvg", "scipy.spatial.transform._rotation_groups",
                                              "scipy.special._cdflib"]
excludes = [
    "tkinter", "IPython", "jupyter", "notebook", "pytest", "skimage", "manifold3d", "pyacvd",
    "torch", "torchvision", "torchaudio", "sympy",  # instalados no ambiente para outras partes; a troca não usa
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml",
    "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs",
]
a = Analysis([f"{HERE}/scope_scanbody_gui.py"], pathex=[f"{HERE}/../src"], hiddenimports=hidden, excludes=excludes,
             datas=[(f"{HERE}/../src/scope/gui/assets/logo.png", "scope/gui/assets"),
                    (f"{HERE}/scope.ico", "scope/gui/assets"),
                    (f"{HERE}/../src/scope/gui/assets/fonts", "scope/gui/assets/fonts"),
                    (f"{HERE}/../src/scope/gui/assets/icons", "scope/gui/assets/icons")])
exe = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name="Scope Scanbody", console=False,
          icon=f"{HERE}/scope.ico", upx=False)
COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="Scope Scanbody")

"""Atualização automática pelas Releases do GitHub.

Ao abrir, o programa consulta a última release de `REPO`. Se a versão (tag `vX.Y.Z`) for maior que a instalada, a
tela mostra um aviso com "Atualizar" e "Mais tarde". "Atualizar" baixa o pacote da release (um .zip com a pasta do
programa, ou um instalador .exe), fecha o programa, troca os arquivos e abre a versão nova.

Como publicar uma versão:
  1. Aumente `__version__` em src/scope/__init__.py (ex.: 0.2.0) e gere o executável (packaging/scope_scanbody.spec).
  2. Gere o instalador: packaging/installer/build.ps1 (sai em build/installer/Scope-Setup-<versão>.exe).
  3. No GitHub: Releases → Draft a new release → tag v0.2.0 → anexe o Scope-Setup-*.exe → Publish.
     (O instalador .exe tem prioridade; um .zip da pasta do programa também funciona.)

Observação: a consulta é anônima. Com o repositório PRIVADO o GitHub não mostra as releases para quem não está
logado, então os programas instalados não enxergam a atualização. Use um repositório público para as releases
(pode ser um só para os executáveis, sem o código) e ajuste `REPO`, ou torne o repositório público.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import __version__

REPO = os.environ.get("SCOPE_UPDATE_REPO", "RodrigoCobo/scope-dental-tools")
API = f"https://api.github.com/repos/{REPO}/releases/latest"
UA = f"Scope/{__version__} (updater)"


@dataclass
class Update:
    version: str
    notes: str
    url: str  # arquivo para baixar
    name: str
    page: str


def _ver(s: str) -> tuple:
    nums = re.findall(r"\d+", s or "")
    return tuple(int(n) for n in nums[:4]) or (0,)


def is_newer(remote: str, local: str = __version__) -> bool:
    return _ver(remote) > _ver(local)


def frozen() -> bool:
    """True no executável (PyInstaller). Rodando do código, só avisa (não troca arquivos)."""
    return bool(getattr(sys, "frozen", False))


def check(timeout: float = 8.0) -> Update | None:
    """A última release, se for mais nova que esta versão e tiver um pacote para Windows. Sem rede: None."""
    req = urllib.request.Request(API, headers={"User-Agent": UA, "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    tag = data.get("tag_name") or ""
    if data.get("draft") or data.get("prerelease") or not is_newer(tag):
        return None
    assets = data.get("assets") or []
    pick = next((a for a in assets if a.get("name", "").lower().endswith(".exe")), None) or \
        next((a for a in assets if a.get("name", "").lower().endswith(".zip")), None)
    if pick is None:
        return None
    return Update(tag.lstrip("vV"), data.get("body") or "", pick["browser_download_url"], pick["name"],
                  data.get("html_url") or f"https://github.com/{REPO}/releases")


def download(up: Update, progress=None) -> Path:
    """Baixa o pacote para uma pasta temporária. `progress(fração)` é chamado durante o download."""
    dest = Path(tempfile.mkdtemp(prefix="scope_update_")) / up.name
    req = urllib.request.Request(up.url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while chunk := r.read(1 << 16):
            fh.write(chunk)
            got += len(chunk)
            if progress and total:
                progress(got / total)
    return dest


def _clean_env() -> dict:
    """Ambiente para a versão nova: sem a escala de tela escolhida por esta sessão (a nova escolhe a dela)."""
    env = dict(os.environ)
    env.pop("QT_SCALE_FACTOR", None)
    return env


def _app_dir() -> Path:
    return Path(sys.executable).resolve().parent


def install_and_restart(pkg: Path) -> None:
    """Instala o pacote baixado e reabre o programa. Chame e em seguida feche o programa (o script espera ele sair).

    - .exe: roda o instalador (modo silencioso do Inno Setup/NSIS) e ele cuida do resto.
    - .zip: extrai e, quando este processo terminar, copia por cima da pasta do programa e abre o executável novo.
      Os arquivos do usuário (bibliotecas em Documentos, configurações) não ficam nessa pasta e não são tocados.
    """
    if pkg.suffix.lower() == ".exe":
        subprocess.Popen([str(pkg), "/SILENT", "/SP-", "/NORESTART", "/SUPPRESSMSGBOXES", "/CLOSEAPPLICATIONS"],
                         close_fds=True, env=_clean_env())
        return
    src = pkg.parent / "novo"
    with zipfile.ZipFile(pkg) as z:
        for m in z.infolist():  # sem sair da pasta (zip-slip)
            target = (src / m.filename).resolve()
            if not str(target).startswith(str(src.resolve())):
                raise ValueError(f"caminho inválido no pacote: {m.filename}")
        z.extractall(src)
    # o zip pode ter a pasta do programa dentro: usa a que tem o executável
    exe_name = Path(sys.executable).name
    hits = list(src.rglob(exe_name))
    root = hits[0].parent if hits else src
    app = _app_dir()
    script = pkg.parent / "atualizar.cmd"
    script.write_text(
        "@echo off\r\n"
        f"set PID={os.getpid()}\r\n"
        ":espera\r\n"
        'tasklist /FI "PID eq %PID%" 2>nul | find "%PID%" >nul && (timeout /t 1 /nobreak >nul & goto espera)\r\n'
        f'robocopy "{root}" "{app}" /E /R:3 /W:1 /NFL /NDL /NJH /NJS >nul\r\n'
        f'start "" "{app / exe_name}"\r\n',
        encoding="mbcs" if sys.platform == "win32" else "utf-8")
    flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
    subprocess.Popen(["cmd", "/c", str(script)], creationflags=flags, close_fds=True, env=_clean_env())

"""Instalação de bibliotecas de scanbody: pasta, ZIP, RAR (ou 7z) para dentro da pasta de bibliotecas."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .library import scan_library

ARCHIVE_EXTENSIONS = {".zip", ".rar", ".7z"}


class InstallError(Exception):
    pass


class NoExtractor(InstallError):
    """Não há programa para abrir o arquivo (RAR/7z sem 7-Zip ou WinRAR)."""


@dataclass
class Installed:
    names: list[str]  # pastas instaladas na raiz da biblioteca
    added: int  # scanbodies novos


def _find_tool() -> list[list[str]]:
    """Comandos de extração possíveis, do mais confiável ao menos: 7-Zip, WinRAR/UnRAR, bsdtar (libarchive)."""
    cands = []
    for p in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
        for rel, kind in ((r"7-Zip\7z.exe", "7z"), (r"WinRAR\UnRAR.exe", "unrar"), (r"WinRAR\WinRAR.exe", "winrar")):
            f = Path(p) / rel
            if f.is_file():
                cands.append((kind, str(f)))
    # tar do próprio Windows (libarchive, Windows 10+): abre ZIP, 7z e RAR (inclusive RAR5) sem instalar nada
    win_tar = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
    if win_tar.is_file():
        cands.append(("tar", str(win_tar)))
    for name, kind in (("7z", "7z"), ("7zz", "7z"), ("unrar", "unrar"), ("tar", "tar"), ("bsdtar", "tar")):
        f = shutil.which(name)
        if f:
            cands.append((kind, f))
    return cands


def _extract_with_tools(archive: Path, dest: Path) -> None:
    errors = []
    for kind, exe in _find_tool():
        if kind == "7z":
            cmd = [exe, "x", "-y", f"-o{dest}", str(archive)]
        elif kind == "unrar":
            cmd = [exe, "x", "-y", "-idq", str(archive), str(dest) + os.sep]
        elif kind == "winrar":
            cmd = [exe, "x", "-y", "-ibck", str(archive), str(dest) + os.sep]
        else:
            cmd = [exe, "-xf", str(archive), "-C", str(dest)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(str(exc)); continue
        if r.returncode == 0 and any(dest.iterdir()):
            return
        errors.append((r.stderr or r.stdout or "").strip()[-200:])
        for c in dest.iterdir():  # tentativa falha: limpa e tenta o próximo programa
            shutil.rmtree(c, ignore_errors=True) if c.is_dir() else c.unlink(missing_ok=True)
    raise NoExtractor("; ".join(e for e in errors if e) or "no extractor")


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    root = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if root not in target.parents and target != root:  # caminho fora da pasta (zip-slip)
                raise InstallError(f"unsafe path in archive: {info.filename}")
        z.extractall(dest)


def extract(archive: Path, dest: Path) -> None:
    ext = archive.suffix.lower()
    if ext == ".zip":
        try:
            _safe_extract_zip(archive, dest)
            return
        except zipfile.BadZipFile as exc:
            raise InstallError(f"invalid ZIP: {exc}") from exc
    _extract_with_tools(archive, dest)


def _extract_nested(base: Path, depth: int = 3) -> None:
    """Abre os ZIP/RAR/7z que estiverem dentro do pacote (pacotes de fabricante às vezes trazem um arquivo por
    sistema de implante), cada um numa pasta ao lado com o mesmo nome. Arquivos que não abrem são ignorados."""
    for _ in range(depth):
        inner = [f for f in base.rglob("*") if f.is_file() and f.suffix.lower() in ARCHIVE_EXTENSIONS]
        if not inner:
            return
        for f in inner:
            dest = f.with_name(f.stem + "_")
            try:
                dest.mkdir(exist_ok=True)
                extract(f, dest)
            except (InstallError, OSError, ValueError):
                shutil.rmtree(dest, ignore_errors=True)
            f.unlink(missing_ok=True)


def _library_roots(src: Path) -> list[Path]:
    """Pastas de biblioteca dentro de `src`: a própria (com config.xml), as filhas, ou — sem xml — a própria pasta
    de malhas."""
    if (src / "config.xml").is_file():
        return [src]
    found = sorted({p.parent for p in src.rglob("config.xml")})
    # só as mais altas (sem pai também na lista)
    top = [p for p in found if not any(q != p and q in p.parents for q in found)]
    return top or [src]


def install(source: str | Path, root: str | Path, overwrite: bool = False, replace_names: set | None = None) -> Installed:
    """Instala uma pasta, ZIP, RAR ou 7z em `root`. Devolve o que foi instalado.

    Se uma pasta de destino já existir e `overwrite` for falso, levanta FileExistsError com os nomes (para o chamador
    perguntar) — ou use `replace_names` para dizer quais substituir."""
    source, root = Path(source), Path(root)
    if not source.exists():
        raise InstallError(f"not found: {source}")
    root.mkdir(parents=True, exist_ok=True)
    before = len(scan_library(root))
    tmp = None
    try:
        if source.is_file():
            if source.suffix.lower() not in ARCHIVE_EXTENSIONS:
                raise InstallError(f"unsupported file: {source.suffix}")
            tmp = Path(tempfile.mkdtemp(prefix="scope_lib_"))
            extract(source, tmp)
            _extract_nested(tmp)
            base, label = tmp, source.stem
        else:
            base, label = source, source.name
            if any(f.suffix.lower() in ARCHIVE_EXTENSIONS for f in source.rglob("*") if f.is_file()):
                # pasta com pacotes compactados dentro: copia para uma pasta temporária e abre lá
                tmp = Path(tempfile.mkdtemp(prefix="scope_lib_"))
                shutil.copytree(source, tmp / source.name)
                _extract_nested(tmp / source.name)
                base = tmp / source.name
        roots = _library_roots(base)
        if not any(scan_library(r) for r in roots):
            raise InstallError("no scanbody found")
        clean = lambda n: "".join(c for c in n if c not in '<>:"/\\|?*').strip() or "library"  # noqa: E731
        flat = len(roots) > 1 and all(r.parent == base for r in roots)
        if flat:
            # pasta com várias bibliotecas lado a lado (ex.: a pasta `library`): cada uma vira uma biblioteca
            plan = [(r, root / clean(r.name), [r]) for r in roots]
        else:
            # pacote do fabricante (bibliotecas em subpastas, às vezes com o mesmo nome em versões diferentes):
            # uma biblioteca só com o nome do pacote, mantendo dentro a estrutura original. Nada se sobrescreve e
            # malhas soltas do pacote (arquivos para imprimir, escaneamentos de demonstração) não são copiadas.
            plan = [(base, root / clean(label), roots)]
        clash = [d.name for _, d, _ in plan if d.exists() and not (overwrite or (replace_names and d.name in replace_names))]
        if clash:
            raise FileExistsError(clash)
        names = []
        for b, dest, rs in plan:
            if dest.exists():
                shutil.rmtree(dest)
            for r in rs:
                shutil.copytree(r, dest / r.relative_to(b), dirs_exist_ok=True)
            names.append(dest.name)
        return Installed(names, max(0, len(scan_library(root)) - before))
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def installed_libraries(root: str | Path) -> list[tuple[str, int]]:
    """(nome da pasta, quantidade de scanbodies) de cada biblioteca instalada na raiz."""
    root = Path(root)
    if not root.is_dir():
        return []
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        n = len(scan_library(d))
        if n:
            out.append((d.name, n))
    return out


def remove_library(root: str | Path, name: str) -> None:
    d = Path(root) / name
    if d.is_dir() and d.parent.resolve() == Path(root).resolve():
        shutil.rmtree(d)

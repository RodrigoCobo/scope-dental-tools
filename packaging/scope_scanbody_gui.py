"""Ponto de entrada do Scope Scanbody (só o módulo de troca de scanbody). Sem console, erros vão para um log."""

import os
import sys
import traceback
from pathlib import Path


def _report_crash(text: str) -> None:
    log = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Scope" / "erro.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(text, encoding="utf-8")
    except OSError:
        log = None
    try:
        import ctypes
        msg = f"Scope could not start.\n\n{text[-1500:]}" + (f"\n\n{log}" if log else "")
        ctypes.windll.user32.MessageBoxW(None, msg, "Scope", 0x10)
    except Exception:
        pass


if __name__ == "__main__":
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    import multiprocessing
    multiprocessing.freeze_support()  # a identificação usa processos: no executável eles reentram por aqui
    try:
        from scope.gui.scanbody_app import run
        sys.exit(run(sys.argv[1:]))
    except SystemExit:
        raise
    except BaseException:
        _report_crash(traceback.format_exc())
        sys.exit(1)

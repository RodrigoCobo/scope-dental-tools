"""Scope: análise local de contatos oclusais entre duas arcadas dentárias escaneadas."""

__version__ = "0.3.0"


def _module_paths(pkg: str, path: list) -> None:
    """Junta ao `__path__` do pacote `pkg` as pastas dos módulos baixados já ativados (ver `scope.modules`).
    Chamado na importação de `scope` e de `scope.gui`: assim os processos paralelos (que reabrem o programa do
    zero) também enxergam o código dos módulos. O processo principal passa a lista pela variável de ambiente."""
    import os
    from pathlib import Path
    for root in filter(None, os.environ.get("SCOPE_MODULE_PATHS", "").split(os.pathsep)):
        d = Path(root).joinpath(*pkg.split(".")[1:])
        if d.is_dir() and str(d) not in path:
            path.append(str(d))


def _lib_paths() -> None:
    """Bibliotecas baixadas com os módulos (ver `scope.modules`): os processos paralelos recebem as pastas pela
    variável SCOPE_LIB_PATHS e as põem no caminho de import antes de qualquer cálculo."""
    import os
    import sys
    for site in filter(None, os.environ.get("SCOPE_LIB_PATHS", "").split(os.pathsep)):
        if site in sys.path or not os.path.isdir(site):
            continue
        sys.path.insert(0, site)
        if hasattr(os, "add_dll_directory"):
            from pathlib import Path
            for d in [Path(site), *Path(site).glob("*.libs")]:
                try:
                    os.add_dll_directory(str(d))
                except OSError:
                    pass


_lib_paths()
_module_paths("scope", __path__)

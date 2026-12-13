"""Catálogo online de bibliotecas de scanbody, marca por marca.

Cada marca tem o site oficial (de onde vem a logo) e a página de download das bibliotecas para CAD. Quando há um
link direto para o arquivo (`url`), o programa baixa e instala sozinho e consegue procurar atualizações (pelos
cabeçalhos ETag / Last-Modified / tamanho). Sem link direto, o botão abre a página oficial.

O catálogo pode ser ampliado ou corrigido sem mexer no programa: um arquivo `catalog.json` na pasta das bibliotecas
(lista de objetos com os mesmos campos) substitui/acrescenta marcas pelo nome.
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

UA = "Scope/1.0 (scanbody library manager)"
STATE_FILE = ".scope_sources.json"


@dataclass
class Brand:
    name: str
    site: str  # domínio oficial (logo)
    page: str  # página de download das bibliotecas
    url: str = ""  # link direto do arquivo (zip/rar), se houver
    match: list[str] = field(default_factory=list)  # palavras que identificam a marca nas bibliotecas instaladas


BRANDS: list[Brand] = [
    Brand("Neodent", "neodent.com", "https://www.neodent.com.br", match=["neodent", "nd_"]),
    Brand("Straumann", "straumann.com", "https://www.straumann.com", match=["straumann"]),
    Brand("Nobel Biocare", "nobelbiocare.com", "https://www.nobelbiocare.com", match=["nobel"]),
    Brand("FGM", "fgmdentalgroup.com", "https://fgmdentalgroup.com", match=["fgm", "arcsys", "aikkon"]),
    Brand("Singular Implants", "singularimplants.com.br", "https://singularimplants.com.br", match=["singular"]),
    Brand("S.I.N. Implant System", "sinimplantsystem.com", "https://sinimplantsystem.com", match=["sin_", "s.i.n", "sin implant"]),
    Brand("Conexão", "conexao.com.br", "https://www.conexao.com.br", match=["conexao", "conexão"]),
    Brand("Medentika", "medentika.de", "https://www.medentika.de", match=["medentika"]),
    Brand("MIS", "mis-implants.com", "https://www.mis-implants.com", match=["mis_", "mis "]),
    Brand("Megagen", "imegagen.com", "https://www.imegagen.com", match=["megagen"]),
    Brand("Osstem", "osstem.com", "https://www.osstem.com", match=["osstem"]),
    Brand("BioHorizons", "biohorizons.com", "https://www.biohorizons.com", match=["biohorizons"]),
    Brand("ZimVie", "zimvie.com", "https://www.zimvie.com", match=["zimvie", "zimmer", "biomet"]),
    Brand("Dentsply Sirona", "dentsplysirona.com", "https://www.dentsplysirona.com", match=["dentsply", "astra", "ankylos", "xive"]),
]


def brands(root: str | Path | None = None) -> list[Brand]:
    out = {b.name: b for b in BRANDS}
    if root is not None:
        f = Path(root) / "catalog.json"
        try:
            for d in json.loads(f.read_text(encoding="utf-8")):
                base = out.get(d.get("name"))
                fields = {**(base.__dict__ if base else {}), **d}
                out[fields["name"]] = Brand(**{k: fields[k] for k in Brand.__dataclass_fields__ if k in fields})
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return sorted(out.values(), key=lambda b: b.name.lower())


def _state(root) -> dict:
    try:
        return json.loads((Path(root) / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_state(root, st: dict) -> None:
    Path(root).mkdir(parents=True, exist_ok=True)
    (Path(root) / STATE_FILE).write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")


def installed_folders(root, brand: Brand, libs: list[tuple[str, int, set[str]]]) -> list[tuple[str, int]]:
    """Pastas instaladas que são desta marca: pelo registro do download, pelo nome da pasta ou pelo fabricante
    dos scanbodies dela. `libs` = (pasta, quantidade, fabricantes em minúsculas)."""
    mine = set(_state(root).get(brand.name, {}).get("folders", []))
    keys = [k.lower() for k in (brand.match or [brand.name])]
    out = []
    for name, n, makers in libs:
        low = name.lower()
        if name in mine or any(k in low for k in keys) or any(k in m for m in makers for k in keys):
            out.append((name, n))
    return out


def _head(url: str) -> dict:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        h = r.headers
        return {"etag": h.get("ETag", ""), "modified": h.get("Last-Modified", ""), "size": h.get("Content-Length", "")}


def check_update(root, brand: Brand) -> bool | None:
    """True = há versão nova no site; False = igual à instalada; None = sem link direto ou sem registro."""
    if not brand.url:
        return None
    old = _state(root).get(brand.name, {}).get("stamp")
    if not old:
        return None
    try:
        new = _head(brand.url)
    except OSError:
        return None
    return any(new[k] and new[k] != old.get(k) for k in ("etag", "modified", "size"))


def download_and_install(root, brand: Brand, progress=None):
    """Baixa o arquivo da marca e instala (substituindo a versão anterior dela). Devolve o resultado de install()."""
    from .install import install, remove_library

    tmp = Path(tempfile.mkdtemp(prefix="scope_dl_"))
    name = brand.url.rsplit("/", 1)[-1].split("?")[0] or "library.zip"
    if not os.path.splitext(name)[1]:
        name += ".zip"
    dest = tmp / name
    req = urllib.request.Request(brand.url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as fh:
        h = r.headers
        stamp = {"etag": h.get("ETag", ""), "modified": h.get("Last-Modified", ""), "size": h.get("Content-Length", "")}
        while chunk := r.read(1 << 16):
            fh.write(chunk)
    st = _state(root)
    for old in st.get(brand.name, {}).get("folders", []):
        try:
            remove_library(root, old)
        except OSError:
            pass
    res = install(dest, root, overwrite=True)
    st[brand.name] = {"folders": list(res.names), "stamp": stamp, "url": brand.url}
    _save_state(root, st)
    return res


def forget(root, brand: Brand) -> None:
    st = _state(root)
    if st.pop(brand.name, None) is not None:
        _save_state(root, st)


# ---------- logos ----------
def logo_cache_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    d = Path(base) / "Scope" / "cache" / "logos"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get(url: str, limit: int = 3 << 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 " + UA})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read(limit)


def _is_image(data: bytes) -> bool:
    return data[:8].startswith((b"\x89PNG", b"\xff\xd8", b"GIF8", b"RIFF", b"\x00\x00\x01\x00"))


def _icon_candidates(base: str) -> list[tuple[int, str]]:
    """Ícones declarados na página inicial (apple-touch-icon, icon com tamanho, og:image), maiores primeiro."""
    import re
    from urllib.parse import urljoin
    try:
        html = _get(base, 1 << 20).decode("utf-8", "ignore")
    except (OSError, ValueError):
        return []
    out = []
    for tag in re.findall(r"<link[^>]+>", html, re.I):
        rel = re.search(r'rel=["\']([^"\']+)', tag, re.I)
        href = re.search(r'href=["\']([^"\']+)', tag, re.I)
        if not rel or not href or "icon" not in rel.group(1).lower() or href.group(1).lower().endswith(".svg"):
            continue
        sz = re.search(r'sizes=["\'](\d+)', tag, re.I)
        score = int(sz.group(1)) if sz else (180 if "apple" in rel.group(1).lower() else 32)
        out.append((score, urljoin(base, href.group(1))))
    for m in re.findall(r'<meta[^>]+property=["\']og:image["\'][^>]*>', html, re.I):
        c = re.search(r'content=["\']([^"\']+)', m, re.I)
        if c and not c.group(1).lower().endswith(".svg"):
            out.append((100, urljoin(base, c.group(1))))
    return sorted(out, reverse=True)


def fetch_logo(brand: Brand) -> Path | None:
    """Logo da marca em boa resolução (guardada em cache): ícones grandes declarados no site oficial; se não houver,
    o ícone do site em 128 px pelo serviço de favicons do Google (só o domínio da marca é enviado)."""
    f = logo_cache_dir() / f"{brand.site}.v2.png"
    if f.exists() and f.stat().st_size > 0:
        return f
    urls = []
    for base in (f"https://www.{brand.site}/", f"https://{brand.site}/"):
        urls += [u for _, u in _icon_candidates(base)]
        if urls:
            break
    urls += [f"https://www.google.com/s2/favicons?domain={brand.site}&sz=128",
             f"https://www.{brand.site}/apple-touch-icon.png", f"https://{brand.site}/favicon.ico"]
    best, best_px = None, 0
    for u in urls:
        try:
            data = _get(u)
        except (OSError, ValueError):
            continue
        if len(data) > 300 and _is_image(data):
            px = _pixels(data)
            if px >= 96:
                best = data
                break
            if px > best_px:
                best, best_px = data, px
    if best is None:
        return None
    f.write_bytes(best)
    return f


def _pixels(data: bytes) -> int:
    """Lado menor da imagem (PNG/ICO lidos pelo cabeçalho; outros formatos contam como grandes)."""
    import struct
    if data.startswith(b"\x89PNG") and len(data) > 24:
        w, h = struct.unpack(">II", data[16:24])
        return min(w, h)
    if data.startswith(b"\x00\x00\x01\x00") and len(data) > 8:
        return max((data[6 + 16 * i] or 256) for i in range(max(1, min(data[4], (len(data) - 6) // 16))))
    return 200

"""Arquivo constructionInfo: o XML que o CAD entrega ao CAM junto do STL (implantes, eixos, canais e arquivos da peça).

`read` tira dele os implantes exatos, nas mesmas coordenadas do STL; `write` gera o da barra e da supraestrutura."""
from __future__ import annotations

import copy
import hashlib
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .implantbar import BarError, Implant, frame, unit

SUFFIX = ".constructioninfo"
# do arquivo de origem não se repete o que fala do caso, do computador ou da malha antiga
_DROP = ("ParametersUsed", "ToothModelFilename", "ToothModelMatrix", "ToothScanFileName", "DebugToothInformation",
         "ToothLibraryName", "ToothLibraryToothNumber")


@dataclass
class Info:
    path: str
    implants: list = field(default_factory=list)  # `Implant`, com o número do dente
    margins: list = field(default_factory=list)  # (número do dente, linha do término) de cada preparo
    axis: object = None  # eixo de inserção da ponte
    hashes: set = field(default_factory=set)  # SHA1 e SHA256 dos arquivos da peça
    root: object = None


def _vec(e):
    v = np.array([float(e.findtext(k)) for k in "xyz"])
    if not np.isfinite(v).all():
        raise ValueError
    return v


def read(path) -> Info:
    try:
        raw = Path(path).read_bytes()
        if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
            raise ValueError
        root = ET.fromstring(raw)
        out = Info(str(path), root=root)
        for c in root.iter("ConstructionFile"):
            out.hashes |= {(c.findtext(k) or "").strip().lower() for k in ("FileHashSHA1", "FileHashSHA256")} - {""}
            if out.axis is None and c.find("AxisInsertionForBridge") is not None:
                out.axis = unit(_vec(c.find("AxisInsertionForBridge")))
        for t in root.iter("Tooth"):
            line = [_vec(p) for p in t.findall("Margin/Vec3")]
            if len(line) > 8 and t.find("ScrewCenter") is None:
                out.margins.append((int(t.findtext("Number") or 0), np.array(line)))
            at, ax = t.find("ScrewCenter"), t.find("AxisImplant")
            if at is None or ax is None:
                continue
            base, axis = _vec(at), unit(_vec(ax))
            r = 0.0
            for k in ("MarginImplantGeometry", "MarginEmergenceProfile"):  # contorno da conexão
                pts = [_vec(p) for p in t.findall(f"{k}/Vec3")]
                if pts:
                    q = np.array(pts) - base
                    r = max(r, float(np.linalg.norm(q - (q @ axis)[:, None] * axis, axis=1).max()))
            screw = float(t.findtext("ScrewDiameter") or 2.4) / 2
            out.implants.append(Implant(base, axis, round(float(np.clip((r or 2.6) + 0.2, 1, 6)), 2),
                                        round(float(np.clip(screw + 0.75, 0.8, 6)), 2),
                                        tooth=int(t.findtext("Number") or 0)))
        return out
    except (OSError, ET.ParseError, ValueError, TypeError) as exc:
        raise BarError("implantbar.err.info") from exc


def belongs(info: Info, mesh_path) -> bool:
    """O arquivo descreve exatamente este STL (assinatura igual)."""
    raw = Path(mesh_path).read_bytes()
    return any(h(raw).hexdigest() in info.hashes for h in (hashlib.sha1, hashlib.sha256))


def beside(mesh_path) -> Info | None:
    """O constructionInfo da mesma pasta que descreve este STL, se houver."""
    for p in sorted(Path(mesh_path).parent.glob("*")):
        if p.suffix.lower() == SUFFIX:
            try:
                info = read(p)
                if belongs(info, mesh_path):
                    return info
            except BarError:
                continue
    return None


def pick(info: Info, mesh) -> Info:
    """Só o que é desta peça (o arquivo pode trazer a superior e a inferior): implantes e términos que caem nela."""
    from scipy.spatial import cKDTree
    lo, hi = np.asarray(mesh.bounds) + [[-3], [3]]
    tree = cKDTree(mesh.vertices)
    out = copy.copy(info)
    out.implants = [i for i in info.implants if (i.base > lo).all() and (i.base < hi).all()
                    and tree.query(i.base)[0] < 4]
    out.margins = [(n, q) for n, q in info.margins if np.percentile(tree.query(q)[0], 90) < 0.6]
    return out


def fits(info: Info, mesh) -> bool:
    """O arquivo descreve esta peça: algum implante ou término cai nela."""
    got = pick(info, mesh)
    return bool(got.implants or got.margins)


def merge(info: Info, found: list) -> list:
    """Implantes do arquivo; a altura do cone vem do implante achado na malha no mesmo lugar."""
    out = copy.deepcopy(info.implants)
    for im in out:
        near = min(found, key=lambda f: np.linalg.norm(f.base - im.base), default=None)
        if near is not None and np.linalg.norm(near.base - im.base) < 2.5:
            im.height = near.height
    return out


def _add(parent, tag, value=None):
    e = ET.SubElement(parent, tag)
    if value is not None:
        e.text = str(value).lower() if isinstance(value, bool) else repr(float(value)) if isinstance(value, float) \
            else str(value)
    return e


def _put_vec(parent, tag, v):
    e = _add(parent, tag)
    for k, x in zip("xyz", v):
        _add(e, k, float(x))


def _put_matrix(parent, tag, rot, move):
    """Linhas = eixos; última linha = posição, como no arquivo do CAD."""
    e = _add(parent, tag)
    m = np.eye(4)
    m[:3, :3], m[3, :3] = rot, move
    for i in range(4):
        for j in range(4):
            _add(e, f"_{i}{j}", float(m[i, j]))


def _clean(src):
    """Dente do arquivo de origem, sem caminhos nem dados do caso."""
    t = copy.deepcopy(src)
    for k in _DROP:
        for e in t.findall(k):
            t.remove(e)
    for e in t.iter():  # caminhos do computador de origem: só o nome do arquivo
        if e.text and ":\\" in e.text:
            e.text = e.text.replace("\\", "/").rsplit("/", 1)[-1]
    return t


def _prep(root, line, src, axis):
    """Dente preparado: o do arquivo de origem ou, sem ele, o término e o eixo."""
    for t in src:
        q = np.array([_vec(p) for p in t.findall("Margin/Vec3")])
        if np.linalg.norm(q.mean(0) - line.mean(0)) < 0.5:
            root.append(_clean(t))
            return int(t.findtext("Number") or 0)
    t = _add(root, "Tooth")
    _add(t, "ImplantType", "None")
    _put_vec(t, "Axis", axis)
    _put_vec(t, "Center", line.mean(0))
    e = _add(t, "Margin")
    for p in line:
        _put_vec(e, "Vec3", p)
    return 0


def _tooth(root, im, src, target):
    """Implante: o do arquivo de origem se ele continua no lugar; senão, montado a partir do que está na tela."""
    if src is not None:
        same = np.linalg.norm(_vec(src.find("ScrewCenter")) - im.base) < 0.05 and \
            unit(_vec(src.find("AxisImplant"))) @ im.axis > 0.99999
        if same:
            t = _clean(src)
            e = t.find("MatrixImplantGeometryTargetOutputConstructionFile")
            if e is not None:
                e.text = target
            root.append(t)
            return
    t = _add(root, "Tooth")
    if im.tooth:
        _add(t, "Number", im.tooth)
    _add(t, "ImplantType", "WithoutAbutment")
    R = frame(im.axis)
    _put_vec(t, "Axis", im.axis)
    _put_vec(t, "AxisScrew", im.axis)
    _put_vec(t, "AxisImplant", im.axis)
    _put_vec(t, "ImplantReferencePointForAbutmentLimits", im.base)
    _put_vec(t, "ScrewCenter", im.base)
    _put_matrix(t, "MatrixImplantGeometry", R, im.base)
    _add(t, "MatrixImplantGeometryTargetOutputConstructionFile", target)


def write(path, parts, implants, axis, info: Info | None = None, preps=()) -> None:
    """`parts`: [(tipo, nome, caminho do STL já gravado, malha)], a barra primeiro (é nela que ficam as conexões);
    `preps`: términos dos preparos, na prótese sobre dentes."""
    root = ET.Element("ConstuctionInfo")  # assim mesmo, sem o "r": é o nome que o formato usa
    now = time.strftime("%Y%m%d%H%M")
    teeth = _add(root, "Teeth")
    src = [t for t in info.root.iter("Tooth") if t.find("ScrewCenter") is not None] if info else []
    for im in implants:
        near = min(src, key=lambda t: np.linalg.norm(_vec(t.find("ScrewCenter")) - im.base), default=None)
        _tooth(teeth, im, near, Path(parts[0][2]).name)
    src = [t for t in info.root.iter("Tooth") if t.find("Margin/Vec3") is not None] if info else []
    known = {_prep(teeth, line, src, axis) for line in preps} if not implants else set()
    _add(root, "ProductName", "Scope")
    _add(root, "SaveTime", now)
    _add(root, "EncryptedOutput", False)
    files = _add(root, "ConstructionFileList")
    axis = unit(axis)
    for kind, name, stl, mesh in parts:
        raw = Path(stl).read_bytes()
        c = _add(files, "ConstructionFile")
        _add(c, "Filename", Path(stl).name)
        _add(c, "Height", float(np.ptp(np.asarray(mesh.vertices) @ axis)))
        _add(c, "FileHashSHA1", hashlib.sha1(raw).hexdigest().upper())
        _add(c, "FileHashSHA256", hashlib.sha256(raw).hexdigest())
        numbers = _add(c, "ToothNumbers")
        for n in sorted({i.tooth for i in implants if i.tooth} | (known - {0})):
            _add(numbers, "int", n)
        _add(c, "PartType", kind)
        _add(c, "PartName", name)
        _add(c, "IsOnBarDesign", kind != "Bar")
        _add(c, "SaveTime", now)
        _put_vec(c, "EstimatedDirectionForCAM", axis)
        _add(c, "IsScrewRetained", kind == "Bar" and bool(implants))
        _put_vec(c, "AxisInsertionForBridge", axis)
    _add(root, "ConstructionFileCount", len(parts))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)

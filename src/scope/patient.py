"""O que o nome dos arquivos diz: de que arcada é o escaneamento e quem é o paciente."""

from __future__ import annotations

import re

_UPPER = re.compile(r"maxil|superior|upper|\bsup\b|\bsup(?=[\s_\-.])", re.I)
_LOWER = re.compile(r"mandib|inferior|lower|\binf\b|\binf(?=[\s_\-.])", re.I)


def jaw_from_name(name: str) -> str | None:
    up, lo = bool(_UPPER.search(name)), bool(_LOWER.search(name))
    if up == lo:
        return None
    return "upper" if up else "lower"


# ---------------------------------------------------------------- nome do paciente no nome do arquivo
_NOT_NAME = frozenset("""
upper lower maxilla maxillary maxila mandible mandibular mandibula superior inferior sup inf max mand arcada arcadas arch jaw
jaws scan scans jawscan bitescan bite byte mordida oclusao occlusion buccal vestibular registro escaneamento escaner scanner
intraoral modelo modelos model models anatomia gengiva gingiva gum stl ply obj export exportado final novo nova copia copy
versao version teste test alinhador alinhadores aligner aligners setup inicial initial prep preop pre pos diagnostic diagnostico
antagonista antagonist provisorio protocolo troquel troqueis die estrutura reduzido desgaste placa bruxismo coroa ponte
implante scanbody waxup cad cam cade raw trimmed base dente dentes tooth teeth molar premolar canino incisivo central lateral
direito direita esquerdo esquerda left right segmentado segmented alinhado aligned caso case projeto project file arquivo
paciente patient pac pat dr dra doutor doutora clinica lab laboratorio pasta nova downloads download desktop documents documentos
area trabalho users user scope untitled sem com para mm color colorido cor full total hemi quadrante quadrant ios
order pedido
""".split())
_LINK = frozenset(("de", "da", "do", "das", "dos", "e", "del", "di", "van", "von", "la"))


def _name_in(text: str) -> list[str]:
    """As palavras de `text` que parecem nome de gente, na ordem."""
    import unicodedata
    plain = lambda w: unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode().lower()  # noqa: E731
    text = re.sub(r"(\.(stl|ply|obj|off))+$", "", text.strip(), flags=re.I)
    m = re.search(r"\b(?:pac|paciente|patient)\b[\s.:_\-]*(.+)$", text, re.I)          # "Modelo Sup - Pac. Fulano de Tal"
    if m and re.search(r"[^\W\d_]{3}", m.group(1)):
        text = m.group(1)
    text = re.sub(r"^\d+-\d+-\d+-[0-9A-Fa-f]+(?=_)", " ", text)                        # numeração do escâner: 1-0-0-AD9_
    text = re.sub(r"(?<=[a-zà-ÿ])(?=[A-ZÀ-Þ])", " ", text)                               # LowerJawScan
    runs, cur = [], []
    for w in re.split(r"[\s_\-.,;()\[\]+]+", text):
        k = plain(w)
        good = len(k) >= 2 and w.isalpha() and k not in _NOT_NAME and not jaw_from_name(w) and (len(k) >= 3 or k in _LINK or cur)
        if good:
            cur.append(w)
        elif w and not (len(w) == 1 and w.isalpha() and cur):                          # inicial solta no meio do nome não o corta
            runs.append(cur); cur = []
    runs.append(cur)
    for r in runs:
        while r and plain(r[0]) in _LINK:
            r.pop(0)
        while r and plain(r[-1]) in _LINK:
            r.pop()
    return max(runs, key=lambda r: (len(r), sum(map(len, r))))


def patient_name(paths) -> str:
    """Nome do paciente tirado do nome dos arquivos (ou, se lá não houver, do nome da pasta); "" se nada parecer nome."""
    from pathlib import Path
    best = max((_name_in(Path(p).name) for p in paths), key=lambda r: (len(r), sum(map(len, r))), default=[])
    if len(best) < 2:                                      # a pasta só vale com nome e sobrenome
        folder = max((_name_in(Path(p).parent.name) for p in paths), key=len, default=[])
        if len(folder) >= 2:
            best = folder
    out = []
    for w in best:
        if w.isupper() or w.islower():
            w = w.lower() if w.lower() in _LINK else w.capitalize()
        out.append(w)
    return " ".join(out)

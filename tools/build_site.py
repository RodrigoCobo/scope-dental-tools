"""Gera as páginas do site (docs/) a partir de docs/index.html: uma por idioma, com o texto já escrito na página, e o
mapa do site. O índice é a página em inglês. Uso: python tools/build_site.py
"""

import html
import json
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
URL = "https://rodrigocobo.github.io/scope-dental-tools/"
REPO = "https://github.com/RodrigoCobo/scope-dental-tools"
TITLE = {
    "en": "free dental lab software for Windows",
    "pt-BR": "programa gratuito para laboratório de prótese e clínica",
    "pt-PT": "programa gratuito para laboratório de prótese e clínica",
    "es": "software gratuito para laboratorio dental y clínica",
    "fr": "logiciel gratuit pour laboratoire dentaire et cabinet",
    "de": "kostenlose Software für Dentallabor und Praxis",
    "it": "software gratuito per laboratorio odontotecnico e studio",
    "ru": "бесплатная программа для зуботехнической лаборатории",
    "uk": "безкоштовна програма для зуботехнічної лабораторії",
    "zh": "免费的牙科技工所软件",
    "ja": "歯科技工所向けの無料ソフト",
    "ko": "치과 기공소용 무료 소프트웨어",
}


def table(src: str, name: str) -> dict:
    body = re.search(rf"const {name}=(\{{.*?\}});\n", src, re.S).group(1)
    return json.loads(re.sub(r"(?m)^([a-z]{2}):", r'"\1":', body[0] + "\n" + body[1:].lstrip("\n")))


def path(lang: str) -> str:
    return "" if lang == "en" else lang.lower() + "/"


def head(lang: str, texts: list, tools: list) -> str:
    title = f"Scope Dental Tools · {TITLE[lang]}"
    desc = f"{texts[1]} {' · '.join(tools)}."
    data = {"@context": "https://schema.org", "@type": "SoftwareApplication", "name": "Scope Dental Tools",
            "alternateName": ["Scope", "Scope · Dental Tools"], "applicationCategory": "HealthApplication",
            "operatingSystem": "Windows 10, Windows 11", "description": desc, "url": URL + path(lang), "inLanguage": lang,
            "image": URL + "logo.png", "downloadUrl": REPO + "/releases/latest/download/Scope-Setup.exe",
            "license": "https://opensource.org/license/mit", "isAccessibleForFree": True, "featureList": tools,
            "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
            "author": {"@type": "Person", "name": "Rodrigo Pereira Cobo", "url": "https://github.com/RodrigoCobo"},
            "sameAs": [REPO]}
    e = html.escape
    alt = "\n".join(f'<link rel="alternate" hreflang="{c}" href="{URL}{path(c)}">' for c in TITLE)
    return f"""<!-- head: tools/build_site.py -->
<title>{e(title)}</title>
<meta name="description" content="{e(desc)}">
<link rel="canonical" href="{URL}{path(lang)}">
{alt}
<link rel="alternate" hreflang="x-default" href="{URL}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="Scope Dental Tools">
<meta property="og:title" content="{e(title)}">
<meta property="og:description" content="{e(desc)}">
<meta property="og:url" content="{URL}{path(lang)}">
<meta property="og:image" content="{URL}logo.png">
<meta name="twitter:card" content="summary">
<script type="application/ld+json">{json.dumps(data, ensure_ascii=False)}</script>
<!-- /head -->"""


def page(src: str, lang: str, keys: list, words: dict, bite: dict, bar: dict, donate: dict) -> str:
    """A página num idioma: os textos que o script escreveria já vão escritos."""
    w = words[lang]

    def fill(s, attr, value):
        return re.sub(rf'(<(\w+)[^<>]*\s{attr}(?=[\s>])[^<>]*>)[^<]*(</\2>)', lambda m: m[1] + html.escape(value) + m[3], s)
    for i, k in enumerate(keys):
        src = fill(src, f'data-t="{k}"', w[i])
    for i in (0, 1):
        src = fill(src, f'data-t2="{i}"', bite[lang][i])
        src = fill(src, f'data-d="{i}"', donate[lang][i])
    src = fill(src, "data-t3", bar[lang])
    src = re.sub(r"<!-- head:.*?<!-- /head -->", lambda _m: head(lang, w, [w[6], bite[lang][0], "Bar-I"]), src, flags=re.S)
    src = re.sub(r"<html [^>]*>", f'<html lang="{lang}"' + ("" if lang == "en" else f' data-page="{lang}"') + ">", src, count=1)
    if lang != "en":
        src = src.replace('src="logo.png"', 'src="../logo.png"').replace('href="logo.png"', 'href="../logo.png"')
    return src


def main():
    src = (DOCS / "index.html").read_text(encoding="utf-8")
    words, bite, bar, donate = (table(src, n) for n in ("L", "T2", "T3", "D"))
    keys = json.loads(re.search(r"const K=(\[.*?\]);", src).group(1))
    for lang in TITLE:
        f = DOCS / path(lang) / "index.html"
        f.parent.mkdir(exist_ok=True)
        f.write_text(page(src, lang, keys, words, bite, bar, donate), encoding="utf-8", newline="\n")
    urls = "\n".join(
        f"<url><loc>{URL}{path(c)}</loc>"
        + "".join(f'<xhtml:link rel="alternate" hreflang="{o}" href="{URL}{path(o)}"/>' for o in TITLE) + "</url>"
        for c in TITLE)
    (DOCS / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        f'xmlns:xhtml="http://www.w3.org/1999/xhtml">\n{urls}\n</urlset>\n', encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

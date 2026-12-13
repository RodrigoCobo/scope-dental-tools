"""Gera packaging/scope.ico a partir do logo (src/scope/gui/assets/logo.png), em vários tamanhos."""
from pathlib import Path

from PIL import Image

here = Path(__file__).parent
logo = Image.open(here.parent / "src" / "scope" / "gui" / "assets" / "logo.png").convert("RGBA")
sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
logo.resize((256, 256), Image.LANCZOS).save(here / "scope.ico", sizes=[(s, s) for s in sizes])
print("ok:", here / "scope.ico")

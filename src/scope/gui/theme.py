"""Tema do Scope: vidro escuro ("liquid glass") sobre um fundo profundo.

Fontes embutidas: Plus Jakarta Sans nos títulos, Geist no texto e Geist Mono nos números.

O fundo da janela é um degradê escuro com um brilho verde-azulado no alto; painéis e cartões são vidro: um
véu claro translúcido, borda fina clara (mais forte em cima, onde a luz bate) e cantos generosos. Um acento só
(o verde-azulado do logo) para foco, seleção e ação principal. Fonte Geist (Geist Mono nos números), embutida.

As cores sólidas (BG, SURFACE…) servem para o que é desenhado à mão (QPainter) e para os estilos de cada tela;
GLASS e companhia são trechos de folha de estilo para os painéis de vidro.
"""

from pathlib import Path

# sólidos (o vidro sobre o fundo dá mais ou menos estes tons)
BG = "#0b0e11"
SURFACE = "#141a1e"
SURFACE_2 = "#1a2126"
SURFACE_3 = "#232b31"
BORDER = "#28323a"
BORDER_STRONG = "#3a454e"
TEXT = "#eef2f4"
MUTED = "#93a0a9"
SUBTLE = "#5f6b74"
ACCENT = "#2aa595"
ACCENT_HOVER = "#36bba9"
ACCENT_PRESSED = "#20897c"
ACCENT_DIM = "#173d38"
DANGER = "#e0625d"
OK = "#3db073"
WARN = "#e2aa3f"
VIEW_TOP = "#25313a"    # gradiente do viewport 3D (combina com o fundo)
VIEW_BOTTOM = "#0e1317"

FONT_FAMILY = "Geist"
MONO_FAMILY = "Geist Mono"
FONT = f'"{FONT_FAMILY}", "Segoe UI Variable Text", "Segoe UI", sans-serif'
DISPLAY_FAMILY = "Plus Jakarta Sans"
FONT_DISPLAY = f'"{DISPLAY_FAMILY}", "Segoe UI Variable Display", "Segoe UI", sans-serif'  # títulos
MONO = f'"{MONO_FAMILY}", "Cascadia Mono", Consolas, monospace'

# vidro (folha de estilo)
GLASS_FILL = ("qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 rgba(255,255,255,0.085), "
              "stop:0.35 rgba(255,255,255,0.05), stop:1 rgba(255,255,255,0.03))")
GLASS_EDGE = "border: 1px solid rgba(255,255,255,0.08); border-top: 1px solid rgba(255,255,255,0.17);"
GLASS = f"background: {GLASS_FILL}; {GLASS_EDGE} border-radius: 14px;"
GLASS_SOFT = ("background: rgba(255,255,255,0.045); border: 1px solid rgba(255,255,255,0.07); "
              "border-radius: 10px;")
APP_BG = ("qradialgradient(cx:0.18, cy:-0.15, radius:1.25, fx:0.18, fy:-0.15, stop:0 #17423c, "
          "stop:0.38 #0f1a1d, stop:1 #090b0e)")

MODEL_COLOR = {"upper": "#d8d2c4", "lower": "#cbc3b0"}  # tom de gesso nos modelos de impressão

STATUS = {"verde": OK, "amarelo": WARN, "vermelho": DANGER}

_FONTS_DIR = Path(__file__).with_name("assets") / "fonts"


def load_fonts():
    """Registra a Geist (e a Geist Mono) embutidas; sem elas, cai na fonte do sistema."""
    from PySide6.QtGui import QFontDatabase

    for f in sorted(_FONTS_DIR.glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(f))


QSS = f"""
* {{ font-family: {FONT}; font-size: 10pt; color: {TEXT}; }}
QMainWindow {{ background: {APP_BG}; }}
QWidget#page, QStackedWidget, QWidget#bg, QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; }}
QWidget#topbar {{ background: rgba(8,11,13,0.55); border-bottom: 1px solid rgba(255,255,255,0.07); }}
QWidget#card, QFrame#card, QFrame#glass, QWidget#glass {{ {GLASS} }}
QFrame#panel {{ {GLASS} }}
QFrame#rail {{ {GLASS} }}
QFrame#pill {{ background: {GLASS_FILL}; {GLASS_EDGE} border-radius: 22px; }}
QLabel {{ background: transparent; }}
QLabel#h1 {{ font-family: {FONT_DISPLAY}; font-size: 24pt; font-weight: 700; }}
QLabel#h2 {{ font-family: {FONT_DISPLAY}; font-size: 14pt; font-weight: 700; }}
QLabel#h3 {{ font-family: {FONT_DISPLAY}; font-size: 11pt; font-weight: 600; }}
QLabel#muted, QLabel#caption {{ color: {MUTED}; }}
QLabel#caption {{ font-size: 8pt; font-weight: 600; }}
QLabel#score {{ font-family: {MONO}; font-size: 32pt; font-weight: 500; }}

QPushButton {{ background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.09);
    border-top-color: rgba(255,255,255,0.14); border-radius: 8px; padding: 6px 14px; font-weight: 500; }}
QPushButton:hover {{ background: rgba(255,255,255,0.10); border-color: rgba(255,255,255,0.16); }}
QPushButton:pressed {{ background: rgba(255,255,255,0.04); }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:checked {{ background: rgba(42,165,149,0.22); border: 1px solid {ACCENT}; color: white; }}
QPushButton:disabled {{ color: {SUBTLE}; background: rgba(255,255,255,0.03); border-color: rgba(255,255,255,0.05); }}
QPushButton#accent {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3cc2af, stop:1 #22917f);
    border: 1px solid rgba(255,255,255,0.10); border-top-color: rgba(255,255,255,0.32); border-radius: 8px;
    padding: 7px 18px; font-weight: 600; color: white; }}
QPushButton#accent:hover {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #4ad3bf, stop:1 #27a08d); }}
QPushButton#accent:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton#accent:focus {{ border-color: #9be8dc; }}
QPushButton#accent:disabled {{ background: rgba(255,255,255,0.05); border-color: rgba(255,255,255,0.06);
    color: {SUBTLE}; }}
QPushButton#round {{ background: white; border: none; border-radius: 24px; }}
QPushButton#round:hover {{ background: #e3e8eb; }}
QPushButton#ghost {{ background: transparent; border: 1px solid transparent; border-radius: 8px; padding: 6px; }}
QPushButton#ghost:hover {{ background: rgba(255,255,255,0.08); }}
QPushButton#ghost:pressed {{ background: rgba(255,255,255,0.04); }}
QPushButton#ghost:checked {{ background: rgba(42,165,149,0.22); }}
QToolButton#rail {{ background: transparent; border: 1px solid transparent; border-radius: 10px; padding: 6px 2px;
    font-size: 8pt; color: #c9d3d9; }}
QToolButton#rail:hover {{ background: rgba(255,255,255,0.08); color: white; }}
QToolButton#rail:pressed {{ background: rgba(255,255,255,0.04); }}
QToolButton#rail:checked {{ background: rgba(42,165,149,0.24); border-color: rgba(42,165,149,0.55); color: white; }}
QToolButton#rail:disabled {{ color: {SUBTLE}; }}
QToolButton#tool {{ background: transparent; border: none; border-radius: 8px; padding: 6px; }}
QToolButton#tool:hover {{ background: rgba(255,255,255,0.08); }}
QToolButton#tool:pressed {{ background: rgba(255,255,255,0.04); }}
QToolButton#tool:checked {{ background: rgba(42,165,149,0.22); }}
QToolButton {{ border-radius: 8px; }}
QToolButton:hover {{ background: rgba(255,255,255,0.08); }}

QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QDateEdit, QPlainTextEdit {{ background: rgba(0,0,0,0.22);
    border: 1px solid rgba(255,255,255,0.09); border-radius: 8px; padding: 5px 9px;
    selection-background-color: {ACCENT_DIM}; }}
QDoubleSpinBox, QSpinBox, QDateEdit {{ font-family: {MONO}; }}
QLineEdit:hover, QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover, QDateEdit:hover, QPlainTextEdit:hover {{
    border-color: rgba(255,255,255,0.16); }}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus, QDateEdit:focus, QPlainTextEdit:focus {{
    border-color: {ACCENT}; background: rgba(0,0,0,0.30); }}
QLineEdit:disabled, QComboBox:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled {{ color: {SUBTLE}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QLineEdit#casename {{ background: transparent; border: none; border-bottom: 1px solid rgba(255,255,255,0.18);
    border-radius: 0; font-size: 20pt; font-weight: 600; padding: 2px 0; }}
QLineEdit#casename:focus {{ border-bottom: 1px solid {ACCENT}; }}
QCalendarWidget QWidget {{ background: {SURFACE_2}; }}
QComboBox QAbstractItemView {{ background: {SURFACE_2}; border: 1px solid {BORDER_STRONG}; outline: none;
    selection-background-color: {ACCENT_DIM}; padding: 4px; }}
QCheckBox, QRadioButton {{ spacing: 7px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; }}
QCheckBox::indicator:unchecked {{ background: rgba(0,0,0,0.25); border: 1px solid rgba(255,255,255,0.22);
    border-radius: 5px; }}
QCheckBox::indicator:unchecked:hover {{ border-color: {MUTED}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border: 1px solid {ACCENT_HOVER}; border-radius: 5px; }}
QRadioButton::indicator:unchecked {{ background: rgba(0,0,0,0.25); border: 1px solid rgba(255,255,255,0.22);
    border-radius: 8px; }}
QRadioButton::indicator:unchecked:hover {{ border-color: {MUTED}; }}
QRadioButton::indicator:checked {{ background: {ACCENT}; border: 4px solid {SURFACE_2}; border-radius: 8px; }}
QSlider::groove:horizontal {{ height: 4px; background: rgba(255,255,255,0.10); border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #22917f,
    stop:1 #3cc2af); border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #f4f8fa; border: 2px solid {BG}; width: 12px; height: 12px;
    margin: -6px 0; border-radius: 8px; }}
QSlider::handle:horizontal:hover {{ background: white; border-color: {ACCENT}; }}
QProgressBar {{ background: rgba(255,255,255,0.07); border: none; border-radius: 3px; height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}

QTableWidget, QTreeWidget, QTextBrowser, QListWidget {{ background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; gridline-color: rgba(255,255,255,0.06);
    outline: none; }}
QHeaderView::section {{ background: rgba(255,255,255,0.05); color: {MUTED}; border: none;
    border-bottom: 1px solid rgba(255,255,255,0.08); padding: 5px; font-weight: 600; }}
QTableWidget::item:selected, QTreeWidget::item:selected, QListWidget::item:selected {{
    background: rgba(42,165,149,0.25); color: white; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: rgba(255,255,255,0.14); border-radius: 3px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: rgba(255,255,255,0.24); }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: rgba(255,255,255,0.14); border-radius: 3px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QMenu {{ background: {SURFACE_2}; border: 1px solid {BORDER_STRONG}; border-radius: 10px; padding: 5px; }}
QMenu::item {{ padding: 6px 22px 6px 14px; border-radius: 6px; }}
QMenu::item:selected {{ background: {SURFACE_3}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}
QToolTip {{ background: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER_STRONG}; padding: 4px 7px; }}
QMessageBox, QDialog {{ background: {SURFACE}; }}

QTabBar#cases::tab {{ background: transparent; color: {MUTED}; border: 1px solid transparent; border-radius: 10px;
    padding: 5px 14px; margin: 0 2px; min-width: 120px; max-width: 220px; }}
QTabBar#cases::tab:selected {{ background: {GLASS_FILL}; color: {TEXT};
    border: 1px solid rgba(255,255,255,0.10); border-top-color: rgba(255,255,255,0.20); font-weight: 600; }}
QTabBar#cases::tab:hover:!selected {{ background: rgba(255,255,255,0.05); color: {TEXT}; }}
QTabWidget::pane {{ border: none; border-top: 1px solid rgba(255,255,255,0.08); }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 7px 12px; border: none;
    border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; font-weight: 600; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; }}
"""

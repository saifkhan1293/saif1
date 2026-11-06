# -*- coding: utf-8 -*-
"""Formation Lap 02 cards as true SVG vector.

Text stays live <text> (editable in Illustrator / Figma / Inkscape) and the
Anton face is embedded as base64 @font-face, so each file renders correctly on
a machine that doesn't have Anton installed.
"""
from PIL import ImageFont
import base64
import os

from pathlib import Path

# The Anton face lives in the repo at content/fonts/, resolved relative to THIS file.
# It used to be read from a Claude session scratchpad, which was deleted: both generators
# were already broken and the 61 rendered cards could not be reproduced. The face was
# recovered from the base64 @font-face embedded in the SVGs (all 13 byte-identical,
# sha256 a4ba3a92350ebb03..., 170812 bytes, Anton Regular). Anton is OFL, so it ships here.
_HERE = Path(__file__).resolve().parent
_FONTS = _HERE.parent / "fonts"

W, H = 1080, 1920
M = 100
WHITE, RED, GREY = "#F3F3F0", "#E10600", "#96968F"
TRACK = -4
TOP = 280

FONT_PATH = str(_FONTS / "Anton-Regular.ttf")
LIGHT_PATH = "C:/Windows/Fonts/ARIALNB.TTF"   # Arial Narrow Bold, a Windows system font: not vendored, not redistributable
OUT = str(_HERE / "svg")
os.makedirs(OUT, exist_ok=True)

with open(FONT_PATH, "rb") as fh:
    ANTON_B64 = base64.b64encode(fh.read()).decode()

HEAD = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
    'viewBox="0 0 %d %d">\n'
    '<style>\n'
    '@font-face{font-family:"Anton";'
    'src:url(data:font/ttf;base64,%s) format("truetype");}\n'
    '.h{font-family:"Anton",sans-serif;letter-spacing:%dpx;}\n'
    '.l{font-family:"Arial Narrow","Arial",sans-serif;font-weight:700;}\n'
    '</style>\n' % (W, H, W, H, ANTON_B64, TRACK)
)


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fit(t, path, target, maxsize=400):
    for s in range(maxsize, 12, -2):
        f = ImageFont.truetype(path, s)
        if f.getbbox(t)[2] - f.getbbox(t)[0] <= target:
            return f, s
    return ImageFont.truetype(path, 12), 12


class Card:
    """Mirrors the raster generator's top-down flow so both stay identical."""

    def __init__(self):
        self.parts = []
        self.y = TOP

    def head(self, text, col=WHITE, maxw=880, after=16, maxsize=400):
        f, size = fit(text, FONT_PATH, maxw, maxsize=maxsize)
        asc, _ = f.getmetrics()
        self.parts.append(
            '<text class="h" x="%d" y="%d" font-size="%d" fill="%s">%s</text>'
            % (M, self.y + asc, size, col, esc(text)))
        self.y += f.getbbox(text)[3] + after
        return self

    def sub(self, text, size=52, col=GREY, after=22):
        f = ImageFont.truetype(LIGHT_PATH, size)
        asc, _ = f.getmetrics()
        self.parts.append(
            '<text class="l" x="%d" y="%d" font-size="%d" fill="%s">%s</text>'
            % (M + 4, self.y + asc, size, col, esc(text)))
        self.y += f.getbbox(text)[3] + after
        return self

    def rect(self, x, y, w, h, fill=None, stroke=None, sw=5):
        a = '<rect x="%d" y="%d" width="%d" height="%d" ' % (x, y, w, h)
        a += 'fill="%s" ' % fill if fill else 'fill="none" '
        if stroke:
            a += 'stroke="%s" stroke-width="%d" ' % (stroke, sw)
        self.parts.append(a + "/>")
        return self

    def circle(self, cx, cy, r, fill=None, stroke=None, sw=5, op=1.0):
        a = '<circle cx="%d" cy="%d" r="%d" ' % (cx, cy, r)
        a += 'fill="%s" ' % fill if fill else 'fill="none" '
        if stroke:
            a += 'stroke="%s" stroke-width="%d" stroke-opacity="%s" ' % (
                stroke, sw, op)
        self.parts.append(a + "/>")
        return self

    def text_at(self, x, y, t, size, col, cls="l"):
        f = ImageFont.truetype(LIGHT_PATH if cls == "l" else FONT_PATH, size)
        asc, _ = f.getmetrics()
        self.parts.append(
            '<text class="%s" x="%d" y="%d" font-size="%d" fill="%s">%s</text>'
            % (cls, x, y + asc, size, col, esc(t)))
        return self

    def gap(self, n):
        self.y += n
        return self

    def save(self, name):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
            fh.write(HEAD + "\n".join(self.parts) + "\n</svg>\n")
        print("wrote", name)


# ------------------------------------------------- 01  three days / 90 minutes
c = Card().head("3 DAYS").gap(40)
seg, bh = 880 // 3, 160
for i, day in enumerate(["FRI", "SAT", "SUN"]):
    x0 = M + i * seg
    c.rect(x0 + 5, c.y, seg - 20, bh, stroke=WHITE)
    c.text_at(x0 + 8, c.y + bh + 18, day, 50, GREY)
c.rect(M + 2 * seg + seg // 2, c.y, 56, bh, fill=RED)
c.y += bh + 100
c.head("90 MINUTES", col=RED, maxw=620).sub("IS THE ACTUAL RACE", 48)
c.save("01-three-days.svg")

# ------------------------------------------------------------- 02  series card
Card().head("FORMATION").head("LAP").gap(30).head("02", col=RED, maxw=220) \
      .save("02-formation-lap.svg")

# ------------------------------------------------------------------ 03  friday
c = Card().head("FRIDAY").gap(50)
bw, bh = 420, 170
for i, t in enumerate(["FP1", "FP2"]):
    x0 = M + i * (bw + 40)
    c.rect(x0, c.y, bw, bh, stroke=WHITE)
    _, s = fit(t, FONT_PATH, bw - 110, maxsize=100)
    c.text_at(x0 + 42, c.y + 40, t, s, WHITE, cls="h")
c.y += bh + 40
c.sub("NOTHING COUNTS. NOBODY SCORES.", 50)
c.save("03-friday.svg")

# -------------------------------------------------------------- 04  three hours
c = Card().head("3 HOURS.").head("THAT'S IT.", col=RED).gap(55)
bw, bh = 270, 150
for i in range(3):
    x0 = M + i * (bw + 35)
    c.rect(x0, c.y, bw, bh, fill=WHITE)
    c.text_at(x0 + 76, c.y + bh + 20, "60 MIN", 44, GREY)
c.y += bh + 90
c.sub("TOTAL TRACK TIME, ALL WEEKEND", 50)
c.save("04-three-hours.svg")

# -------------------------------------------------------------- 05  qualifying
Card().head("QUALIFYING").save("05-qualifying.svg")


# --------------------------------------------------- 06-08  the knockout grids
def knockout(name, title, sub, alive, out, tail, tail_col, note=None):
    """22 slots in fixed positions: filled = still in, red = out this round,
    hollow = already eliminated. Same geometry on all three cards."""
    c = Card().head(title, maxsize=190).sub(sub, 50, after=36)
    r, step = 38, 136
    gy = c.y + r
    for i in range(22):
        col, row = i % 6, i // 6
        cx, cy = M + 38 + col * step, gy + row * step
        if i < alive:
            c.circle(cx, cy, r, fill=WHITE)
        elif i < alive + out:
            c.circle(cx, cy, r, fill=RED)
        else:
            c.circle(cx, cy, r, stroke=GREY, op=0.5)
    c.y = gy + 3 * step + r + 60
    c.head(tail, col=tail_col, maxw=880, maxsize=150)
    if note:
        c.sub(note, 46)
    c.save(name)


knockout("06-q1.svg", "Q1", "18 MINUTES \u00b7 22 CARS", 16, 6, "6 OUT", RED,
         note="LOCKED INTO P17\u2013P22")
knockout("07-q2.svg", "Q2", "15 MINUTES \u00b7 16 CARS", 10, 6, "6 OUT", RED,
         note="LOCKED INTO P11\u2013P16")
knockout("08-q3.svg", "Q3", "THE TOP 10", 10, 0, "ONE SHOT AT POLE", WHITE)

# -------------------------------------------------------------- 09  zero points
Card().head("0 POINTS", col=RED).gap(16) \
      .sub("QUALIFYING SETS YOUR GRID SLOT.", 52, after=10) \
      .sub("IT SCORES YOU NOTHING.", 52).save("09-zero-points.svg")

# ------------------------------------------------------------------ 10  sunday
Card().head("SUNDAY").head("THE RACE", col=RED).save("10-sunday.svg")

# ---------------------------------------------------------- 11  sprint weekend
c = Card().head("SPRINT").head("WEEKEND", col=RED).gap(50)
for tag, txt in [("FRI", "FP1  \u00b7  SPRINT QUALI"),
                 ("SAT", "SPRINT  \u00b7  QUALIFYING"),
                 ("SUN", "GRAND PRIX")]:
    c.rect(M, c.y, 880, 132, stroke=WHITE, sw=4)
    _, s = fit(tag, FONT_PATH, 140, maxsize=76)
    c.text_at(M + 26, c.y + 32, tag, s, RED, cls="h")
    c.text_at(M + 225, c.y + 44, txt, 48, WHITE)
    c.y += 152
c.save("11-sprint-weekend.svg")

# ------------------------------------------------------------- 12  two races
c = Card().head("2 RACES.").head("1 HOUR.", col=RED).gap(55)
c.sub("NORMAL WEEKEND", 46, after=16)
for i in range(3):
    c.rect(M + i * 200, c.y, 168, 86, fill=WHITE)
c.y += 86 + 60
c.sub("SPRINT WEEKEND", 46, after=16)
c.rect(M, c.y, 168, 86, fill=RED)
c.save("12-two-races.svg")

# ------------------------------------------------------------------- 13  next
Card().head("NEXT:", col=RED, after=6).head("TYRES").save("13-next.svg")

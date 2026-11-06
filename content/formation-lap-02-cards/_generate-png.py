# -*- coding: utf-8 -*-
"""Formation Lap 02 overlay cards - diagrams, not just type."""
from PIL import Image, ImageDraw, ImageFont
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
WHITE = (243, 243, 240, 255)
RED   = (225, 6, 0, 255)
GREY  = (150, 150, 145, 255)
FAINT = (150, 150, 145, 130)

HEAVY = str(_FONTS / "Anton-Regular.ttf")
LIGHT = "C:/Windows/Fonts/ARIALNB.TTF"   # Arial Narrow Bold, a Windows system font: not vendored, not redistributable
OUT = str(_HERE)
os.makedirs(OUT, exist_ok=True)
TOP = 280


def fit(t, path, target, maxsize=400):
    for s in range(maxsize, 12, -2):
        f = ImageFont.truetype(path, s)
        if f.getbbox(t)[2] - f.getbbox(t)[0] <= target:
            return f
    return ImageFont.truetype(path, 12)


class Card:
    """Draws top-down, tracking the real rendered bottom so nothing collides."""

    def __init__(self):
        self.img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)
        self.y = TOP

    def head(self, text, col=WHITE, maxw=880, after=16, maxsize=400):
        f = fit(text, HEAVY, maxw, maxsize=maxsize)
        x = M
        for ch in text:
            self.d.text((x, self.y), ch, font=f, fill=col)
            adv = f.getlength(ch) if ch == " " else (f.getbbox(ch)[2] - f.getbbox(ch)[0])
            x += adv - 4
        self.y = self.d.textbbox((M, self.y), text, font=f)[3] + after
        return self

    def sub(self, text, size=52, col=GREY, after=22):
        f = ImageFont.truetype(LIGHT, size)
        self.d.text((M + 4, self.y), text, font=f, fill=col)
        self.y = self.d.textbbox((M + 4, self.y), text, font=f)[3] + after
        return self

    def gap(self, n):
        self.y += n
        return self

    def save(self, name):
        self.img.save(os.path.join(OUT, name))
        print("wrote", name, "| bottom y =", int(self.y))


# ------------------------------------------------- 01  three days / 90 minutes
c = Card().head("3 DAYS").gap(40)
seg, bh = 880 // 3, 160
for i, day in enumerate(["FRI", "SAT", "SUN"]):
    x0 = M + i * seg
    c.d.rectangle([x0 + 5, c.y, x0 + seg - 15, c.y + bh], outline=WHITE, width=5)
    c.d.text((x0 + 8, c.y + bh + 18), day,
             font=ImageFont.truetype(LIGHT, 50), fill=GREY)
rx = M + 2 * seg + seg // 2
c.d.rectangle([rx, c.y, rx + 56, c.y + bh], fill=RED)
c.y += bh + 100
c.head("90 MINUTES", col=RED, maxw=620).sub("IS THE ACTUAL RACE", 48)
c.save("01-three-days.png")

# ------------------------------------------------------------- 02  series card
c = Card().head("FORMATION").head("LAP").gap(30)
c.head("02", col=RED, maxw=220)
c.save("02-formation-lap.png")

# ------------------------------------------------------------------ 03  friday
c = Card().head("FRIDAY").gap(50)
bw, bh = 420, 170
for i, t in enumerate(["FP1", "FP2"]):
    x0 = M + i * (bw + 40)
    c.d.rectangle([x0, c.y, x0 + bw, c.y + bh], outline=WHITE, width=5)
    ft = fit(t, HEAVY, bw - 110, maxsize=100)
    c.d.text((x0 + 42, c.y + 40), t, font=ft, fill=WHITE)
c.y += bh + 40
c.sub("NOTHING COUNTS. NOBODY SCORES.", 50)
c.save("03-friday.png")

# -------------------------------------------------------------- 04  three hours
c = Card().head("3 HOURS.").head("THAT'S IT.", col=RED).gap(55)
bw, bh = 270, 150
for i in range(3):
    x0 = M + i * (bw + 35)
    c.d.rectangle([x0, c.y, x0 + bw, c.y + bh], fill=WHITE)
    c.d.text((x0 + 76, c.y + bh + 20), "60 MIN",
             font=ImageFont.truetype(LIGHT, 44), fill=GREY)
c.y += bh + 90
c.sub("TOTAL TRACK TIME, ALL WEEKEND", 50)
c.save("04-three-hours.png")

# -------------------------------------------------------------- 05  qualifying
Card().head("QUALIFYING").save("05-qualifying.png")


# ------------------------------------------------- 06-08  the knockout grids
def knockout(name, title, sub, alive, out, tail, tail_col, note=None):
    """22 slots in a fixed grid: filled = still in, red = out this round,
    outline = gone already. Same geometry each card, so the eye tracks it."""
    c = Card().head(title, maxsize=190).sub(sub, 50, after=36)
    r, step = 38, 136
    gy = c.y + r
    for i in range(22):
        col, row = i % 6, i // 6
        cx, cy = M + 42 + col * step, gy + row * step
        box = [cx - r, cy - r, cx + r, cy + r]
        if i < alive:
            c.d.ellipse(box, fill=WHITE)
        elif i < alive + out:
            c.d.ellipse(box, fill=RED)
        else:
            c.d.ellipse(box, outline=FAINT, width=5)
    c.y = gy + 3 * step + r + 60
    c.head(tail, col=tail_col, maxw=880, maxsize=150)
    if note:
        c.sub(note, 46)
    c.save(name)
    return c


knockout("06-q1.png", "Q1", "18 MINUTES \u00b7 22 CARS", 16, 6,
         "6 OUT", RED, note="LOCKED INTO P17\u2013P22")
knockout("07-q2.png", "Q2", "15 MINUTES \u00b7 16 CARS", 10, 6,
         "6 OUT", RED, note="LOCKED INTO P11\u2013P16")
knockout("08-q3.png", "Q3", "THE TOP 10", 10, 0, "ONE SHOT AT POLE", WHITE)

# -------------------------------------------------------------- 09  zero points
c = Card().head("0 POINTS", col=RED).gap(16)
c.sub("QUALIFYING SETS YOUR GRID SLOT.", 52, after=10)
c.sub("IT SCORES YOU NOTHING.", 52)
c.save("09-zero-points.png")

# ------------------------------------------------------------------ 10  sunday
Card().head("SUNDAY").head("THE RACE", col=RED).save("10-sunday.png")

# ---------------------------------------------------------- 11  sprint weekend
c = Card().head("SPRINT").head("WEEKEND", col=RED).gap(50)
for tag, txt in [("FRI", "FP1  \u00b7  SPRINT QUALI"),
                 ("SAT", "SPRINT  \u00b7  QUALIFYING"),
                 ("SUN", "GRAND PRIX")]:
    c.d.rectangle([M, c.y, M + 880, c.y + 132], outline=WHITE, width=4)
    ft = fit(tag, HEAVY, 140, maxsize=76)
    c.d.text((M + 26, c.y + 32), tag, font=ft, fill=RED)
    c.d.text((M + 225, c.y + 44), txt,
             font=ImageFont.truetype(LIGHT, 48), fill=WHITE)
    c.y += 152
c.save("11-sprint-weekend.png")

# ------------------------------------------------------------- 12  two races
c = Card().head("2 RACES.").head("1 HOUR.", col=RED).gap(55)
c.sub("NORMAL WEEKEND", 46, after=16)
for i in range(3):
    c.d.rectangle([M + i * 200, c.y, M + i * 200 + 168, c.y + 86], fill=WHITE)
c.y += 86 + 60
c.sub("SPRINT WEEKEND", 46, after=16)
c.d.rectangle([M, c.y, M + 168, c.y + 86], fill=RED)
c.y += 86
c.save("12-two-races.png")

# ------------------------------------------------------------------- 13  next
Card().head("NEXT:", col=RED, after=6).head("TYRES").save("13-next.png")

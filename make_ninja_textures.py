"""Zeichnet die Texturen der Ninja-Arena (assets/stunt/ninja_*.png): Dojo in einer Vollmondnacht.

    python make_ninja_textures.py [sky side signs drum roof]
"""
import math
import random
import sys

from make_logo import NUR
from make_loop_textures import flames
from make_pool_textures import ducksher, grain
from make_stunt_textures import CYAN, EXE, HF, INK, LIME, ORA, PINK, PO, WHITE, YEL, halftone, microduck, page, splat, star

RED, NIGHT = "#d81e2c", "#08101f"
KANJI = 'style="font-family:\'Yu Mincho\',\'Yu Gothic\',\'MS Gothic\',\'Noto Serif CJK JP\',serif;font-weight:900"'


def pagoda(x, y, s, col, lit, n=4):
    b = ""
    for i in range(n):
        w, z = s * (1 - .17 * i), y - i * s * .42
        b += f'<rect x="{x - w * .30:.0f}" y="{z - s * .30:.0f}" width="{w * .60:.0f}" height="{s * .32:.0f}" fill="{col}"/>'
        for k in range(-2, 3):
            b += f'<rect x="{x + k * w * .11 - w * .035:.0f}" y="{z - s * .24:.0f}" width="{w * .07:.0f}" height="{s * .16:.0f}" fill="{lit}" opacity=".9"/>'
        t = z - s * .28
        b += f'<path d="M{x - w * .62:.0f},{t - s * .05:.0f} Q{x - w * .40:.0f},{t:.0f} {x - w * .34:.0f},{t:.0f} H{x + w * .34:.0f} Q{x + w * .40:.0f},{t:.0f} {x + w * .62:.0f},{t - s * .05:.0f} Q{x + w * .30:.0f},{t - s * .10:.0f} {x + w * .20:.0f},{t - s * .17:.0f} H{x - w * .20:.0f} Q{x - w * .30:.0f},{t - s * .10:.0f} {x - w * .62:.0f},{t - s * .05:.0f} Z" fill="{col}" stroke="{lit}" stroke-width="{s * .012:.1f}"/>'
    return b + f'<rect x="{x - s * .012:.0f}" y="{y - n * s * .42 - s * .38:.0f}" width="{s * .024:.0f}" height="{s * .42:.0f}" fill="{lit}"/>'


def sky():
    """Rundhorizont: Vollmond, Berge im Nebel, Pagoden, Kirschbluetenzweige."""
    rng, w, h = random.Random(3), 6144, 1536
    b = ('<defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#040816"/><stop offset=".40" stop-color="#0a1b3f"/><stop offset=".62" stop-color="#1d3d74"/><stop offset=".74" stop-color="#5b5f9c"/><stop offset=".80" stop-color="#c0607f"/></linearGradient>'
         '<radialGradient id="m"><stop offset="0" stop-color="#ffd9b0" stop-opacity=".6"/><stop offset="1" stop-color="#ff8a70" stop-opacity="0"/></radialGradient></defs>' f'<rect width="{w}" height="{h}" fill="url(#s)"/>')
    for _ in range(600):
        b += f'<circle cx="{rng.uniform(0, w):.0f}" cy="{rng.uniform(0, .5 * h):.0f}" r="{rng.uniform(1, 3.2):.1f}" fill="#fff" opacity="{rng.uniform(.3, 1):.2f}"/>'
    b += '<circle cx="2300" cy="860" r="420" fill="url(#m)"/><circle cx="2300" cy="860" r="150" fill="#ffe7c4"/>' + "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#f0c9a0"/>' for x, y, r in ((2250, 820, 25), (2350, 910, 33), (2330, 800, 15), (2240, 915, 14)))
    y0 = 1190
    for k, (a, c) in enumerate(((210, "#24406f"), (150, "#1a2f59"), (90, "#122144"))):
        f = lambda x: y0 - 20 - a * (.55 + .45 * math.sin(2 * math.pi * (3 + 2 * k) * x / w + k * 2) * math.cos(2 * math.pi * (5 + k) * x / w))
        b += f'<path d="M0,{h} ' + " ".join(f"L{x},{f(x % w):.0f}" for x in range(0, w + 1, 32)) + f' L{w},{h} Z" fill="{c}"/>'
    for i in range(12):                                                              # Nebelbaender
        b += f'<ellipse cx="{rng.uniform(0, w):.0f}" cy="{y0 - rng.uniform(0, 110):.0f}" rx="{rng.uniform(300, 700):.0f}" ry="{rng.uniform(10, 24):.0f}" fill="#b9c6f0" opacity=".16"/>'
    for x, s, n in ((620, 110, 4), (1500, 140, 5), (2840, 95, 3), (3250, 130, 4), (3900, 165, 5), (4800, 105, 3), (5620, 140, 5)):
        b += pagoda(x, y0 + 40, s, "#0b1226", "#ffb347", n)
    b += f'<rect y="{y0 + 30}" width="{w}" height="{h - y0}" fill="#070c1a"/>'
    for _ in range(320):
        b += f'<circle cx="{rng.uniform(0, w):.0f}" cy="{y0 + rng.uniform(20, 60):.0f}" r="{rng.uniform(3, 8):.1f}" fill="{rng.choice(["#ffb347", "#ff6b5a", "#ffd9a0"])}"/>'
    page("ninja_sky", w, h, b, NIGHT)


def side():
    """Seitenwand der Rampe (2.2 m x .65 m)."""
    rng, w, h = random.Random(8), 3072, 900
    b = f'<rect width="{w}" height="{h}" fill="#10131f"/>' + halftone(0, 0, w * .8, h, 40, "#3a1020", .9)
    b += f'<circle cx="640" cy="430" r="330" fill="{RED}"/>' + microduck(640, 470, 640, WHITE, 1, -6)
    b += flames(w, 800, 220, 14, RED, rng) + flames(w, 850, 150, 16, ORA, rng) + ducksher(1450, 640, 620, NUR, False, -4)
    page("ninja_side", w, h, b, "#10131f")


def signs():
    rng = random.Random(5)
    w, h = 2048, 640                                                                 # Leuchtschild
    b = f'<rect width="{w}" height="{h}" fill="#0c0f1c"/>' + halftone(0, 0, w, h, 36, "#5a1020", .9) + f'<rect x="22" y="22" width="{w - 44}" height="{h - 44}" fill="none" stroke="{RED}" stroke-width="20"/>'
    b += f'<circle cx="330" cy="320" r="225" fill="{RED}"/><text x="330" y="425" font-size="300" text-anchor="middle" fill="{WHITE}" {KANJI}>忍</text>'
    t = lambda y, s, c, tx: f'<text x="1270" y="{y}" font-size="{s}" text-anchor="middle" fill="{c}" stroke="{INK}" stroke-width="30" paint-order="stroke" letter-spacing="-6">{tx}</text>'
    page("ninja_sign", w, h, b + t(300, 235, YEL, "DOJO OF") + t(540, 270, WHITE, "DOOM"), "#0c0f1c")
    w, h = 1536, 512                                                                 # Banner
    b = f'<rect width="{w}" height="{h}" fill="{YEL}"/>' + halftone(0, 0, 900, h, 30, ORA, .8) + f'<image href="{HF}" x="70" y="86" width="368" height="340"/>'
    b += f'<text x="960" y="230" font-size="150" text-anchor="middle" fill="{INK}" letter-spacing="-6">Hugging Face</text><rect x="520" y="296" width="880" height="150" rx="24" fill="{WHITE}"/><image href="{PO}" x="560" y="308" width="110" height="126"/><text x="1035" y="402" font-size="84" text-anchor="middle" fill="{INK}" letter-spacing="-3">Pollen Robotics</text>'
    page("ninja_banner", w, h, b, YEL)
    w, h = 512, 1536                                                                 # Stofffahnen
    for nm, bg, fg, s in (("ninja_flag_a", RED, WHITE, PINK), ("ninja_flag_b", "#12172a", YEL, RED)):
        b = f'<rect width="{w}" height="{h}" fill="{bg}"/><rect x="26" y="26" width="{w - 52}" height="{h - 52}" fill="none" stroke="{fg}" stroke-width="12"/><circle cx="256" cy="330" r="180" fill="{fg}"/><text x="256" y="416" font-size="240" text-anchor="middle" fill="{bg}" {KANJI}>{"忍" if nm.endswith("a") else "鴨"}</text>' + microduck(256, 960, 560, s, 1, 0)
        page(nm, w, h, b, bg)
    w, h = 768, 768                                                                  # Buzzer
    b = f'<rect width="{w}" height="{h}" fill="#ff2a35"/><circle cx="384" cy="384" r="350" fill="#ff4a50"/><circle cx="384" cy="384" r="350" fill="none" stroke="{WHITE}" stroke-width="26"/><text x="384" y="455" font-size="200" text-anchor="middle" fill="{WHITE}" stroke="{INK}" stroke-width="24" paint-order="stroke">QUACK!</text>'.replace('font-size="200"', 'font-size="150"')
    page("ninja_buzzer", w, h, b, "#ff2a35")


def drum():
    """Trommelfell der Taiko."""
    b = f'<rect width="768" height="768" fill="#f3e2c0"/>' + grain(4, ".02", .3) + f'<circle cx="384" cy="384" r="372" fill="none" stroke="#7a1512" stroke-width="30"/><circle cx="384" cy="384" r="200" fill="{INK}"/><text x="384" y="478" font-size="260" text-anchor="middle" fill="#f3e2c0" {KANJI}>鴨</text>'
    page("ninja_drum", 768, 768, b, "#f3e2c0")


def roof():
    """Dachziegel, kachelbar."""
    b = '<rect width="512" height="512" fill="#1b2b48"/>'
    for j in range(8):
        for i in range(-1, 9):
            b += f'<path d="M{i * 64 + (j % 2) * 32},{j * 64} h64 v36 a32,28 0 0 1 -64,0 Z" fill="{["#27406b", "#223862", "#2c4a7a"][(i + j) % 3]}" stroke="#0d1628" stroke-width="5"/>'
    page("ninja_roof", 512, 512, b, "#1b2b48")


if __name__ == "__main__":
    if EXE is None:
        sys.exit("kein Chrome/Edge gefunden; BROWSER_EXE setzen")
    for f in (sky, side, signs, drum, roof):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()

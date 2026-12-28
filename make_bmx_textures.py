"""Zeichnet die Texturen des BMX-Parks (assets/stunt/bmx_*.png).

    python make_bmx_textures.py [sky dirt grass sign balloons]
"""
import math
import random
import sys

from make_stunt_textures import CYAN, EXE, HF, INK, ORA, PINK, PO, WHITE, YEL, halftone, page, star


def noise(i, f, col, op, seed, gain=1.6, off=-.72):
    return (f'<defs><filter id="{i}" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency="{f}" numOctaves="5" seed="{seed}" stitchTiles="stitch"/>'
            f'<feColorMatrix values="0 0 0 0 {col[0]}  0 0 0 0 {col[1]}  0 0 0 0 {col[2]}  {gain} 0 0 0 {off}"/></filter></defs><rect width="100%" height="100%" filter="url(#{i})" opacity="{op}"/>')


def sky():
    """Rundum-Panorama: Abendhimmel, Sonne, Bergketten, Kiefernwald. Links und rechts passend."""
    rng, w, h, hz = random.Random(4), 8192, 2048, 1720
    b = ('<defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1c2f7a"/><stop offset=".34" stop-color="#7a4fae"/><stop offset=".56" stop-color="#f0688a"/><stop offset=".72" stop-color="#ff9a52"/><stop offset=".85" stop-color="#ffd98a"/></linearGradient>'
         '<radialGradient id="g"><stop offset="0" stop-color="#fff3c4" stop-opacity="1"/><stop offset=".25" stop-color="#ffd27a" stop-opacity=".7"/><stop offset="1" stop-color="#ff9a52" stop-opacity="0"/></radialGradient></defs>'
         f'<rect width="{w}" height="{h}" fill="url(#s)"/>')
    sx = 5300; b += f'<circle cx="{sx}" cy="1330" r="1000" fill="url(#g)"/><circle cx="{sx}" cy="1330" r="150" fill="#fff6d2"/>'
    for _ in range(46):                                                                 # Wolkenbaender, von unten angestrahlt
        x, y, s = rng.uniform(0, w), rng.uniform(250, 1250), rng.uniform(.5, 1.5)
        for _ in range(9):
            X, Y, rx, ry = x + rng.uniform(-300, 300) * s, y + rng.uniform(-20, 20) * s, rng.uniform(90, 240) * s, rng.uniform(12, 30) * s
            for o in (0, -w, w):
                b += f'<ellipse cx="{X + o:.0f}" cy="{Y + 9:.0f}" rx="{rx:.0f}" ry="{ry:.0f}" fill="#ffb27a" opacity=".28"/><ellipse cx="{X + o:.0f}" cy="{Y:.0f}" rx="{rx:.0f}" ry="{ry:.0f}" fill="#f7c6d8" opacity=".25"/>'
    for base, amp, col, n in ((1500, 300, "#a8659b", 5), (1580, 210, "#7d4a86", 7), (1660, 130, "#54386d", 11)):      # Bergketten, periodisch
        ph = [(m, rng.uniform(0, 6.28), rng.uniform(.4, 1) / (1 + .22 * abs(m - n))) for m in range(2, 4 * n)]; f = lambda x: sum(a * abs(math.sin(math.pi * m * x / w + p)) for m, p, a in ph) / sum(a for _, _, a in ph)
        pts = [(x, base - amp * (2.6 * f(x) - .95)) for x in range(0, w + 1, 16)]; b += f'<path d="M0,{h} ' + " ".join(f"L{x},{y:.0f}" for x, y in pts) + f' L{w},{h} Z" fill="{col}"/>'
    for col, y0, hh, n in (("#3a2a55", hz - 10, 150, 420), ("#241b3d", hz + 60, 210, 330)):   # Kiefern
        for i in range(n):
            x, s = i * w / n + rng.uniform(-8, 8), hh * rng.uniform(.6, 1.15); q = s * .20
            b += f'<path d="M{x:.0f},{y0 - s:.0f} L{x + q * .6:.0f},{y0 - s * .55:.0f} L{x + q * .3:.0f},{y0 - s * .55:.0f} L{x + q:.0f},{y0 + 6:.0f} L{x - q:.0f},{y0 + 6:.0f} L{x - q * .3:.0f},{y0 - s * .55:.0f} L{x - q * .6:.0f},{y0 - s * .55:.0f} Z" fill="{col}"/>'
        b += f'<rect y="{y0}" width="{w}" height="{h - y0}" fill="{col}"/>'
    page("bmx_sky", w, h, b, "#f0688a")


def dirt():
    rng, w = random.Random(2), 1024; b = f'<rect width="{w}" height="{w}" fill="#a9683a"/>' + noise("a", ".008", (.35, .17, .08), .75, 3) + noise("b", ".05", (.86, .60, .38), .55, 8) + noise("c", ".35", (.22, .11, .05), .55, 5)
    for _ in range(240):
        x, y, r = rng.uniform(12, w - 12), rng.uniform(12, w - 12), rng.uniform(2, 8); b += f'<ellipse cx="{x + 2:.0f}" cy="{y + 3:.0f}" rx="{r * 1.3:.1f}" ry="{r:.1f}" fill="#4a2814" opacity=".7"/><ellipse cx="{x:.0f}" cy="{y:.0f}" rx="{r * 1.2:.1f}" ry="{r * .9:.1f}" fill="{rng.choice(["#c79a72", "#8c6a52", "#d9b48c"])}"/>'
    page("bmx_dirt", w, w, b, "#a9683a")
    b = f'<rect width="{w}" height="{w}" fill="#8f5530"/>' + noise("a", ".006 .02", (.72, .46, .28), .6, 3) + noise("c", ".4", (.22, .11, .05), .45, 5)      # Fahrspur: glatt gefahren, Reifenspuren in Laengsrichtung
    for y in (430, 505, 560, 610):
        b += "".join(f'<rect x="{x}" y="{y + 5 * math.sin(2 * math.pi * x / w * 2 + y):.0f}" width="11" height="16" rx="3" fill="#5b3018" opacity=".55"/>' for x in range(0, w, 20))
    page("bmx_trail", w, w, b, "#8f5530")


def grass():
    rng, w = random.Random(5), 1024; b = f'<rect width="{w}" height="{w}" fill="#5f8a35"/>' + noise("a", ".006", (.20, .36, .12), .8, 9) + noise("b", ".04", (.68, .74, .25), .5, 4)
    for _ in range(5200):
        x, y = rng.uniform(0, w), rng.uniform(0, w); b += f'<path d="M{x:.0f},{y:.0f} q{rng.uniform(-5, 5):.0f},-9 {rng.uniform(-9, 9):.0f},-{rng.uniform(10, 24):.0f}" stroke="{rng.choice(["#83ab42", "#48702a", "#a9bf55", "#3a5f24"])}" stroke-width="2.4" fill="none"/>'
    page("bmx_grass", w, w, b, "#5f8a35")


def sign():
    w, h = 2048, 512; b = f'<rect width="{w}" height="{h}" fill="#17202e"/>' + halftone(0, 0, w, h, 38, "#ff6a13", .9) + f'<rect x="18" y="18" width="{w - 36}" height="{h - 36}" rx="34" fill="none" stroke="{WHITE}" stroke-width="16"/>'
    t = lambda x, y, s, c, q, a="middle": f'<text x="{x}" y="{y}" font-size="{s}" text-anchor="{a}" fill="{c}" stroke="{INK}" stroke-width="34" paint-order="stroke" letter-spacing="-6" font-style="italic">{q}</text>'
    b += t(1024, 300, 290, YEL, "BMX PARK") + t(1024, 442, 108, WHITE, "BIG AIR - TINY BIKE") + star(130, 256, 1.7, PINK, -12) + star(w - 130, 256, 1.7, CYAN, 12); page("bmx_sign", w, h, b, "#17202e")
    w, h = 1024, 512
    for n, c, q, r in (("bmx_take1", "#e8303a", "TAKE 1", ""), ("bmx_take2", "#19a35b", "TAKE 2", "")):
        b = f'<rect width="{w}" height="{h}" fill="{WHITE}"/><g transform="skewX(-20)">' + "".join(f'<rect x="{x}" y="0" width="95" height="120" fill="{INK}"/>' for x in range(-40, 1400, 190)) + f'</g><text x="512" y="400" font-size="225" text-anchor="middle" fill="{c}" stroke="{INK}" stroke-width="16" paint-order="stroke" letter-spacing="-8">{q}</text>'; page(n, w, h, b, WHITE)
    st = f'text-anchor="middle" stroke="{INK}" stroke-width="16" paint-order="stroke"'                       # nach sehr vielen Versuchen
    b = b[:b.index("<text")] + f'<text x="512" y="232" font-size="112" fill="{INK}" text-anchor="middle">TAKE</text><text x="430" y="478" font-size="270" fill="#e8303a" letter-spacing="-8" {st}>10</text><text x="730" y="372" font-size="150" fill="#e8303a" {st}>27</text>'; page("bmx_take2", w, h, b, WHITE)


def balloons():
    """Huelle abgerollt: u rundum, v oben nach unten; Logo zweimal, damit es von vorn und hinten passt."""
    w, h, n = 2048, 1024, 16; s = w / n
    for nm, cols, logo, k in (("bmx_balloon_hf", ("#ffd21e", "#ffb400"), HF, 1.08), ("bmx_balloon_po", (WHITE, "#19d3f3"), PO, 1.), ("bmx_balloon_c", (PINK, ORA), None, 1.)):
        b = "".join(f'<rect x="{i * s}" width="{s + 1}" height="{h}" fill="{cols[i % 2]}"/>' for i in range(n)) + f'<rect y="800" width="{w}" height="60" fill="{INK}"/><rect y="150" width="{w}" height="34" fill="{INK}" opacity=".7"/>'
        for x in (512, 1536):
            if logo:
                b += f'<ellipse cx="{x}" cy="480" rx="300" ry="250" fill="{WHITE}"/><image href="{logo}" x="{x - 215 * k}" y="265" width="{430 * k}" height="430"/>'
            else:
                b += star(x, 480, 4.6, YEL)
        page(nm, w, h, b, cols[0])


if __name__ == "__main__":
    if EXE is None:
        sys.exit("kein Chrome/Edge gefunden; BROWSER_EXE setzen")
    for f in (sky, dirt, grass, sign, balloons):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()

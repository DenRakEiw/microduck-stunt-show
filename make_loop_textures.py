"""Zeichnet die Texturen der Looping-Arena (assets/stunt/loop_*.png): Mitternachts-Rummel.

    python make_loop_textures.py [sky ground side signs popcorn tent]
"""
import math
import random
import sys

from make_logo import NUR
from make_pool_textures import ducksher, grain
from make_stunt_textures import CYAN, EXE, HF, INK, LIME, ORA, PINK, PO, WHITE, YEL, bolt, halftone, microduck, page, splat, star

NIGHT = "#0d0a26"


def bulbs(x0, y0, x1, y1, n, r=13):
    """Lichterkette als Rahmen: helle Birnen mit Schein."""
    s = ""
    P = [(x0 + (x1 - x0) * i / n, y) for i in range(n + 1) for y in (y0, y1)]
    m = max(2, round(n * abs(y1 - y0) / abs(x1 - x0)))
    P += [(x, y0 + (y1 - y0) * i / m) for i in range(1, m) for x in (x0, x1)]
    for i, (x, y) in enumerate(P):
        s += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r * 1.7:.0f}" fill="#ffcf5a" opacity=".35"/><circle cx="{x:.0f}" cy="{y:.0f}" r="{r}" fill="#fff1b8"/>'
    return s


def flames(w, base, h, n, col, rng):
    """Flammenband im Hot-Rod-Stil."""
    d, x, st = f"M0,{base + h} L0,{base}", 0, w / n
    for i in range(n):
        t = h * rng.uniform(.55, 1.0)
        d += f" C{x + st * .15:.0f},{base - t * .5:.0f} {x + st * .55:.0f},{base - t * .45:.0f} {x + st * .75:.0f},{base - t:.0f} C{x + st * .72:.0f},{base - t * .35:.0f} {x + st * .80:.0f},{base - t * .1:.0f} {x + st:.0f},{base}"; x += st
    return f'<path d="{d} L{w},{base + h} Z" fill="{col}"/>'


def sky():
    """Rundhorizont: Nacht, Mond, Achterbahn und Zelte als Schattenriss mit Lichtern."""
    rng, w, h = random.Random(4), 6144, 1536
    b = ('<defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#070719"/><stop offset=".38" stop-color="#1b1048"/><stop offset=".56" stop-color="#5a1a6e"/>'
         '<stop offset=".68" stop-color="#d8456a"/><stop offset=".74" stop-color="#ff9a4a"/></linearGradient><radialGradient id="m"><stop offset="0" stop-color="#ffe9b8" stop-opacity=".55"/><stop offset="1" stop-color="#ffe9b8" stop-opacity="0"/></radialGradient></defs>'
         f'<rect width="{w}" height="{h}" fill="url(#s)"/>')
    for _ in range(700):
        b += f'<circle cx="{rng.uniform(0, w):.0f}" cy="{rng.uniform(0, .5 * h):.0f}" r="{rng.uniform(1, 3.4):.1f}" fill="#fff" opacity="{rng.uniform(.3, 1):.2f}"/>'
    b += '<circle cx="2150" cy="760" r="330" fill="url(#m)"/><circle cx="2150" cy="760" r="112" fill="#fff0c4"/><circle cx="2112" cy="738" r="20" fill="#ecd8a2"/><circle cx="2188" cy="798" r="26" fill="#ecd8a2"/><circle cx="2180" cy="715" r="12" fill="#ecd8a2"/>'
    y0, L = 1130, ("#ffd27a", "#ff7fae", "#7fe9ff", "#fff0c0")
    f = lambda x: 930 + 95 * math.sin(2 * math.pi * 3 * x / w) + 55 * math.sin(2 * math.pi * 7 * x / w + 1)      # Achterbahn
    b += f'<polyline points="{" ".join(f"{x},{f(x):.0f}" for x in range(0, w + 1, 24))}" fill="none" stroke="#2a0f45" stroke-width="16"/>'
    for x in range(0, w, 64):
        b += f'<path d="M{x},{f(x):.0f} V{y0 + 80} M{x},{f(x) + 60:.0f} L{x + 64},{f(x + 64) + 120:.0f}" stroke="#2a0f45" stroke-width="6"/><circle cx="{x}" cy="{f(x) - 8:.0f}" r="6" fill="{L[x // 64 % 4]}"/>'
    for x, r in ((620, 230), (3650, 270), (5200, 210)):                                                            # ferne Riesenraeder
        b += f'<circle cx="{x}" cy="{y0 - r}" r="{r}" fill="none" stroke="#3b1558" stroke-width="12"/>'
        for i in range(16):
            c, s = math.cos(i * math.pi / 8), math.sin(i * math.pi / 8)
            b += f'<path d="M{x},{y0 - r} l{r * c:.0f},{r * s:.0f}" stroke="#3b1558" stroke-width="6"/><circle cx="{x + r * c:.0f}" cy="{y0 - r + r * s:.0f}" r="12" fill="{L[i % 4]}"/>'
    for x in range(100, w, 430):                                                                                  # Zelte
        ww, hh = rng.uniform(220, 380), rng.uniform(150, 260); c = rng.choice(["#7a1f5c", "#3c2a86", "#8c2f3f"])
        b += f'<path d="M{x},{y0 + 90} V{y0 - hh * .35:.0f} Q{x + ww * .35:.0f},{y0 - hh * .45:.0f} {x + ww / 2:.0f},{y0 - hh:.0f} Q{x + ww * .65:.0f},{y0 - hh * .45:.0f} {x + ww:.0f},{y0 - hh * .35:.0f} V{y0 + 90} Z" fill="{c}"/>'
        for k in range(1, 6, 2):
            b += f'<path d="M{x + ww * k / 6:.0f},{y0 + 90} V{y0 - hh * .38:.0f} L{x + ww / 2:.0f},{y0 - hh:.0f} L{x + ww * (k + 1) / 6:.0f},{y0 - hh * .38:.0f} V{y0 + 90} Z" fill="#f3d7b8" opacity=".55"/>'
        b += f'<circle cx="{x + ww / 2:.0f}" cy="{y0 - hh - 10:.0f}" r="12" fill="#fff0c0"/>'
    b += f'<rect y="{y0 + 50}" width="{w}" height="{h - y0}" fill="#1a0c2e"/>'
    for _ in range(900):
        b += f'<circle cx="{rng.uniform(0, w):.0f}" cy="{y0 + rng.uniform(0, 90):.0f}" r="{rng.uniform(3, 8):.1f}" fill="{rng.choice(L)}"/>'
    page("loop_sky", w, h, b, NIGHT)


def ground():
    """Festplatz von oben, 10 m x 6 m; Mitte = Looping."""
    rng, w, h = random.Random(6), 3840, 2304
    b = f'<rect width="{w}" height="{h}" fill="#4a4058"/>' + grain(3, ".04", .7, (.08, .06, .12))
    cx, cy = w / 2, h / 2
    for i in range(24):                                                                                          # Manege: Strahlen
        a, d = i * math.pi / 12, math.pi / 24
        b += f'<path d="M{cx},{cy} L{cx + 900 * math.cos(a):.0f},{cy + 900 * math.sin(a):.0f} L{cx + 900 * math.cos(a + d * 2):.0f},{cy + 900 * math.sin(a + d * 2):.0f} Z" fill="{[PINK, "#2a1750"][i % 2]}" opacity=".85"/>'
    b += f'<circle cx="{cx}" cy="{cy}" r="900" fill="none" stroke="{YEL}" stroke-width="46"/><circle cx="{cx}" cy="{cy}" r="840" fill="none" stroke="{INK}" stroke-width="14"/>'
    for i in range(20):
        a = i * math.pi / 10; b += star(cx + 1000 * math.cos(a), cy + 1000 * math.sin(a), .9, YEL if i % 2 else CYAN, i * 18)
    for x, y, s in ((520, 420, 1), (3300, 1850, -1), (3350, 430, 1), (500, 1900, -1)):
        b += splat(rng, x, y, 190, rng.choice([CYAN, ORA, LIME])) + microduck(x, y, 420, PINK, s, rng.uniform(-12, 12))
    for _ in range(340):                                                                                         # Konfetti, Popcorn
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        b += f'<rect x="{x:.0f}" y="{y:.0f}" width="{rng.uniform(8, 22):.0f}" height="9" fill="{rng.choice([PINK, CYAN, YEL, LIME, WHITE, ORA])}" transform="rotate({rng.uniform(0, 180):.0f} {x:.0f} {y:.0f})" opacity=".85"/>'
    page("loop_ground", w, h, b, "#4a4058")


def side():
    """Seitenwand der Rampe (3 m x 1.15 m)."""
    rng, w, h = random.Random(8), 3072, 1178
    b = f'<rect width="{w}" height="{h}" fill="#150b2b"/>' + halftone(0, 0, w, h * .7, 44, "#3a1a66", .8)
    b += flames(w, 960, 520, 9, "#ff3a1f", rng) + flames(w, 1010, 420, 10, ORA, rng) + flames(w, 1070, 300, 12, YEL, rng)
    b += microduck(520, 640, 760, CYAN, 1, 12) + ducksher(1330, 890, 860, NUR, False, 6) + star(960, 430, 1.8, WHITE, 10)
    page("loop_side", w, h, b, "#150b2b")


def signs():
    rng = random.Random(9)
    w, h = 2048, 768                                                                                             # grosses Leuchtschild
    b = f'<rect width="{w}" height="{h}" fill="#7a0f2c"/>' + halftone(40, 40, w - 80, h - 80, 40, "#a3153a", .9) + flames(w, 690, 330, 11, ORA, rng) + flames(w, 730, 230, 13, YEL, rng)
    t = lambda y, s, c, tx: f'<text x="{w / 2}" y="{y}" font-size="{s}" text-anchor="middle" fill="{c}" stroke="{INK}" stroke-width="40" paint-order="stroke" letter-spacing="-8">{tx}</text>'
    b += t(330, 270, YEL, "THE LOOP") + t(600, 270, WHITE, "OF DEATH") + bulbs(34, 34, w - 34, h - 34, 34)
    page("loop_sign", w, h, b, "#7a0f2c")
    w, h = 1536, 512                                                                                             # Banner ueber dem Start
    b = f'<rect width="{w}" height="{h}" fill="{YEL}"/>' + halftone(0, 0, 900, h, 30, ORA, .8) + f'<image href="{HF}" x="70" y="86" width="368" height="340"/>'
    b += f'<text x="960" y="230" font-size="150" text-anchor="middle" fill="{INK}" letter-spacing="-6">Hugging Face</text><rect x="520" y="296" width="880" height="150" rx="24" fill="{WHITE}"/><image href="{PO}" x="560" y="308" width="110" height="126"/><text x="1035" y="402" font-size="84" text-anchor="middle" fill="{INK}" letter-spacing="-3">Pollen Robotics</text>'
    page("loop_banner", w, h, b, YEL)


def popcorn():
    """Popcornbox: Streifen und Schild."""
    w, h = 1536, 512
    b = "".join(f'<rect x="{x}" width="97" height="{h}" fill="{"#e2203c" if i % 2 else "#fff3e0"}"/>' for i, x in enumerate(range(0, w, 96)))
    b += f'<ellipse cx="{w / 2}" cy="{h / 2}" rx="700" ry="200" fill="{YEL}" stroke="{INK}" stroke-width="16"/><text x="{w / 2}" y="{h / 2 + 62}" font-size="172" text-anchor="middle" fill="#e2203c" stroke="{WHITE}" stroke-width="22" paint-order="stroke" letter-spacing="-8">QUACKCORN</text>'
    page("loop_popcorn", w, h, b, "#fff3e0")


def tent():
    """Zeltbahn, kachelbar: rot-creme gestreift."""
    w, h = 1024, 512
    page("loop_tent", w, h, "".join(f'<rect x="{i * 64}" width="65" height="{h}" fill="{["#e5264f", "#ffe9cf"][i % 2]}"/>' for i in range(16)) + f'<rect y="{h - 40}" width="{w}" height="40" fill="{YEL}"/>' + grain(2, ".02", .25), "#ffe9cf")


if __name__ == "__main__":
    if EXE is None:
        sys.exit("kein Chrome/Edge gefunden; BROWSER_EXE setzen")
    for f in (sky, ground, side, signs, popcorn, tent):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()

"""Zeichnet die Texturen der Hochhaus-Arena (assets/stunt/tower_*.png): Abendsonne ueber der Stadt.

    python make_tower_textures.py [sky glass street roofs side signs]
"""
import math
import random
import sys

from make_logo import NUR
from make_pool_textures import ducksher, grain
from make_stunt_textures import CYAN, EXE, HF, INK, LIME, ORA, PINK, PO, WHITE, YEL, bolt, halftone, microduck, page, splat, star


def sky():
    """Rundhorizont: Sonne, Wolkenbaender, zwei Reihen ferner Hochhaeuser. Horizont bei 60 % der Hoehe."""
    rng, w, h, y0 = random.Random(5), 6144, 1536, 920
    b = ('<defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1f3f8f"/><stop offset=".22" stop-color="#5a62b8"/>'
         '<stop offset=".40" stop-color="#e8749a"/><stop offset=".52" stop-color="#ff9d5c"/><stop offset=".61" stop-color="#ffd98a"/><stop offset=".72" stop-color="#e79a86"/><stop offset="1" stop-color="#4b4470"/></linearGradient>'
         '<radialGradient id="g"><stop offset="0" stop-color="#fff6cf"/><stop offset=".25" stop-color="#ffe08a" stop-opacity=".8"/><stop offset="1" stop-color="#ffb060" stop-opacity="0"/></radialGradient></defs>'
         f'<rect width="{w}" height="{h}" fill="url(#s)"/><circle cx="3300" cy="{y0 - 110}" r="620" fill="url(#g)"/><circle cx="3300" cy="{y0 - 110}" r="105" fill="#fffbe6"/>')
    for _ in range(46):                                        # flache Wolken
        x, y, ww = rng.uniform(0, w), rng.uniform(120, y0 - 170), rng.uniform(160, 620)
        c = "#ffd3b8" if y > 480 else "#f2a5c4"
        for dx in (0, -w):
            b += "".join(f'<ellipse cx="{x + dx + ww * k:.0f}" cy="{y + 14 * abs(k) * 2:.0f}" rx="{ww * (.5 - abs(k) * .5):.0f}" ry="{ww * .055 * (1.4 - abs(k)):.0f}" fill="{c}" opacity=".55"/>' for k in (-.45, -.2, 0, .25, .5))
    for col, win, lo, hi, base in (("#c9748c", "#ffd9a0", 60, 230, y0 + 40), ("#7d4a7c", "#ffd27a", 90, 330, y0 + 130), ("#4a3566", "#ffc95e", 80, 260, y0 + 260)):
        x = 0
        while x < w:
            ww, hh = rng.randint(50, 130), rng.uniform(lo, hi)
            b += f'<rect x="{x}" y="{base - hh:.0f}" width="{ww}" height="{h}" fill="{col}"/>'
            if rng.random() < .3:
                b += f'<rect x="{x + ww * .45:.0f}" y="{base - hh - 60:.0f}" width="6" height="62" fill="{col}"/>'
            for i in range(int(ww / 16) - 1):
                for j in range(int(hh / 22) + 10):
                    if rng.random() < .30:
                        b += f'<rect x="{x + 10 + i * 16}" y="{base - hh + 12 + j * 22:.0f}" width="7" height="11" fill="{win}" opacity=".85"/>'
            x += ww + rng.choice([0, 0, 8, 26])
    page("tower_sky", w, h, b, "#5a62b8")


def glass():
    rng, w, h = random.Random(9), 1024, 1024
    b = f'<rect width="{w}" height="{h}" fill="#20304f"/>'      # Glasfassade, kachelt
    for j in range(8):
        for i in range(8):
            c = rng.choice(["#3b6a9a", "#45789f", "#e58a6a", "#f0a874", "#31557f", "#ffd98a", "#4f86a8"])
            b += f'<rect x="{i * 128 + 7}" y="{j * 128 + 8}" width="114" height="104" fill="{c}"/><polygon points="{i * 128 + 7},{j * 128 + 112} {i * 128 + 60},{j * 128 + 8} {i * 128 + 90},{j * 128 + 8} {i * 128 + 37},{j * 128 + 112}" fill="#fff" opacity=".13"/>'
            if rng.random() < .10:                             # jemand schaut raus
                b += microduck(i * 128 + 64, j * 128 + 74, 92, rng.choice([PINK, CYAN, LIME]), rng.choice([1, -1]))
    page("tower_glass", w, h, b, "#20304f")
    b = f'<rect width="{w}" height="{h}" fill="#a4513c"/>'      # Ziegel, kachelt
    for j in range(64):
        for i in range(17):
            b += f'<rect x="{i * 64 - 32 * (j % 2) + 1}" y="{j * 16 + 1}" width="61" height="13" fill="{rng.choice(["#b45d45", "#9c4a37", "#bd6a4d", "#a8543f"])}"/>'
    for j in range(4):
        for i in range(4):
            x, y = i * 256 + 58, j * 256 + 52
            b += f'<rect x="{x - 10}" y="{y - 10}" width="160" height="176" fill="#f0dcc0"/><rect x="{x}" y="{y}" width="140" height="156" fill="{rng.choice(["#ffd27a", "#33506f", "#2c4260", "#ffbe5c"])}"/><path d="M{x + 70},{y} v156 M{x},{y + 70} h140" stroke="#f0dcc0" stroke-width="8"/>'
    page("tower_brick", w, h, b, "#a4513c")


def street():
    """Strassenkreuzung von oben, winzig weit unten (16 m x 16 m)."""
    rng, w = random.Random(3), 2048
    b = f'<rect width="{w}" height="{w}" fill="#6f6577"/>'
    for _ in range(170):
        x, y = rng.uniform(0, w), rng.uniform(0, w)
        b += f'<rect x="{x:.0f}" y="{y:.0f}" width="{rng.uniform(50, 160):.0f}" height="{rng.uniform(50, 160):.0f}" fill="{rng.choice(["#7d7183", "#8c6f6c", "#5e6a72", "#97806f"])}"/>'
    for a in ("", f' transform="rotate(90 {w / 2} {w / 2})"'):
        s = "".join(f'<rect x="{x}" y="0" width="190" height="{w}" fill="#39364a"/><path d="M{x + 95},0 V{w}" stroke="{YEL}" stroke-width="6" stroke-dasharray="44 34"/><path d="M{x + 4},0 V{w} M{x + 186},0 V{w}" stroke="#d9d0c8" stroke-width="7"/>' for x in (300, 929, 1560))
        for x in (300, 929, 1560):
            for _ in range(17):
                k, y = rng.choice([24, 112]), rng.uniform(0, w - 90)
                s += f'<rect x="{x + k}" y="{y:.0f}" width="46" height="84" rx="13" fill="{rng.choice([YEL, YEL, WHITE, PINK, CYAN, "#d6402f"])}" stroke="{INK}" stroke-width="4"/><rect x="{x + k + 8}" y="{y + 24:.0f}" width="30" height="34" rx="5" fill="{INK}"/><circle cx="{x + k + 10}" cy="{y + (80 if k < 50 else 4):.0f}" r="9" fill="#fff2b0"/><circle cx="{x + k + 36}" cy="{y + (80 if k < 50 else 4):.0f}" r="9" fill="#fff2b0"/>'
        b += f"<g{a}>{s}</g>"
    page("tower_street", w, w, b, "#6f6577")


def roofs():
    rng, w, h = random.Random(11), 2560, 1408                   # Dach B von oben (5.84 x 3.2 m)
    base = lambda c: f'<rect width="{w}" height="{h}" fill="{c}"/>' + grain(4, ".05", .6, (.15, .12, .14)) + "".join(f'<path d="M{x},0 V{h}" stroke="#5d5460" stroke-width="5" opacity=".6"/>' for x in range(0, w, 320)) + "".join(f'<path d="M0,{y} H{w}" stroke="#5d5460" stroke-width="5" opacity=".6"/>' for y in range(0, h, 352))
    b = base("#9a8f95")
    b += f'<circle cx="1950" cy="704" r="560" fill="#e9552f"/><circle cx="1950" cy="704" r="520" fill="#3a3646"/><circle cx="1950" cy="704" r="455" fill="none" stroke="{YEL}" stroke-width="26"/><image href="{HF}" x="1650" y="426" width="600" height="556"/>'
    b += microduck(420, 1130, 380, PINK, 1, -8) + microduck(1130, 1180, 330, CYAN, -1, 8) + star(780, 1220, 2.3, YEL, 12) + bolt(1290, 1180, 0, YEL)
    for _ in range(26):
        x, y = rng.uniform(0, w), rng.uniform(450, 950)
        b += f'<path d="M{x:.0f},{y:.0f} q200,{rng.uniform(-60, 60):.0f} 520,{rng.uniform(-90, 90):.0f}" stroke="{INK}" stroke-width="6" fill="none" opacity=".18"/>'
    page("tower_roof_b", w, h, b, "#9a8f95")
    w = 1856                                                   # Dach A (4.22 x 3.2 m)
    b = base("#857b8a") + splat(rng, 500, 1200, 90, PINK) + splat(rng, 1300, 1230, 110, CYAN) + microduck(880, 1160, 400, LIME, 1, -5)
    page("tower_roof_a", w, h, b, "#857b8a")


def side():
    """Seitenwand der Mega-Rampe (3.65 m x 2.55 m; unterhalb der Bahn sichtbar: links hoch, in der Mitte tief)."""
    rng, w, h = random.Random(21), 3072, 2148
    b = f'<rect width="{w}" height="{h}" fill="#15132a"/>'
    for i, c in enumerate((PINK, ORA, YEL, CYAN)):
        b += f'<path d="M{-200},{620 + i * 74} C700,{560 + i * 74} 1200,{1500 + i * 74} 2100,{1500 + i * 74} S2900,{1330 + i * 74} 3300,{1180 + i * 74}" stroke="{c}" stroke-width="75" fill="none"/>'
    b += splat(rng, 330, 980, 190, "#6a3df0") + splat(rng, 1050, 1200, 130, CYAN) + halftone(20, 900, 900, 800, 40, PINK, .5)
    b += microduck(420, 960, 900, PINK, 1, 14) + ducksher(1420, 1590, 1200, NUR, False, 3)
    b += microduck(2830, 1500, 560, CYAN, 1, -14) + star(2350, 1640, 3, YEL, 10) + bolt(860, 1560, 3, YEL, 12)
    page("tower_side", w, h, b, "#15132a")


def signs():
    w, h = 2560, 1024                                          # ganze Luftschiffhuelle von der Seite
    b = f'<rect width="{w}" height="{h}" fill="#1a0c2e"/>'
    for y, t, c in ((0, 120, PINK), (120, 50, ORA), (170, 28, YEL), (h - 198, 28, YEL), (h - 170, 50, ORA), (h - 120, 120, PINK)):
        b += f'<rect y="{y}" width="{w}" height="{t}" fill="{c}"/>'
    b += f'<rect width="190" height="{h}" fill="{PINK}"/><rect x="190" width="36" height="{h}" fill="{YEL}"/><rect x="{w - 330}" width="36" height="{h}" fill="{YEL}"/><rect x="{w - 294}" width="294" height="{h}" fill="{PINK}"/>'
    b += ducksher(w / 2 - 50, h / 2, 1600, NUR, False)
    page("tower_blimp", w, h, b, "#1a0c2e")
    w, h = 1536, 512
    b = f'<rect width="{w}" height="{h}" fill="{YEL}"/>' + halftone(0, 0, 800, h, 28, ORA, .8)
    b += f'<text x="{w / 2 - 90}" y="215" font-size="170" text-anchor="middle" fill="{WHITE}" stroke="{INK}" stroke-width="30" paint-order="stroke" letter-spacing="-6">DON\'T LOOK</text>'
    b += f'<text x="{w / 2 - 90}" y="415" font-size="210" text-anchor="middle" fill="{PINK}" stroke="{INK}" stroke-width="32" paint-order="stroke" letter-spacing="-6">DOWN!</text>' + microduck(1360, 262, 440, CYAN, -1, 8)
    page("tower_sign", w, h, b, YEL)


if __name__ == "__main__":
    if EXE is None:
        sys.exit("kein Chrome/Edge gefunden; BROWSER_EXE setzen")
    for f in (sky, glass, street, roofs, side, signs):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()

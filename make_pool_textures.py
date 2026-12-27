"""Zeichnet die Texturen der Pool-Arena (assets/stunt/pool_*.png).

Kalifornien, siebziger Jahre, nachts: Sonnenstreifen, Palmen, gesprayte Microducks.
Logos: Hugging Face, Pollen Robotics und das eigene DUCKSHER (make_logo.py).
    python make_pool_textures.py
"""
import math
import random
import sys

import make_logo
from make_stunt_textures import (CYAN, EXE, HF, INK, LIME, ORA, PINK, PO, WHITE, YEL, bolt, brand, halftone, microduck,
                                 page, splat, star)

SUN = ["#ffcf4a", "#ff9a2e", "#f2622e", "#c93a3f"]       # Streifen im Siebziger-Stil
PLASTER = "#a9d3cf"


def grain(seed, f=".012", op=.5, col=(.20, .30, .30), i="n"):
    return (f'<defs><filter id="{i}" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency="{f}" numOctaves="5" seed="{seed}"/>'
            f'<feColorMatrix values="0 0 0 0 {col[0]}  0 0 0 0 {col[1]}  0 0 0 0 {col[2]}  1.6 0 0 0 -.72"/></filter></defs>'
            f'<rect width="100%" height="100%" filter="url(#{i})" opacity="{op}"/>')


def cracks(rng, w, h, n):
    s = ""
    for _ in range(n):
        x, y, a = rng.uniform(0, w), rng.uniform(.2 * h, h), rng.uniform(0, 6.28)
        p = f"M{x:.0f},{y:.0f}"
        for _ in range(rng.randint(5, 12)):
            a += rng.uniform(-.7, .7); x += 30 * math.cos(a); y += 30 * math.sin(a)
            p += f" L{x:.0f},{y:.0f}"
        s += f'<path d="{p}" stroke="#2f4a4c" stroke-width="{rng.uniform(1.5, 3.5):.1f}" fill="none" opacity=".55"/>'
    return s


def skid(rng, w, h, n):
    """Rollspuren in Boegen."""
    s = ""
    for _ in range(n):
        x, y, dx = rng.uniform(0, w), rng.uniform(.45, 1) * h, rng.uniform(150, 420)
        for o in (0, 14):
            s += f'<path d="M{x + o:.0f},{h} Q{x + dx / 2 + o:.0f},{y - h * .4:.0f} {x + dx + o:.0f},{h}" stroke="{INK}" stroke-width="5" fill="none" opacity="{rng.uniform(.12, .3):.2f}"/>'
    return s


def sunstripes(x, y, r, op=1.0):
    return "".join(f'<circle cx="{x}" cy="{y}" r="{r * (1 - .22 * i):.0f}" fill="{c}" opacity="{op}"/>' for i, c in enumerate(reversed(SUN)))


def waves(y, w, t, op=.95):
    """Umlaufende Welle aus vier Streifen; Periode teilt die Breite."""
    s, n = "", 6
    for i, c in enumerate(SUN):
        p = f"M{-w / n / 2:.0f},{y + i * t:.0f}"
        for j in range(2 * n + 2):
            p += f" q{w / n / 4:.0f},{(-1) ** j * 70} {w / n / 2:.0f},0"
        s += f'<path d="{p}" stroke="{c}" stroke-width="{t + 1}" fill="none" opacity="{op}"/>'
    return s


def ducksher(x, y, w, box=(0, 0, 2400, 1350), duck=True, rot=0):
    """DUCKSHER-Logo, Mitte (x, y), Breite w; box = Ausschnitt des Logos."""
    s, h = make_logo.svg("feuer", duck)[0], w * box[3] / box[2]
    s = s[s.index(">") + 1:]
    return (f'<g transform="rotate({rot} {x} {y})"><svg x="{x - w / 2:.0f}" y="{y - h / 2:.0f}" width="{w}" height="{h:.0f}" '
            f'viewBox="{" ".join(map(str, box))}">{s}</g>')


def wall():
    """Beckenwand abgerollt: oben Kachelband, darunter Putz mit Graffiti (w = Umfang)."""
    rng, w, h = random.Random(4), 6144, 600
    b = f'<rect width="{w}" height="{h}" fill="{PLASTER}"/>' + grain(3) + waves(330, w, 30)
    for i in range(12):
        b += splat(rng, (i + rng.uniform(.2, .8)) * w / 12, rng.uniform(.35, .6) * h, rng.uniform(34, 78), rng.choice([PINK, CYAN, ORA, "#6a3df0", YEL]))
    for i, (sc, rot) in enumerate(((PINK, -8), (CYAN, 9), (LIME, -4), (YEL, 7), (PINK, 5), (CYAN, -7))):
        b += microduck((i + .22) * w / 6, h * .47, h * .62, sc, 1 - 2 * (i % 2), rot)
    for i in range(6):
        x = (i + .70) * w / 6
        if i % 2 == 0:
            b += f'<g transform="rotate(-5 {x} 280)"><rect x="{x - 330}" y="190" width="660" height="150" rx="24" fill="{INK}"/>' + brand("hf" if i % 4 == 0 else "po", x - 300, 212, 104, WHITE) + "</g>"
        else:                               # rechts genau dort, wo die Ente hochspringt
            b += ducksher(x + 20, 292, 800, (60, 0, 2280, 1290), rot=-3) if i < 5 else ducksher(5802, 290, 650, (60, 0, 2280, 1290), rot=-3)
    b += halftone(1300, 160, 500, 330, 24, INK, .25) + halftone(4300, 160, 500, 330, 24, INK, .25)
    b += cracks(rng, w, h, 46) + skid(rng, w, h, 40)
    for _ in range(60):                     # Schmutzfahnen unter dem Kachelband
        x, l = rng.uniform(0, w), rng.uniform(40, 220)
        b += f'<rect x="{x:.0f}" y="72" width="{rng.uniform(3, 12):.0f}" height="{l:.0f}" fill="#3d5550" opacity="{rng.uniform(.08, .28):.2f}"/>'
    n = 256
    cols = ["#0f7f93", "#1597aa", "#0c6678", "#f2ead6", "#ff9a2e"]
    for i in range(n):                      # Kachelband
        for j in range(3):
            c = cols[3] if (i + j) % 8 == 0 else cols[4] if (i - j) % 8 == 4 else cols[rng.randrange(3)]
            if rng.random() < .03:
                c = "#7f8f8c"
            b += f'<rect x="{i * w / n + 1:.1f}" y="{j * 24 + 1}" width="{w / n - 2:.1f}" height="22" rx="2" fill="{c}"/>'
    page("pool_wall", w, h, b, PLASTER)


def floor():
    """Beckenboden von oben (3.5 m x 1.9 m)."""
    rng, w, h = random.Random(8), 3072, 1668
    b = f'<rect width="{w}" height="{h}" fill="{PLASTER}"/>' + sunstripes(1536, 900, 620)
    b += f'<g transform="rotate(-6 1536 900)"><image href="{HF}" x="1186" y="590" width="700" height="648"/></g>'
    b += microduck(2260, 860, 560, CYAN, -1, 8) + microduck(800, 860, 560, PINK, 1, -8)
    b += bolt(1180, 1330, 3, YEL, 12) + star(1960, 1330, 3, PINK, 14)
    b += grain(5, ".009", .55) + cracks(rng, w, h, 40)
    for _ in range(34):                     # Linien der Rollschuhe entlang der Fahrlinie
        y, o = 1050 + rng.uniform(-420, 420), rng.uniform(-260, 260)
        for k in (0, 40):
            b += f'<path d="M0,{y + k:.0f} Q{w / 2},{y + o + k:.0f} {w},{y + rng.uniform(-120, 120) + k:.0f}" stroke="{INK}" stroke-width="5" fill="none" opacity="{rng.uniform(.08, .22):.2f}"/>'
    b += f'<circle cx="1536" cy="1420" r="70" fill="#39474a"/>' + "".join(
        f'<circle cx="{1536 + 42 * math.cos(a):.0f}" cy="{1420 + 42 * math.sin(a):.0f}" r="9" fill="#0b1012"/>' for a in [i * math.pi / 4 for i in range(8)])
    for _ in range(90):                     # Laub
        a, x, y = rng.uniform(0, 360), rng.uniform(300, 2800), rng.uniform(500, 1600)
        b += f'<ellipse cx="{x:.0f}" cy="{y:.0f}" rx="16" ry="6" transform="rotate({a:.0f} {x:.0f} {y:.0f})" fill="{rng.choice(["#8a5a24", "#b9772c", "#5f6b2a"])}"/>'
    page("pool_floor", w, h, b, PLASTER)


def deck():
    """Terrasse und Rasen von oben (9 m x 7.2 m, Beckenmitte in der Bildmitte)."""
    rng, w, h = random.Random(6), 3072, 2458
    m = w / 9
    b = f'<rect width="{w}" height="{h}" fill="#26402c"/>'
    for _ in range(2600):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        b += f'<line x1="{x:.0f}" y1="{y:.0f}" x2="{x + rng.uniform(-7, 7):.0f}" y2="{y - rng.uniform(8, 18):.0f}" stroke="{rng.choice(["#37603c", "#1d3323", "#4b7645"])}" stroke-width="3"/>'
    x0, y0, s = w / 2 - 2.75 * m, h / 2 - 1.85 * m, .275 * m
    for i in range(20):
        for j in range(14):
            c = rng.choice(["#c98f63", "#bd8259", "#d29b70", "#b57a53"])
            b += f'<rect x="{x0 + i * s + 2:.0f}" y="{y0 + j * s + 2:.0f}" width="{s - 4:.0f}" height="{s - 4:.0f}" rx="5" fill="{c}"/>'
            if rng.random() < .10:
                b += f'<path d="M{x0 + i * s + 8:.0f},{y0 + j * s + 10:.0f} l{s * .4:.0f},{s * .3:.0f} l{s * .2:.0f},{s * .5:.0f}" stroke="#5a3a26" stroke-width="3" fill="none"/>'
    for i, c in enumerate(SUN):             # Streifen quer ueber die Platten
        b += f'<path d="M{x0},{y0 + 3.05 * m + i * 26:.0f} C{w * .4:.0f},{y0 + 3.05 * m + i * 26:.0f} {w * .45:.0f},{y0 + 3.55 * m + i * 26:.0f} {x0 + 5.5 * m:.0f},{y0 + 3.45 * m + i * 26:.0f}" stroke="{c}" stroke-width="27" fill="none" opacity=".9"/>'
    b += microduck(x0 + .55 * m, y0 + 2.62 * m, 230, PINK, 1, -8) + microduck(x0 + 5.0 * m, y0 + 2.75 * m, 230, CYAN, -1, 8)
    b += grain(9, ".02", .5, (.10, .08, .08))
    page("pool_deck", w, h, b, "#26402c")


def palm(x, y, h, col, rng):
    s = f'<path d="M{x},{y} q{h * .06:.0f},{-h * .5:.0f} {h * .02:.0f},{-h:.0f}" stroke="{col}" stroke-width="{h * .035:.0f}" fill="none"/>'
    for i in range(11):
        a = math.pi * i / 10 + rng.uniform(-.1, .1)
        dx, dy = .36 * h * math.cos(a), -.2 * h * math.sin(a)
        s += f'<path d="M{x + h * .02:.0f},{y - h:.0f} q{dx * .6:.0f},{dy * 1.5:.0f} {dx:.0f},{dy + h * .14:.0f} q{-dx * .45:.0f},{-h * .1:.0f} {-dx:.0f},{-dy - h * .14:.0f}" fill="{col}"/>'
    return s


def night():
    """Rundhorizont: Daemmerung, Mond, Huegel mit Lichtern, Palmen."""
    rng, w, h = random.Random(2), 4096, 1024
    b = ('<defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0a0a24"/><stop offset=".45" stop-color="#2a1450"/>'
         '<stop offset=".72" stop-color="#8a2a66"/><stop offset=".9" stop-color="#f0603c"/></linearGradient>'
         '<radialGradient id="m"><stop offset="0" stop-color="#fff2c8" stop-opacity=".5"/><stop offset="1" stop-color="#fff2c8" stop-opacity="0"/></radialGradient></defs>'
         f'<rect width="{w}" height="{h}" fill="url(#s)"/>')
    for _ in range(420):
        b += f'<circle cx="{rng.uniform(0, w):.0f}" cy="{rng.uniform(0, .6 * h):.0f}" r="{rng.uniform(.8, 2.6):.1f}" fill="#fff" opacity="{rng.uniform(.3, 1):.2f}"/>'
    b += '<circle cx="1420" cy="300" r="260" fill="url(#m)"/><circle cx="1420" cy="300" r="92" fill="#fff3d0"/><circle cx="1390" cy="280" r="16" fill="#ead9ac"/><circle cx="1450" cy="330" r="22" fill="#ead9ac"/>'
    for y, amp, c in ((800, 70, "#3a1746"), (880, 50, "#1d0d2c")):
        ph = rng.uniform(0, 6)
        pts = " ".join(f"{x},{y + amp * math.sin(2 * math.pi * 3 * x / w + ph) + amp * .5 * math.sin(2 * math.pi * 7 * x / w):.0f}" for x in range(0, w + 1, 32))
        b += f'<polygon points="0,{h} {pts} {w},{h}" fill="{c}"/>'
        for _ in range(330):
            x = rng.uniform(0, w)
            b += f'<circle cx="{x:.0f}" cy="{y + amp + rng.uniform(0, 90):.0f}" r="{rng.uniform(1.5, 3.6):.1f}" fill="{rng.choice(["#ffd27a", "#ffb04a", "#fff0c0", "#ff7f9e"])}"/>'
    for x, hh in ((200, 520), (620, 400), (980, 600), (1900, 480), (2300, 640), (2700, 430), (3200, 560), (3700, 470)):
        b += palm(x, h, hh, "#08060f", rng)
    page("pool_night", w, h, b, "#0a0a24")


def house():
    """Flacher Bungalow, Schiebetuer mit Licht, davor Silhouetten."""
    rng, w, h = random.Random(3), 3072, 640
    b = f'<rect width="{w}" height="{h}" fill="#6d3f3a"/>'
    for x in range(0, w, 48):
        b += f'<rect x="{x}" width="4" height="{h}" fill="#4d2a29"/>'
    for x, ww in ((180, 620), (1010, 980), (2260, 620)):
        b += f'<rect x="{x - 16}" y="104" width="{ww + 32}" height="{h - 130 if ww > 900 else 330}" fill="#2a1a1a"/><rect x="{x}" y="120" width="{ww}" height="{h - 160 if ww > 900 else 298}" fill="#ffc766"/>'
        hh = h - 160 if ww > 900 else 298
        for i in range(1, 4):
            b += f'<rect x="{x + i * ww / 4 - 5:.0f}" y="120" width="10" height="{hh}" fill="#2a1a1a"/>'
        b += f'<rect x="{x}" y="120" width="{ww * .13:.0f}" height="{hh}" fill="{ORA}"/><rect x="{x + ww * .87:.0f}" y="120" width="{ww * .13:.0f}" height="{hh}" fill="{ORA}"/>'
    b += sunstripes(1500, 330, 120, .9)
    for x in (320, 480, 2440, 2620):       # Lavalampen
        b += f'<path d="M{x - 18},412 L{x - 10},330 L{x + 10},330 L{x + 18},412 Z" fill="{rng.choice([PINK, "#6a3df0"])}"/><circle cx="{x}" cy="{rng.randint(350, 395)}" r="8" fill="{YEL}"/>'
    page("pool_house", w, h, b, "#6d3f3a")


def fence():
    """Bretterzaun mit gespraytem Schriftzug und Ducks."""
    rng, w, h = random.Random(12), 3072, 420
    b = "".join(f'<rect x="{x}" width="60" height="{h}" fill="{rng.choice(["#8d8478", "#9c9284", "#7d756a", "#a59b8c"])}"/><rect x="{x + 60}" width="4" height="{h}" fill="#2d2823"/>' for x in range(0, w, 64))
    for i in range(7):
        b += splat(rng, (i + .5) * w / 7, rng.uniform(.3, .55) * h, rng.uniform(50, 95), rng.choice([PINK, CYAN, ORA, "#6a3df0"]))
    b += microduck(420, 215, 350, CYAN, 1, -6) + microduck(2650, 215, 350, PINK, -1, 6)
    b += f'<text x="{w / 2}" y="285" font-size="205" text-anchor="middle" fill="{YEL}" stroke="{INK}" stroke-width="26" paint-order="stroke" transform="rotate(-2 {w / 2} 200)" letter-spacing="-8">QUACK &amp; ROLL</text>'
    b += bolt(660, 210, 2.2, YEL, 14) + star(2420, 210, 2.2, WHITE, -12)
    page("pool_fence", w, h, b, "#8d8478")


def small():
    rng = random.Random(1)
    w, h = 1024, 512                       # Kofferradio
    b = f'<rect width="{w}" height="{h}" rx="30" fill="#2a2c36"/><rect x="20" y="20" width="984" height="70" fill="#c9ccd4"/>'
    for i in range(24):
        b += f'<rect x="{330 + i * 15}" y="34" width="3" height="{40 if i % 4 == 0 else 24}" fill="{INK}"/>'
    b += f'<rect x="520" y="30" width="5" height="52" fill="{PINK}"/>'
    for x in (190, 834):
        b += f'<circle cx="{x}" cy="300" r="165" fill="#c9ccd4"/><circle cx="{x}" cy="300" r="145" fill="{INK}"/><circle cx="{x}" cy="300" r="100" fill="#33363f"/><circle cx="{x}" cy="300" r="42" fill="{YEL}"/>'
    b += f'<rect x="372" y="130" width="280" height="150" rx="12" fill="#14151b"/><rect x="392" y="150" width="240" height="110" rx="8" fill="{ORA}"/><circle cx="462" cy="205" r="26" fill="{WHITE}"/><circle cx="562" cy="205" r="26" fill="{WHITE}"/>'
    for i in range(6):
        b += f'<rect x="{376 + i * 47}" y="300" width="40" height="34" rx="5" fill="#c9ccd4"/>'
    b += f'<image href="{HF}" x="455" y="350" width="130" height="120"/>'
    page("pool_radio", w, h, b, "#2a2c36")
    w, h = 1536, 512                        # Dachschild
    b = f'<rect width="{w}" height="{h}" fill="#1a0c2e"/>' + halftone(20, 20, 700, h - 40, 26, "#5a1f86", .8) + halftone(820, 20, 700, h - 40, 26, "#5a1f86", .8)
    b += f'<rect x="12" y="12" width="{w - 24}" height="{h - 24}" rx="20" fill="none" stroke="{PINK}" stroke-width="12"/>' + ducksher(w / 2, h / 2, 1400, (110, 455, 2190, 725), False)
    page("pool_ducksher", w, h, b, "#1a0c2e")
    w, h = 768, 512                         # Verbotsschild
    b = f'<rect width="{w}" height="{h}" fill="{WHITE}"/><rect x="14" y="14" width="{w - 28}" height="{h - 28}" fill="none" stroke="#c22" stroke-width="16"/>'
    b += f'<text x="{w / 2}" y="180" font-size="98" text-anchor="middle" fill="#c22" letter-spacing="-5">NO SKATING</text><text x="{w / 2}" y="290" font-size="62" text-anchor="middle" fill="{INK}">(ducks included)</text>'
    b += f'<text x="{w / 2}" y="410" font-size="52" text-anchor="middle" fill="{INK}">- the caretaker</text>'
    b += splat(rng, 685, 440, 26, PINK) + bolt(85, 400, 1.3, YEL, 12)
    page("pool_sign", w, h, b, WHITE)
    w, h = 768, 448                         # Sprechblase
    b = f'<rect width="{w}" height="{h}" fill="{INK}"/><rect x="14" y="14" width="{w - 28}" height="{h - 28}" fill="{YEL}"/>' + halftone(20, 20, 420, h - 40, 24, ORA, .8)
    b += f'<text x="{w / 2}" y="205" font-size="190" text-anchor="middle" fill="{WHITE}" stroke="{INK}" stroke-width="30" paint-order="stroke" transform="rotate(-4 {w / 2} 200)">HEY!</text>'
    b += f'<text x="{w / 2}" y="370" font-size="112" text-anchor="middle" fill="{PINK}" stroke="{INK}" stroke-width="22" paint-order="stroke" transform="rotate(-4 {w / 2} 360)">GET OUT!</text>'
    page("pool_bubble", w, h, b, INK)
    w, h = 1024, 512                        # Brett von oben
    b = f'<rect width="{w}" height="{h}" fill="#e9e4d4"/>'
    for i, c in enumerate(SUN):
        b += f'<rect y="{120 + i * 70}" width="{w}" height="62" fill="{c}"/>'
    b += grain(7, ".03", .6) + "".join(f'<circle cx="{rng.uniform(0, w):.0f}" cy="{rng.uniform(0, h):.0f}" r="{rng.uniform(4, 16):.0f}" fill="#8d8470" opacity=".5"/>' for _ in range(40))
    page("pool_board", w, h, b, "#e9e4d4")


if __name__ == "__main__":
    if EXE is None:
        sys.exit("kein Chrome/Edge gefunden; BROWSER_EXE setzen")
    only = sys.argv[1:]
    for f in (wall, floor, deck, night, house, fence, small):
        if only and f.__name__ not in only:
            continue
        f()

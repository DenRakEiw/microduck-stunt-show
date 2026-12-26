"""Zeichnet die Texturen der Stunt-Arena (assets/stunt/*.png) mit einem Headless-Browser.

Nur Eigenes (Formen, Spritzer, Holz, Beton) plus die Logos von Hugging Face und
Pollen Robotics aus assets/stunt/src.
    python make_stunt_textures.py
"""
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "assets" / "stunt"
SRC = OUT / "src"
BROWSERS = [os.environ.get("BROWSER_EXE", ""), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/chromium", "/usr/bin/google-chrome"]
EXE = next((b for b in BROWSERS if b and os.path.exists(b)), None)
HF, PO = (SRC / "hugging-face.svg").as_uri(), (SRC / "pollen.svg").as_uri()
INK, WHITE, YEL, PINK, CYAN, ORA, LIME = "#0d0e14", "#f6f4ee", "#ffd21e", "#ff2e7e", "#19d3f3", "#ff6a13", "#b6ff2e"


def splat(rng, x, y, r, col):
    """Farbklecks mit Spritzern und Laufnasen."""
    pts = []
    n = 26
    for i in range(n):
        a = 2 * math.pi * i / n
        k = r * (rng.uniform(0.72, 1.0) if i % 2 else rng.uniform(0.95, 1.35))
        pts.append(f"{x + k * math.cos(a):.1f},{y + k * math.sin(a):.1f}")
    s = f'<polygon points="{" ".join(pts)}" fill="{col}" stroke="{col}" stroke-width="{r * .25:.1f}" stroke-linejoin="round"/>'
    for _ in range(14):
        a, d = rng.uniform(0, 6.28), r * rng.uniform(1.3, 2.1)
        s += f'<circle cx="{x + d * math.cos(a):.1f}" cy="{y + d * math.sin(a):.1f}" r="{r * rng.uniform(.03, .13):.1f}" fill="{col}"/>'
    for _ in range(3):
        dx = rng.uniform(-.6, .6) * r
        s += f'<line x1="{x + dx:.1f}" y1="{y:.1f}" x2="{x + dx:.1f}" y2="{y + r * rng.uniform(1.3, 2.0):.1f}" stroke="{col}" stroke-width="{r * .1:.1f}" stroke-linecap="round"/>'
    return s


def bolt(x, y, s, col, rot=0, stroke=INK):
    p = [(0, -50), (28, -50), (12, -12), (34, -12), (-16, 56), (-2, 6), (-24, 6)]
    q = " ".join(f"{a},{b}" for a, b in p)
    return (f'<g transform="translate({x},{y}) rotate({rot}) scale({s})"><polygon points="{q}" fill="{col}" '
            f'stroke="{stroke}" stroke-width="7" stroke-linejoin="round"/></g>')


def star(x, y, s, col, rot=0, stroke=INK):
    q = " ".join(f"{(50 if i % 2 == 0 else 21) * math.sin(math.pi * i / 5):.1f},{-(50 if i % 2 == 0 else 21) * math.cos(math.pi * i / 5):.1f}" for i in range(10))
    return (f'<g transform="translate({x},{y}) rotate({rot}) scale({s})"><polygon points="{q}" fill="{col}" '
            f'stroke="{stroke}" stroke-width="7" stroke-linejoin="round"/></g>')


def microduck(x, y, h, scarf=PINK, flip=1, rot=0):
    """Microduck auf Rollschuhen als Sticker-Graffiti; Mitte (x, y), Hoehe h. Umrisse nach dem Robotermodell gezeichnet."""
    def wheel(cx, cy, r=43):
        return (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#9fb0bf"/><circle cx="{cx}" cy="{cy}" r="{r * .5:.0f}" fill="{ORA}"/>'
                f'<circle cx="{cx}" cy="{cy}" r="{r * .16:.0f}" fill="{INK}" stroke="none"/>')

    def skate(dx, dy):
        return (f'<g transform="translate({dx},{dy})">' + wheel(312, 790) + wheel(455, 822)
                + f'<path d="M290,735 L300,700 Q322,682 350,700 L380,722 L458,728 L456,772 L440,800 L300,768 Z" fill="{WHITE}"/>'
                + f'<path d="M296,738 L304,702 Q326,686 350,704 L380,724 L458,730 L400,762 Z" fill="{ORA}"/></g>')

    grey, body = "#4a4f5c", ""
    # hinteres Bein, vorderes Bein
    body += f'<path d="M470,470 L545,470 L520,570 L490,590 L535,660 L480,680 L430,580 Z" fill="{grey}"/>' + skate(130, -70)
    body += f'<path d="M340,470 L450,470 L450,560 L350,570 Z" fill="{grey}"/><path d="M325,590 L360,650 L385,725 L325,740 L290,660 Z" fill="{grey}"/>' + skate(0, 0)
    body += f'<path d="M245,520 L330,485 Q362,492 350,540 L300,640 Q276,664 258,636 L230,560 Q230,532 245,520 Z" fill="{WHITE}"/>'
    body += f'<circle cx="318" cy="524" r="11" fill="{INK}" stroke="none"/><circle cx="280" cy="618" r="11" fill="{INK}" stroke="none"/>'
    # Hals, Rumpf, Schal
    body += f'<path d="M400,200 L478,196 L526,360 L462,392 Z" fill="{grey}"/>'
    body += f'<path d="M294,352 Q300,338 330,338 L480,340 Q512,346 512,380 L508,430 Q500,452 470,452 L330,450 Q292,446 292,410 Z" fill="{WHITE}"/>'
    body += f'<path d="M424,322 Q470,352 530,316 L540,352 Q476,392 420,356 Z" fill="{scarf}"/><path d="M430,350 L330,330 L262,366 L340,372 L300,404 L436,372 Z" fill="{scarf}"/>'
    # Kopf: Schnabelwanne, Haube, Visier, Auge
    body += f'<path d="M270,142 L560,112 L672,150 L664,196 L560,214 L330,216 Q272,200 270,142 Z" fill="{ORA}"/>'
    body += f'<path d="M270,150 C274,60 340,36 420,20 L590,-28 C650,-20 676,40 672,150 L528,116 L400,140 Z" fill="{WHITE}"/>'
    body += f'<path d="M528,116 C532,40 560,-14 596,-14 C640,-6 660,50 656,146 Z" fill="#8f8a94"/>'
    body += f'<ellipse cx="598" cy="78" rx="37" ry="47" fill="{YEL}"/><ellipse cx="604" cy="78" rx="15" ry="21" fill="{INK}" stroke="none"/>'
    body += f'<circle cx="609" cy="68" r="6" fill="{WHITE}" stroke="none"/><path d="M334,136 L346,92 Q366,72 386,94 L412,138 Z" fill="{YEL}"/>'
    k = h / 900
    g = f'<g transform="translate({x},{y}) rotate({rot}) scale({k * flip:.4f},{k:.4f}) translate(-455,-420)" stroke-linejoin="round" stroke-linecap="round">'
    flat = re.sub(r' stroke="none"', "", re.sub(r'fill="[^"]*"', "", body))
    return (g + f'<g fill="{WHITE}" stroke="{WHITE}" stroke-width="64">{flat}</g><g fill="{INK}" stroke="{INK}" stroke-width="34">{flat}</g>'
            f'<g stroke="{INK}" stroke-width="13">{body}</g></g>')


def halftone(x0, y0, w, h, step, col, op=1.0):
    s = f'<g fill="{col}" opacity="{op}">'
    for j in range(int(h / step)):
        for i in range(int(w / step)):
            r = step * 0.48 * (1 - i * step / w)
            if r > 0.6:
                s += f'<circle cx="{x0 + (i + .5 * (j % 2)) * step:.0f}" cy="{y0 + j * step:.0f}" r="{r:.1f}"/>'
    return s + "</g>"


def slashes(rng, w, h, cols, n):
    s = ""
    for _ in range(n):
        x, t, c = rng.uniform(-h, w), rng.uniform(.06, .4) * h, rng.choice(cols)
        s += f'<polygon points="{x},{h} {x + t},{h} {x + t + .7 * h},0 {x + .7 * h},0" fill="{c}"/>'
    return s


def page(name, w, h, body, bg):
    html = (f'<!doctype html><meta charset="utf-8"><style>*{{margin:0}}body{{width:{w}px;height:{h}px;overflow:hidden;background:{bg}}}'
            f'svg{{display:block}}text{{font-family:"Arial Black",Impact,sans-serif;font-weight:900}}</style>'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">{body}</svg>')
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        f = SRC / f"_{name}.html"
        f.write_text(html, encoding="utf-8")
        subprocess.run([EXE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                        "--allow-file-access-from-files", f"--user-data-dir={td}", f"--window-size={w},{h}",
                        f"--screenshot={OUT / (name + '.png')}", f.as_uri()], check=True, capture_output=True, timeout=90)
        f.unlink()
    from PIL import Image
    im = Image.open(OUT / f"{name}.png").convert("RGB")
    assert im.size == (w, h), (name, im.size)
    im.save(OUT / f"{name}.png", optimize=True)
    print("saved", name, im.size)


def brand(kind, x, y, h, txt):
    """Logo + Schriftzug, linke obere Ecke (x, y), Logohoehe h."""
    if kind == "hf":
        return (f'<image href="{HF}" x="{x}" y="{y}" width="{h * 1.08}" height="{h}"/>'
                f'<text x="{x + h * 1.25}" y="{y + h * .72}" font-size="{h * .62}" fill="{txt}" letter-spacing="-2">Hugging Face</text>')
    return (f'<rect x="{x - .06 * h}" y="{y - .06 * h}" width="{h * 1.0}" height="{h * 1.12}" rx="{h * .16}" fill="{WHITE}"/>'
            f'<image href="{PO}" x="{x}" y="{y}" width="{h * .88}" height="{h}"/>'
            f'<text x="{x + h * 1.1}" y="{y + h * .72}" font-size="{h * .58}" fill="{txt}" letter-spacing="-2">Pollen Robotics</text>')


def banner(name, kind, bg, cols, txt, seed):
    rng, w, h = random.Random(seed), 2048, 320
    b = slashes(rng, w, h, cols, 7) + halftone(0, 8, 520, h, 22, INK, .35)
    b += splat(rng, 1800, 120, 70, cols[0]) + bolt(1905, 160, 2.0, cols[1], 14) + star(120, 160, 2.0, cols[1], -12)
    b += f'<polygon points="250,300 1640,300 1700,20 310,20" fill="{bg}" stroke="{WHITE}" stroke-width="8"/>'
    b += brand(kind, 420, 70, 180, txt)
    page(name, w, h, b, bg)


def art(name, bg, cols, seed, w=2048, h=512, ducks=2):
    rng = random.Random(seed)
    b = slashes(rng, w, h, cols, 9)
    for i in range(7):
        b += splat(rng, rng.uniform(0, w), rng.uniform(.15, .7) * h, rng.uniform(.10, .22) * h, rng.choice(cols))
    b += halftone(w * .45, 0, w * .4, h, 26, INK, .3)
    for i in range(ducks):
        b += microduck(w * (.25 + .5 * i), h * .5, h * .86, [PINK, CYAN, LIME][i % 3], 1 - 2 * (i % 2), -6 + 12 * (i % 2))
    b += bolt(w * .08, h * .5, h / 170, YEL, 10) + star(w * .5, h * .42, h / 220, WHITE, 12) + bolt(w * .93, h * .45, h / 190, CYAN, -12)
    page(name, w, h, b, bg)


def wood(name, seed, stripes=True):
    """Birkensperrholz, Faser laengs (u), Plattenstoesse und Lackstreifen, Rollspuren."""
    rng, w, h = random.Random(seed), 2048, 512
    b = ('<defs><filter id="g" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency=".004 .11" numOctaves="4" seed="4"/>'
         '<feColorMatrix values="0 0 0 0 .42  0 0 0 0 .26  0 0 0 0 .12  .9 0 0 0 -.25"/></filter></defs>'
         f'<rect width="{w}" height="{h}" fill="#d9ab73"/><rect width="{w}" height="{h}" filter="url(#g)"/>')
    if stripes:
        b += f'<rect y="{h * .06}" width="{w}" height="{h * .07}" fill="{PINK}"/><rect y="{h * .87}" width="{w}" height="{h * .07}" fill="{CYAN}"/>'
    for _ in range(26):
        y, x = rng.uniform(.2, .8) * h, rng.uniform(-200, w)
        b += f'<path d="M{x},{y} q{rng.uniform(150, 400)},{rng.uniform(-24, 24)} {rng.uniform(400, 900)},{rng.uniform(-10, 10)}" stroke="{INK}" stroke-width="{rng.uniform(2, 5):.1f}" fill="none" opacity="{rng.uniform(.10, .28):.2f}"/>'
    for i in range(4):
        x = i * w / 4
        b += f'<rect x="{x}" width="4" height="{h}" fill="#5b3a1c" opacity=".8"/>'
        for y in range(40, h, 72):
            b += f'<circle cx="{x + 20}" cy="{y}" r="5" fill="#5b3a1c"/><circle cx="{x + w / 4 - 16}" cy="{y}" r="5" fill="#5b3a1c"/>'
    page(name, w, h, b, "#d9ab73")


def plaza():
    """Bodenbild: dunkler Beton mit grossem Street-Art-Motiv."""
    rng, w, h = random.Random(5), 3072, 2048
    b = ('<defs><filter id="c" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency=".02" numOctaves="5" seed="9"/>'
         '<feColorMatrix values="0 0 0 0 .75  0 0 0 0 .78  0 0 0 0 .85  .5 0 0 0 -.17"/></filter></defs>'
         f'<rect width="{w}" height="{h}" fill="#25272f"/>')
    for (x, y, r, c) in ((620, 1560, 330, PINK), (1500, 1720, 240, CYAN), (2420, 1500, 360, ORA), (2700, 500, 260, "#6a3df0"), (420, 460, 260, "#6a3df0")):
        b += splat(rng, x, y, r, c)
    b += f'<path d="M-50,1330 C700,1120 1100,1960 1900,1540 S2800,1080 3150,1290" stroke="{YEL}" stroke-width="70" fill="none"/>'
    b += f'<path d="M-50,1430 C700,1220 1100,2060 1900,1640 S2800,1180 3150,1390" stroke="{WHITE}" stroke-width="26" fill="none"/>'
    b += microduck(1150, 1480, 900, PINK, 1, -8) + star(2050, 1800, 2.6, WHITE, 15) + bolt(300, 1780, 3.0, YEL, 15) + bolt(2860, 1720, 3.0, CYAN, -14)
    b += halftone(1700, 1300, 700, 600, 34, INK, .4)
    b += f'<rect width="{w}" height="{h}" filter="url(#c)" opacity=".75"/>'
    for x in range(0, w + 1, 512):
        b += f'<rect x="{x - 3}" width="6" height="{h}" fill="#101117" opacity=".8"/>'
    for y in range(0, h + 1, 512):
        b += f'<rect y="{y - 3}" width="{w}" height="6" fill="#101117" opacity=".8"/>'
    page("plaza", w, h, b, "#25272f")


if __name__ == "__main__":
    if EXE is None:
        sys.exit("kein Chrome/Edge gefunden; BROWSER_EXE setzen")
    banner("banner_hf", "hf", INK, [PINK, CYAN, ORA], WHITE, 1)
    banner("banner_hf_y", "hf", YEL, [INK, ORA, PINK], INK, 2)
    banner("banner_pollen", "po", INK, [CYAN, LIME, PINK], WHITE, 3)
    banner("banner_pollen_p", "po", "#5a2be0", [CYAN, YEL, PINK], WHITE, 4)
    art("art_a", "#17181f", [PINK, CYAN, YEL], 11)
    art("art_b", "#2b1a66", [ORA, CYAN, LIME], 12)
    art("art_ramp", INK, [ORA, PINK, YEL], 13, ducks=1)
    wood("wood", 21)
    plaza()

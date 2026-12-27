"""DUCKSHER-Logo: eigene Flammenbuchstaben mit skatender Microduck, als SVG und PNG.

    python make_logo.py        # -> assets/logo/ducksher*.svg/png
"""
import math
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from make_stunt_textures import EXE, HERE, INK, WHITE, microduck

OUT = HERE / "assets" / "logo"
H = 300                              # Buchstabenhoehe
# Striche je Buchstabe: Punkte (x, y nach oben, 1 = Buchstabenhoehe) mit Breite; Breite 0 = Spitze
F = {
    "D": (.80, [[(.17, -.03, .25), (.17, .3, .27), (.17, .8, .25), (.13, 1.1, .16), (.24, 1.34, .08), (.20, 1.62, 0)],
                [(.10, .90, .18), (.42, .90, .20), (.66, .66, .27), (.66, .33, .27), (.42, .07, .20), (.17, .07, .20)],
                [(.55, .85, .20), (.60, 1.08, .11), (.52, 1.30, 0)]]),
    "U": (.80, [[(.10, 1.52, 0), (.20, 1.28, .10), (.13, 1.0, .22), (.16, .5, .27), (.24, .14, .25), (.42, .05, .20), (.60, .14, .25), (.67, .5, .27),
                 (.67, .95, .24), (.60, 1.2, .13), (.70, 1.46, 0)]]),
    "C": (.74, [[(.72, .74, .05), (.62, .88, .21), (.40, .93, .20), (.18, .72, .26), (.16, .35, .27), (.34, .08, .22), (.58, .10, .20), (.74, .30, 0)],
                [(.42, .88, .20), (.34, 1.12, .13), (.46, 1.36, .07), (.40, 1.60, 0)], [(.60, .85, .18), (.68, 1.05, .09), (.62, 1.24, 0)]]),
    "K": (.82, [[(.17, -.05, .10), (.17, .3, .27), (.17, .8, .25), (.22, 1.1, .15), (.12, 1.32, .07), (.18, 1.56, 0)],
                [(.22, .42, .16), (.45, .66, .22), (.63, .92, .22), (.60, 1.16, .13), (.72, 1.42, 0)],
                [(.34, .56, .20), (.52, .30, .25), (.70, .06, .20), (.88, -.10, 0)]]),
    "S": (.72, [[(.70, .70, .04), (.60, .88, .20), (.36, .93, .21), (.17, .74, .24), (.32, .54, .23), (.55, .42, .24), (.57, .18, .23), (.34, .06, .20),
                 (.12, .12, .17), (.00, .30, 0)], [(.34, .90, .22), (.44, 1.14, .13), (.32, 1.36, .07), (.40, 1.64, 0)], [(.58, .86, .15), (.64, 1.04, .08), (.60, 1.2, 0)]]),
    "H": (.82, [[(.17, -.05, .10), (.17, .3, .27), (.17, .8, .25), (.10, 1.1, .15), (.20, 1.30, .07), (.15, 1.50, 0)],
                [(.66, -.05, .10), (.66, .3, .27), (.66, .8, .25), (.72, 1.1, .16), (.62, 1.34, .08), (.70, 1.60, 0)], [(.12, .47, .20), (.70, .52, .20)]]),
    "E": (.68, [[(.17, -.02, .26), (.17, .3, .27), (.17, .8, .26), (.24, 1.1, .15), (.14, 1.30, .07), (.22, 1.52, 0)],
                [(.12, .90, .20), (.45, .91, .19), (.70, .98, 0)], [(.12, .49, .17), (.38, .50, .17), (.60, .55, 0)], [(.17, .08, .20), (.45, .08, .19), (.70, .15, 0)],
                [(.42, .90, .17), (.50, 1.08, .09), (.44, 1.28, 0)]]),
    "R": (.80, [[(.17, -.05, .10), (.17, .3, .27), (.17, .8, .25), (.12, 1.1, .15), (.22, 1.32, .07), (.16, 1.55, 0)],
                [(.12, .90, .19), (.42, .91, .20), (.63, .74, .25), (.50, .52, .21), (.16, .46, .17)],
                [(.38, .52, .20), (.52, .28, .25), (.68, .06, .20), (.92, -.12, 0)], [(.52, .84, .20), (.62, 1.08, .13), (.52, 1.34, .07), (.62, 1.66, 0)]]),
}


def spline(P, n=14):
    P = np.array(P, float); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1:i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [P[-1]])


def stroke(P):
    S = spline(P); d = np.gradient(S[:, :2], axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
    w = np.maximum(S[:, 2], 0)[:, None] / 2; nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    return np.vstack([S[:, :2] + nrm * w, (S[:, :2] - nrm * w)[::-1]])


def word(txt="DUCKSHER"):
    """Pfade der Buchstaben; leicht gewoelbt, aussen hoeher, wie aus einer Flamme gewachsen."""
    x, polys = 0.0, []
    for ch in txt:
        w, st = F[ch]
        polys += [stroke(p) + [x, 0] for p in st]; x += w + .075
    W = x - .075; d = []
    for p in polys:
        u = (p[:, 0] / W - .5) * 2
        s = 1 + .20 * u ** 2                                     # Buchstaben wachsen nach aussen
        X, Y = p[:, 0] * H, -(p[:, 1] * s - .06 * u ** 2) * H
        X = X - .10 * Y                                          # Schraeglage
        d.append("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in zip(X, Y)) + " Z")
    return d, W * H


def sparks(rng, W):
    s = ""
    for _ in range(26):
        x, y, r = rng.uniform(0, W), -rng.uniform(1.45, 2.05) * H, rng.uniform(5, 13)
        s += f'<path d="M{x},{y - 2.2 * r} Q{x + r},{y} {x},{y + r} Q{x - r},{y} {x},{y - 2.2 * r}Z" fill="{rng.choice(["#ffd21e", "#ff8a13", "#ff4a13"])}"/>'
    return s


def svg(kind, duck=True):
    rng = random.Random(7); P, W = word(); w, h = 2400, 1350; k = 2060 / W
    paths = "".join(f'<path d="{p}"/>' for p in P)
    one = {"schwarz": INK, "weiss": WHITE}.get(kind)
    fill, edge = one or "url(#fire)", "none" if one else INK
    tag = one or WHITE
    b = f'''<defs><linearGradient id="fire" gradientUnits="userSpaceOnUse" x1="0" y1="{-1.75 * H}" x2="0" y2="20">
<stop offset="0" stop-color="#e0140a"/><stop offset=".30" stop-color="#ff4a0c"/><stop offset=".58" stop-color="#ff9a12"/><stop offset=".84" stop-color="#ffd21e"/><stop offset="1" stop-color="#fff3a0"/></linearGradient></defs>'''
    g = f'<g transform="translate({(w - 2060) / 2 - 15},1080) scale({k:.4f})" stroke-linejoin="round">'
    if not one:
        b += g + sparks(rng, W) + "</g>" + (microduck(1190, 330, 560, scarf="#ff2e7e", rot=-14) if duck else "")
        b += g + f'<g fill="{WHITE}" stroke="{WHITE}" stroke-width="62">{paths}</g><g fill="{INK}" stroke="{INK}" stroke-width="40">{paths}</g>'
        b += f'<g fill="{fill}">{paths}</g></g>'
    else:
        b += g + f'<g fill="{fill}">{paths}</g></g>'
    b += (f'<text x="{w / 2}" y="1245" text-anchor="middle" font-family="Arial Black,Impact,sans-serif" font-weight="900" font-size="82" letter-spacing="21" fill="{tag}"'
          + (f' stroke="{INK}" stroke-width="16" paint-order="stroke"' if not one else "") + '>SKATE AND QUACK</text>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">{b}</svg>', w, h


def png(name, s, w, h, bg="transparent"):
    f = OUT / f"_{name}.html"
    f.write_text(f'<!doctype html><meta charset="utf-8"><style>*{{margin:0}}body{{background:{bg};overflow:hidden}}svg{{display:block}}</style>{s}', encoding="utf-8")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        subprocess.run([EXE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", "--default-background-color=00000000",
                        f"--user-data-dir={td}", f"--window-size={w},{h}", f"--screenshot={OUT / (name + '.png')}", f.as_uri()], check=True, capture_output=True, timeout=60)
    f.unlink()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in ("feuer", "schwarz", "weiss"):
        s, w, h = svg(kind); n = "ducksher" if kind == "feuer" else f"ducksher_{kind}"
        (OUT / f"{n}.svg").write_text(s, encoding="utf-8"); png(n, s, w, h)
    s, w, h = svg("feuer"); png("ducksher_nacht", s, w, h, "radial-gradient(circle at 50% 45%,#4a1c6b,#150a26 75%)")
    print("fertig")

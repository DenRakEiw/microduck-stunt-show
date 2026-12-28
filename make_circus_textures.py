"""Zeichnet die Texturen des Piraten-Zirkus (assets/stunt/circus_*.png).

    python make_circus_textures.py [stripes moon sails hull sign]
"""
import math
import random
import sys

from make_pool_textures import grain
from make_stunt_textures import CYAN, EXE, HF, INK, ORA, PINK, PO, WHITE, YEL, halftone, microduck, page, star

RED, CREAM, GOLD, NIGHT = "#b3152b", "#f3e3c3", "#ffc23a", "#071226"


def stripes():
    """Zeltplane, kachelbar: vier Bahnen mit Falten, oben goldene Bogenkante."""
    w, h, n = 1024, 1024, 8; s = w / n
    b = "".join(f'<rect x="{i * s}" width="{s}" height="{h}" fill="{RED if i % 2 else CREAM}"/>' for i in range(n))
    b += "".join(f'<rect x="{i * s}" width="{s * .5}" height="{h}" fill="url(#f)"/><rect x="{(i + .5) * s}" width="{s * .5}" height="{h}" fill="url(#g)"/>' for i in range(n))
    d = '<defs><linearGradient id="f"><stop offset="0" stop-color="#000" stop-opacity=".45"/><stop offset="1" stop-color="#000" stop-opacity="0"/></linearGradient><linearGradient id="g"><stop offset="0" stop-color="#000" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".35"/></linearGradient></defs>'
    page("circus_stripes", w, h, d + b + "".join(f'<path d="M{i * s},0 h{s} v50 a{s / 2},60 0 0 1 -{s},0 Z" fill="{GOLD if i % 2 else "#23408f"}" stroke="#5a2a08" stroke-width="6"/>' for i in range(n)), RED)


def moon():
    """Blick aus dem Zelt: Mond ueber dem Meer, Wolken, Felseninseln, Vorhang."""
    rng, w, h = random.Random(6), 3200, 1840
    b = ('<defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#050a20"/><stop offset=".45" stop-color="#122a66"/><stop offset=".68" stop-color="#3a62ae"/></linearGradient>'
         '<linearGradient id="w" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2c61a4"/><stop offset="1" stop-color="#07162f"/></linearGradient><radialGradient id="m"><stop offset="0" stop-color="#ffe9b0" stop-opacity=".75"/><stop offset="1" stop-color="#8fb4ff" stop-opacity="0"/></radialGradient></defs>'
         f'<rect width="{w}" height="{h}" fill="url(#s)"/>')
    b += "".join(f'<circle cx="{rng.uniform(0, w):.0f}" cy="{rng.uniform(0, 1000):.0f}" r="{rng.uniform(1.5, 5):.1f}" fill="#fff" opacity="{rng.uniform(.3, 1):.2f}"/>' for _ in range(330))
    b += '<circle cx="1600" cy="760" r="760" fill="url(#m)"/><circle cx="1600" cy="760" r="300" fill="#fff0c8"/>' + "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#eccf95"/>' for x, y, r in ((1480, 660, 48), (1700, 860, 62), (1680, 640, 28), (1500, 880, 34), (1600, 740, 20)))
    for _ in range(9):
        x, y = rng.uniform(100, w - 100), rng.uniform(520, 1050)
        b += "".join(f'<ellipse cx="{x + rng.uniform(-190, 190):.0f}" cy="{y + rng.uniform(-22, 22):.0f}" rx="{rng.uniform(90, 230):.0f}" ry="{rng.uniform(16, 42):.0f}" fill="#a9c0f2" opacity=".20"/>' for _ in range(7))
    y0 = 1240; b += f'<rect y="{y0}" width="{w}" height="{h - y0}" fill="url(#w)"/>'
    for x, s in ((520, 1.), (2720, 1.2), (2250, .55)):
        b += f'<path d="M{x - 330 * s:.0f},{y0 + 8} Q{x - 210 * s:.0f},{y0 - 90 * s:.0f} {x - 130 * s:.0f},{y0 - 230 * s:.0f} Q{x - 60 * s:.0f},{y0 - 330 * s:.0f} {x + 20 * s:.0f},{y0 - 210 * s:.0f} Q{x + 130 * s:.0f},{y0 - 200 * s:.0f} {x + 180 * s:.0f},{y0 - 90 * s:.0f} L{x + 330 * s:.0f},{y0 + 8} Z" fill="#0a1a3a"/>'
    b += "".join(f'<ellipse cx="{1600 + rng.gauss(0, 40 + (y - y0) * .55):.0f}" cy="{y:.0f}" rx="{rng.uniform(20, 120):.0f}" ry="{rng.uniform(3, 8):.0f}" fill="#ffe9b0" opacity="{rng.uniform(.35, .9):.2f}"/>' for y in [rng.uniform(y0 + 8, h) for _ in range(170)])
    for sx in (1, -1):                                                               # Vorhang links und rechts
        g = "".join(f'<path d="M{i * 95},0 H{i * 95 + 95} C{i * 88 + 90},700 {i * 52 + 60},1150 {i * 26 + 26},1300 C{i * 30 + 32},1500 {i * 40 + 40},1700 {i * 40 + 40},{h} H{i * 40} C{i * 40},1700 {i * 30},1500 {i * 26},1300 C{i * 52},1150 {i * 88},700 {i * 95},0 Z" fill="{["#c21a33", "#8e0f22"][i % 2]}"/>' for i in range(8))
        b += f'<g transform="translate({0 if sx > 0 else w},0) scale({sx},1)">{g}<path d="M0,1270 Q120,1350 232,1270 L226,1330 Q120,1410 0,1330 Z" fill="{GOLD}"/></g>'
    b += "".join(f'<path d="M{i * 320},0 h320 v90 a160,150 0 0 1 -320,0 Z" fill="{["#c21a33", "#23408f"][i % 2]}" stroke="{GOLD}" stroke-width="16"/><circle cx="{i * 320 + 160}" cy="262" r="24" fill="{GOLD}"/>' for i in range(10))
    page("circus_moon", w, h, b, NIGHT)


def cloth(bg, seed): return f'<rect width="1024" height="1024" fill="{bg}"/>' + grain(seed, ".02 .004", .35, (.25, .18, .1)) + "".join(f'<rect y="{y}" width="1024" height="4" fill="#000" opacity=".18"/>' for y in range(128, 1024, 128))


def sails():
    bone = lambda r: f'<g transform="rotate({r} 512 640)"><rect x="190" y="612" width="644" height="56" rx="28" fill="{WHITE}" stroke="{INK}" stroke-width="12"/>' + "".join(f'<circle cx="{x}" cy="{y}" r="44" fill="{WHITE}" stroke="{INK}" stroke-width="12"/>' for x in (190, 834) for y in (602, 678)) + f'<rect x="200" y="618" width="624" height="44" fill="{WHITE}"/></g>'
    hat = f'<g transform="rotate(-8 560 230)"><path d="M250,300 Q330,90 560,80 Q790,90 860,300 Q560,215 250,300 Z" fill="{INK}" stroke="{GOLD}" stroke-width="16"/><circle cx="560" cy="180" r="42" fill="{WHITE}"/><circle cx="545" cy="174" r="9" fill="{INK}"/><circle cx="575" cy="174" r="9" fill="{INK}"/></g>'
    page("circus_sail_a", 1024, 1024, cloth("#191c2b", 3) + bone(24) + bone(-24) + microduck(520, 560, 640, RED, 1, 0) + hat, "#191c2b")
    page("circus_sail_b", 1024, 1024, cloth(CREAM, 5) + f'<image href="{HF}" x="202" y="170" width="620" height="573"/><text x="512" y="905" font-size="128" text-anchor="middle" fill="{INK}" letter-spacing="-5">Hugging Face</text>', CREAM)
    page("circus_sail_c", 1024, 1024, cloth(CREAM, 7) + f'<image href="{PO}" x="282" y="150" width="460" height="518"/><text x="512" y="850" font-size="120" text-anchor="middle" fill="{INK}" letter-spacing="-5">Pollen Robotics</text>', CREAM)
    page("circus_sail_d", 1024, 1024, cloth("#8e1024", 9) + "".join(f'<rect x="{x}" width="128" height="1024" fill="{CREAM}" opacity=".92"/>' for x in range(0, 1024, 256)) + f'<circle cx="512" cy="512" r="300" fill="{INK}" stroke="{GOLD}" stroke-width="22"/>' + microduck(512, 540, 440, YEL, -1, 0), "#8e1024")


def hull():
    """Schiffsplanken mit Goldstreifen und Bullaugen (Bug rechts), 3.2 m lang."""
    rng, w, h = random.Random(8), 2560, 768; b = f'<rect width="{w}" height="{h}" fill="#4a2814"/>'
    for j in range(16):
        x = -rng.uniform(0, 300)
        while x < w:
            L = rng.uniform(260, 520); b += f'<rect x="{x:.0f}" y="{j * 48}" width="{L:.0f}" height="48" fill="{rng.choice(["#6b3c1d", "#5c3218", "#7a4723", "#643819"])}" stroke="#241006" stroke-width="5"/><circle cx="{x + 14:.0f}" cy="{j * 48 + 24}" r="4" fill="#1c0d05"/>'; x += L
    b += grain(4, ".004 .06", .5, (.1, .05, .02)) + f'<rect y="70" width="{w}" height="96" fill="#8e1024"/><rect y="56" width="{w}" height="16" fill="{GOLD}"/><rect y="164" width="{w}" height="16" fill="{GOLD}"/>'
    b += "".join(star(x, 118, .7, GOLD, 0, "#5a2a08") for x in range(80, w, 160))
    b += "".join(f'<rect x="{x - 62}" y="230" width="124" height="124" rx="10" fill="#1a0b04" stroke="{GOLD}" stroke-width="12"/><circle cx="{x}" cy="292" r="42" fill="#ff9a3a"/><circle cx="{x}" cy="292" r="26" fill="#ffe08a"/>' for x in range(260, w - 200, 330))
    page("circus_hull", w, h, b, "#4a2814")


def sign():
    w, h = 2048, 720; b = f'<rect width="{w}" height="{h}" fill="#1a0f2e"/>' + halftone(0, 0, w, h, 40, "#7a1040", .9) + f'<rect x="20" y="20" width="{w - 40}" height="{h - 40}" rx="40" fill="none" stroke="{GOLD}" stroke-width="22"/>'
    t = lambda y, s, c, x: f'<text x="1024" y="{y}" font-size="{s}" text-anchor="middle" fill="{c}" stroke="{INK}" stroke-width="30" paint-order="stroke" letter-spacing="-4">{x}</text>'
    b += t(200, 130, CREAM, "THE") + t(430, 260, YEL, "FLYING") + t(655, 260, WHITE, "QUACKS") + microduck(250, 400, 430, RED, 1, -14) + microduck(w - 250, 400, 430, "#1f7bff", -1, 14)
    page("circus_sign", w, h, b, "#1a0f2e")
    w, h = 1536, 420                                                                 # Schild fuer den Outtake
    b = f'<rect width="{w}" height="{h}" fill="#e9d3a4"/>' + grain(12, ".006 .05", .5, (.3, .18, .08)) + f'<rect x="16" y="16" width="{w - 32}" height="{h - 32}" fill="none" stroke="#4a2814" stroke-width="18"/><text x="768" y="185" font-size="150" text-anchor="middle" fill="{INK}">REHEARSAL</text><text x="768" y="345" font-size="130" text-anchor="middle" fill="{RED}">DAY 1</text>'
    page("circus_rehearsal", w, h, b, "#e9d3a4")


if __name__ == "__main__":
    if EXE is None:
        sys.exit("kein Chrome/Edge gefunden; BROWSER_EXE setzen")
    for f in (stripes, moon, sails, hull, sign):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()

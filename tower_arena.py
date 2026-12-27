"""Hochhaus-Arena: Mega-Rampe auf einem Dach, 1.5 m Strassenschlucht, Landehang auf dem Nachbardach.

Fahrtrichtung +x, Absprungkante bei x = 0, Dach B ist z = 0. Nur Bahn und Daecher kollidieren.
    python tower_arena.py [Kamera ...]      # Bilder nach renders/tower/
"""
from __future__ import annotations

import math
import sys

import mujoco
import numpy as np

import arena
import arena_crowd
from arena import BOX, CYL, ELL, SPH, look_quat, qmul, qy, qz
from pool_arena import grid_faces, lounger, oriented, spot
from stunt_arena import C, STREET, CrowdAnimator, Tex, glow, pipe, scaffold, strip
from stunt_track import Track, add_surface, make_data, roller_spec  # noqa: F401

HARD = [0.004, 1.0]
ZA, STREET_Z = 0.50, -8.0                                      # Dach A, Strasse
AX, BX, Y = (-4.35, -0.13), (1.36, 7.20), (-1.50, 1.70)       # Daecher in x, gemeinsame Breite


PIT = (5.46, 6.86, .46)                                         # Schaumstoffgrube: x von, bis, halbe Breite


def tower_track():
    """Ausgesucht mit tower_check.py: 4.6 m/s, 0.54 s Flug, Aufprall wie ein Fall aus 13 cm."""
    return Track(deck_z=2.55, inrun_deg=38, top_r=.8, dip_r=1.3, kick_deg=18, kick_len=.15, lip_z=1.15, gap=1.5, land_z=.90, land_deg=26, land_r=2.2,
                 runout=1.6, half_w=.24)


def add_track(kit, wb, tr):
    add_surface(kit, wb, tr.inrun_profile(), tr.half_w, C["cream"] if "cream" in C else (.6, .5, .4, 1), "inrun", wall_rgba=(.1, .1, .14, 1))
    add_surface(kit, wb, tr.landing_profile(), tr.half_w, (.6, .5, .4, 1), "land", wall_rgba=(.1, .1, .14, 1))
    for nm, (x0, x1), z in (("roofa", AX, ZA), ("roofb", BX, 0.0)):
        kit.solid(wb, BOX, (.5, .47, .5, 1), name=nm, size=[(x1 - x0) / 2, (Y[1] - Y[0]) / 2, .1], pos=[(x0 + x1) / 2, (Y[0] + Y[1]) / 2, z - .1005])


def harden(spec):
    for g in spec.geoms:
        if g.name.startswith(("inrun_", "land_", "roof")):
            g.solref = HARD; g.solmix = 100.0


def bare_spec(tr=None):
    """Nur Ente, Bahn und Daecher, fuer Physiktests."""
    tr = tr or tower_track(); spec = roller_spec(); add_track(arena.Kit(spec, 1, 1), spec.worldbody, tr); harden(spec)
    return spec, tr


def house(tex, kit, wb, x0, x1, y0, y1, top, name, tile=2.0, em=.18, cap=(.55, .48, .52, 1)):
    """Hochhaus mit vier Fassaden; die Fenster kacheln alle tile Meter."""
    H = top - STREET_Z
    for p, ux, L in (((x0, y0), (1, 0), x1 - x0), ((x1, y0), (0, 1), y1 - y0), ((x1, y1), (-1, 0), x1 - x0), ((x0, y1), (0, -1), y1 - y0)):
        n = max(1, round(L / tile * 4)) / 4
        tex.quad(wb, [*p, STREET_Z], [ux[0] * L, ux[1] * L, 0], [0, 0, H], name, u=(0, n), v=(0, H / tile), emission=em, shiny=.8)
    kit.deco(wb, BOX, cap, size=[(x1 - x0) / 2, (y1 - y0) / 2, .02], pos=[(x0 + x1) / 2, (y0 + y1) / 2, top - .024])


def side_skirt(tex, wb, prof, y, z0, name, h_img, em=.12):
    """Seitenwand von z0 bis zur Bahn; das Bild reicht von z0 bis z0 + h_img."""
    x0, L = prof[0][0], prof[-1][0] - prof[0][0]; v, uv, f = [], [], []
    for x, z in prof:
        for zz in (z0, z - .018):
            v.append((x, y, zz)); uv.append(((x - x0) / L, 1 - (zz - z0) / h_img))
    for i in range(len(prof) - 1):
        a = 2 * i; f += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
    tex.surface(wb, v, uv, f, name, two_sided=True, emission=em)


def track_dressing(kit, tex, wb, tr):
    a, b = tr.inrun_profile(), tr.landing_profile(); yo = tr.half_w + .018
    strip(tex, wb, a, tr.half_w, "wood"); strip(tex, wb, b, tr.half_w, "wood")
    for y in (yo, -yo):
        side_skirt(tex, wb, a, y, ZA, "tower_side", 2.05); side_skirt(tex, wb, b[:-1], y, 0.0, "art_b", .9)
        for p, col in ((a, C["pink"]), (b, C["sky"])):
            for i in range(len(p) - 1):
                pipe(kit, wb, [p[i][0], y, p[i][1] + .034], [p[i + 1][0], y, p[i + 1][1] + .034], .008, col)
    for x, z0, zt in ((a[-1][0] + .002, ZA, a[-1][1]), (b[0][0] - .002, 0.0, b[0][1])):          # Stirnseiten mit Warnstreifen
        kit.deco(wb, BOX, C["navy"], size=[.003, yo, (zt - z0 - .05) / 2], pos=[x, 0, (zt + z0 - .05) / 2])
        for i in range(12):
            kit.deco(wb, BOX, C["lemon"] if i % 2 else C["black"], emission=.3, size=[.005, yo / 12, .035], pos=[x, -yo + 2 * yo * (i + .5) / 12, zt - .037])
        pipe(kit, wb, [x, -yo, zt], [x, yo, zt], .009)
    xb, zt = a[0][0], tr.deck_z                                                             # Startturm
    b_ = wb.add_body(name="starttower", pos=[0, 0, ZA])
    scaffold(kit, b_, xb - .02, xb + tr.deck_len, -yo - .07, yo + .07, zt - ZA - .03, nx=2, bays=4)
    for y in (yo + .04, -yo - .04):
        pipe(kit, wb, [xb, y, zt + .17], [xb + tr.deck_len, y, zt + .17], .008, C["lemon"])
        for x in np.linspace(xb, xb + tr.deck_len, 3):
            pipe(kit, wb, [x, y, zt - .03], [x, y, zt + .17], .006)
    xs = xb + tr.deck_len + .02
    for y in (yo + .05, -yo - .05):
        pipe(kit, wb, [xs, y, zt - .1], [xs, y, zt + .50], .012, C["black"])
    tex.quad(wb, [xb - .03, -yo - .10, zt + .40], [xb * 0 + .60, 0, 0], [0, 0, .094], "banner_hf_y", emission=.4)
    tex.quad(wb, [xs + .014, -.32, zt + .40], [0, .64, 0], [0, 0, .10], "banner_hf_y", emission=.4)
    tex.quad(wb, [xs + .010, .32, zt + .40], [0, -.64, 0], [0, 0, .10], "banner_hf_y", emission=.4)


def crane(kit, tex, wb, x, y, top, reach):
    """Turmdrehkran: Mast hinter der Schlucht, Ausleger nach vorn, daran ein Banner."""
    yel, s = C["lemon"], .11
    for ox in (-s, s):
        for oy in (-s, s):
            pipe(kit, wb, [x + ox, y + oy, STREET_Z], [x + ox, y + oy, top], .014, yel)
    for i, z in enumerate(np.arange(-3.0, top - .2, .30)):
        k = 1 if i % 2 else -1
        for p, q in (((k * s, -s), (-k * s, -s)), ((s, k * s), (s, -k * s)), ((-s, k * s), (-s, -k * s))):
            pipe(kit, wb, [x + p[0], y + p[1], z], [x + q[0], y + q[1], z + .30], .006, yel)
    d = np.array([-1.0, 0.0]); e = np.array([x, y])
    P = lambda r, o, z: [*(e + d * r + np.array([0, o])), top + z]
    for o, z in ((-.09, 0), (.09, 0), (0, .20)):
        pipe(kit, wb, P(-1.1, o, z), P(reach, o, z), .011, yel)
    for i in range(int((reach + 1.1) / .28)):
        r = -1.1 + .28 * i
        for o in (-.09, .09):
            pipe(kit, wb, P(r, o, 0), P(r + .14, 0, .20), .005, yel); pipe(kit, wb, P(r + .14, 0, .20), P(r + .28, o, 0), .005, yel)
    kit.deco(wb, BOX, (.45, .45, .48, 1), size=[.16, .13, .14], pos=P(-.95, 0, -.12))
    kit.deco(wb, BOX, C["orange"], size=[.13, .12, .13], pos=P(.05, -.20, -.10))
    kit.deco(wb, BOX, (.75, .90, 1, 1), emission=.4, size=[.10, .003, .08], pos=P(.05, -.322, -.08))
    pipe(kit, wb, P(0, 0, .2), P(0, 0, .75), .012, yel); pipe(kit, wb, P(0, 0, .75), P(reach * .8, 0, .2), .004); pipe(kit, wb, P(0, 0, .75), P(-1.0, 0, .2), .004)
    kit.deco(wb, SPH, C["coral"], emission=1.0, size=[.025, 0, 0], pos=P(0, 0, .78))
    xc, w, h = x - reach + .85, 1.5, .5                            # Banner haengt am Haken
    for sx in (-1, 1):
        pipe(kit, wb, [xc, y, top - .02], [xc + sx * w / 2, y, top - .30], .004, C["black"])
    kit.deco(wb, BOX, C["black"], size=[w / 2 + .02, .010, h / 2 + .02], pos=[xc, y + .012, top - .30 - h / 2])
    tex.quad(wb, [xc - w / 2, y, top - .30 - h], [w, 0, 0], [0, 0, h], "tower_sign", emission=.5)


def blimp(kit, tex, wb, pos, L=2.6):
    """Luftschiff; das Bild liegt direkt auf der gewoelbten Huelle, auf beiden Seiten lesbar."""
    x, y, z = pos; r, nu, nv = L * .20, 49, 25
    for s in (-1, 1):                                              # s = -1: vorn (Blick von -y)
        v, uv = [], []
        for u in np.linspace(0, math.pi, nu):
            for w in np.linspace(-math.pi / 2, math.pi / 2, nv):
                cx, rr = -math.cos(u), math.sin(u)
                v.append((x + cx * L / 2, y + s * r * rr * math.cos(w), z + r * rr * math.sin(w)))
                uv.append((.5 - s * cx / 2, .5 - rr * math.sin(w) / 2))
        tex.surface(wb, v, uv, oriented(v, grid_faces(nu, nv), lambda c: c - np.array(pos)), "tower_blimp", emission=.35, shiny=.5)
    for a in range(4):                                             # Leitwerk: angeschraegte Flossen
        c, n = math.cos(a * math.pi / 2), math.sin(a * math.pi / 2)
        P = lambda dx, h: (x + L * dx, y + c * h * r, z + n * h * r)
        tex.surface(wb, [P(.33, .62), P(.47, .25), P(.53, 1.05), P(.45, 1.15)], [(0, 1), (.03, 1), (.03, 0), (0, 0)], [(0, 1, 2), (0, 2, 3)],
                    "tower_blimp", two_sided=True, emission=.3)
    kit.deco(wb, ELL, C["navy"], size=[.28, .085, .07], pos=[x - .1, y, z - r - .03]); kit.deco(wb, BOX, C["lemon"], emission=.8, size=[.19, .080, .016], pos=[x - .1, y, z - r - .035])


def helicopter(kit, wb, pos, yaw):
    b = wb.add_body(name="heli", pos=list(pos), quat=qz(yaw)); w = C["white"]
    kit.deco(b, ELL, w, shiny=.8, size=[.26, .13, .13], pos=[0, 0, 0]); kit.deco(b, ELL, (.15, .22, .35, 1), shiny=1, size=[.13, .115, .10], pos=[.14, 0, .02])
    kit.deco(b, BOX, C["orange"], size=[.20, .132, .012], pos=[-.03, 0, -.03]); arena.cap(kit, b, [-.2, 0, .03], [-.72, 0, .09], .025, w)
    kit.deco(b, BOX, C["orange"], size=[.05, .006, .10], pos=[-.72, 0, .13]); pipe(kit, b, [0, 0, .1], [0, 0, .20], .012, C["black"])
    kit.deco(b, CYL, (.2, .2, .25, 1), size=[.62, .002, 0], pos=[0, 0, .20]).rgba = [.9, .9, .95, .22]
    for a in (.4, .4 + math.pi / 2):
        kit.deco(b, BOX, C["black"], size=[.62, .014, .003], pos=[0, 0, .203], quat=qz(a))
    for s in (-1, 1):
        pipe(kit, b, [-.16, s * .10, -.19], [.20, s * .10, -.19], .008, C["black"])
        for x in (-.08, .10):
            pipe(kit, b, [x, s * .07, -.10], [x, s * .10, -.19], .006, C["black"])


def roof_stuff(kit, tex, spec, wb):
    for (x0, x1), z in ((AX, ZA), (BX, 0.0)):                      # Bruestung hinten, Kante vorn
        kit.deco(wb, BOX, (.82, .72, .66, 1), size=[(x1 - x0) / 2, .035, .07], pos=[(x0 + x1) / 2, Y[1] - .035, z + .07])
        for y in (Y[0] + .012,):
            kit.deco(wb, BOX, C["orange"], emission=.3, size=[(x1 - x0) / 2, .012, .016], pos=[(x0 + x1) / 2, y, z + .016])
    for x in (AX[1] - .012, BX[0] + .012):                         # gelbe Kante an der Schlucht
        kit.deco(wb, BOX, C["lemon"], emission=.35, size=[.012, (Y[1] - Y[0]) / 2, .012], pos=[x, (Y[0] + Y[1]) / 2, (ZA if x < 0 else 0) + .012])
    x, y = -3.75, 1.15                                             # Wassertank auf Dach A
    for a in range(4):
        c, s = math.cos(a * math.pi / 2 + .78), math.sin(a * math.pi / 2 + .78)
        pipe(kit, wb, [x + .26 * c, y + .26 * s, ZA], [x + .22 * c, y + .22 * s, ZA + .55], .014, (.45, .30, .22, 1))
    kit.deco(wb, CYL, (.70, .42, .26, 1), shiny=.1, size=[.33, .27, 0], pos=[x, y, ZA + .82])
    for z in (.62, .82, 1.02):
        kit.deco(wb, CYL, (.35, .30, .32, 1), size=[.334, .008, 0], pos=[x, y, ZA + z])
    for i in range(6):
        kit.deco(wb, CYL, (.55, .30, .22, 1), size=[.35 * (1 - i / 6), .02, 0], pos=[x, y, ZA + 1.11 + .04 * i])
    for x, y, z in ((-1.0, 1.35, ZA), (6.7, 1.25, 0), (6.2, 1.35, 0)):   # Klimageraete
        kit.deco(wb, BOX, (.80, .80, .82, 1), size=[.17, .14, .13], pos=[x, y, z + .13]); kit.deco(wb, CYL, (.2, .2, .24, 1), size=[.10, .004, 0], pos=[x, y, z + .263])
        for a in (0, math.pi / 2):
            kit.deco(wb, BOX, (.6, .6, .64, 1), size=[.095, .012, .003], pos=[x, y, z + .269], quat=qz(a))
    pipe(kit, wb, [6.95, 1.5, 0], [6.95, 1.5, 1.5], .014); kit.deco(wb, SPH, C["coral"], emission=1.0, size=[.03, 0, 0], pos=[6.95, 1.5, 1.52])
    for z in (.7, 1.0, 1.25):
        pipe(kit, wb, [6.75, 1.5, z], [7.15, 1.5, z], .007)
    lounger(kit, wb, [6.55, -1.0, 0], 2.4, C["sky"])
    # Gondel der Fensterputzer an Haus B
    gx, gz = 3.2, -.62
    for dx in (-.42, .42):
        pipe(kit, wb, [gx + dx, Y[0] - .14, gz], [gx + dx, Y[0] - .14, .16], .005, C["black"]); pipe(kit, wb, [gx + dx, Y[0] - .14, .16], [gx + dx, Y[0] + .30, .10], .012, C["silver"])
    kit.deco(wb, BOX, C["coral"], size=[.46, .10, .010], pos=[gx, Y[0] - .14, gz])
    for z in (.09, .17):
        pipe(kit, wb, [gx - .46, Y[0] - .24, gz + z], [gx + .46, Y[0] - .24, gz + z], .006, C["lemon"])
    kit.deco(wb, CYL, C["sky"], size=[.035, .035, 0], pos=[gx, Y[0] - .15, gz + .045])


def foam_pit(kit, wb, rng):
    """Grube voller Schaumstoffwuerfel am Ende der Bahn (nur Optik; die Bremswirkung rechnet tower_jump.foam)."""
    x0, x1, w = PIT
    for y in (w + .03, -w - .03):
        kit.deco(wb, BOX, C["violet"], size=[(x1 - x0) / 2 + .03, .03, .13], pos=[(x0 + x1) / 2, y, .13])
        pipe(kit, wb, [x0 - .03, y, .265], [x1 + .03, y, .265], .014, C["pink"])
    kit.deco(wb, BOX, C["violet"], size=[.03, w + .06, .19], pos=[x1 + .03, 0, .19]); pipe(kit, wb, [x1 + .03, -w - .06, .385], [x1 + .03, w + .06, .385], .014, C["pink"])
    cols, s = [C[c] for c in ("pink", "sky", "lemon", "mint", "orange")], .045
    for lay, z in enumerate((.045, .115, .175)):
        for x in np.arange(x0 + .06, x1 - .03, .098):
            for y in np.arange(-w + .05, w, .098):
                q = np.zeros(4); mujoco.mju_euler2Quat(q, rng.uniform(-.5, .5, 3) + [0, 0, rng.uniform(0, 1.5)], "xyz")
                kit.deco(wb, BOX, cols[rng.integers(5)], shiny=.02, size=[s] * 3, quat=q.tolist(),
                         pos=[x + rng.uniform(-.02, .02), y + rng.uniform(-.02, .02), z + rng.uniform(-.02, .02) - (.05 if x < x0 + .1 else 0)])


def fans(kit, spec, wb, rng):
    sc, k = [C[c] for c in ("pink", "sky", "mint", "lemon", "peach", "violet")], 0

    def fan(x, y, z, tx, ty):
        nonlocal k
        arena_crowd.add_fan(spec, wb, f"fan_{k}", [x, y, z + .003], math.atan2(ty - y, tx - x), sc[k % 6]); k += 1
    for x0, x1, y, z, n in ((-2.95, -.35, .92, ZA, 9), (1.75, 4.35, .92, 0.0, 9)):               # zwei Baenke je Dach
        for j in range(2):
            h = .10 + .11 * j; yy = y + .20 * j
            kit.deco(wb, BOX, (.20, .18, .28, 1), size=[(x1 - x0) / 2 + .1, .10, h / 2], pos=[(x0 + x1) / 2, yy, z + h / 2])
            kit.deco(wb, BOX, C["pink"] if j else C["sky"], emission=.5, size=[(x1 - x0) / 2 + .1, .002, .005], pos=[(x0 + x1) / 2, yy - .101, z + h - .008])
            for x in np.linspace(x0, x1, n - j):
                fan(x + rng.uniform(-.03, .03), yy, z + h, .7 + .25 * (x - .7), 0)
    for x in (2.98, 3.42):
        fan(x, Y[0] - .12, -.61, x - .3, Y[0] - 2)
    for x, y in ((-.32, -1.1), (1.58, -1.1), (1.62, -.75)):         # ganz vorn an der Kante
        fan(x, y, ZA if x < 0 else 0.0, .7, .2)


def city(kit, tex, wb):
    house(tex, kit, wb, AX[0], AX[1], *Y, ZA - .001, "tower_brick", 1.6)
    house(tex, kit, wb, BX[0], BX[1], *Y, -.001, "tower_glass", 1.9, .22)
    tex.quad(wb, [AX[0], Y[0], ZA + .001], [AX[1] - AX[0], 0, 0], [0, Y[1] - Y[0], 0], "tower_roof_a", emission=.05)
    tex.quad(wb, [BX[0], Y[0], .001], [BX[1] - BX[0], 0, 0], [0, Y[1] - Y[0], 0], "tower_roof_b", emission=.05)
    G, B = "tower_glass", "tower_brick"
    for x0, x1, y0, y1, top, nm in ((-8.6, -5.3, 1.0, 4.2, 1.2, G), (-4.6, -1.6, 4.0, 6.6, -.9, G), (2.7, 5.2, 4.2, 6.8, .75, B), (6.0, 8.8, 3.6, 6.4, 2.3, G),
                                    (8.6, 11.4, -1.4, 2.0, -.6, B), (-9.4, -5.8, -3.6, -.6, -1.2, B), (-1.2, .3, 7.4, 9.6, 1.9, B), (1.0, 2.4, 8.0, 10.0, 3.0, G),
                                    (-7.5, -4.9, 7.2, 9.8, 2.6, B), (9.6, 12.4, 5.4, 8.4, 3.2, G), (-3.6, -.9, -7.0, -4.6, -4.6, B), (2.0, 5.4, -7.2, -4.8, -4.2, G),
                                    (7.0, 10.0, -6.6, -3.6, -2.4, G), (-13, -10, 3, 6, 2.9, B), (13, 16, 0, 3, 1.6, B)):
        house(tex, kit, wb, x0, x1, y0, y1, top, nm, 1.9 if nm == G else 1.6)
        kit.deco(wb, BOX, (.70, .62, .64, 1), size=[.25, .2, .16], pos=[(x0 + x1) / 2 + .3, (y0 + y1) / 2, top + .16])
    tex.quad(wb, [-20, -20, STREET_Z], [40, 0, 0], [0, 40, 0], "tower_street", u=(.21, 2.71), v=(.15, 2.65), emission=.28)
    r, n = 24.0, 144
    th = np.linspace(-math.pi / 2, 1.5 * math.pi, n); z0, z1 = -15.1, 22.6
    v = [(r * math.cos(t), r * math.sin(t), z) for z in (z0, z1) for t in th]
    uv = [(.537 + (math.pi / 2 - t) / (2 * math.pi), 1 - j) for j in (0, 1) for t in th]
    tex.surface(wb, v, uv, oriented(v, grid_faces(2, n), lambda c: -c * [1, 1, 0]), "tower_sky", emission=1.0, shiny=0)


def build_spec(tr=None, seed=5, crowd=True):
    tr = tr or tower_track()
    arena.C.clear(); arena.C.update(arena.C_GALA); arena.C.update(STREET); arena._STYLE[0] = "gala"
    rng = np.random.default_rng(seed); spec = roller_spec()
    kit, tex, wb = arena.Kit(spec, 1, 1), Tex(spec), spec.worldbody
    spec.add_texture(name="tower_dome", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[.12, .25, .56], rgb2=[.30, .27, .44], width=512, height=3072)
    add_track(kit, wb, tr); harden(spec)
    track_dressing(kit, tex, wb, tr); city(kit, tex, wb); arena_crowd.reset_registry()
    crane(kit, tex, wb, 1.95, 2.55, 2.75, 2.1); blimp(kit, tex, wb, (-2.6, 6.4, 3.9)); helicopter(kit, wb, (4.7, 3.0, 2.55), math.pi + .5)
    roof_stuff(kit, tex, spec, wb); foam_pit(kit, wb, np.random.default_rng(8))
    arena_crowd.jury(kit, spec, wb, C, center=(5.15, .95), yaw=math.atan2(.95, 5.15 - 1.6))
    if crowd:
        fans(kit, spec, wb, rng)
    p = np.array([-3.5, -7.5, 9.0]); d = np.array([1.4, 0, 0]) - p                  # warmes Hauptlicht mit Schatten, Gegenlicht der Sonne
    spot(wb, p, d / np.linalg.norm(d), [.62, .47, .40], 40, .5, shadow=True)
    p = np.array([2.5, 14.0, 5.5]); d = np.array([1.0, 0, .3]) - p
    spot(wb, p, d / np.linalg.norm(d), [.55, .34, .16], 50, .5)
    v = spec.visual
    v.headlight.ambient = [.40, .34, .40]; v.headlight.diffuse = [.14, .12, .13]; v.headlight.specular = [.03] * 3
    v.map.fogstart, v.map.fogend, v.map.znear = 40.0, 90.0, .004
    v.quality.shadowsize, v.quality.offsamples = 8192, 8
    v.global_.offwidth, v.global_.offheight = 1920, 1080
    v.quality.numslices, v.quality.numstacks = 20, 12
    spec.stat.extent = 4.0; spec.stat.center = [.7, 0, .5]

    def cam(name, pos, target, fovy=45):
        wb.add_camera(name=name, pos=list(pos), quat=look_quat(pos, target), fovy=fovy)
    cam("wide", [1.0, -6.6, 2.6], [.9, .4, .75], 50); cam("start", [-4.75, -.75, 3.25], [.6, .35, .55], 55); cam("gap", [-.75, -2.0, 1.75], [1.15, .5, .85], 55)
    cam("down", [.70, -1.55, 2.6], [.72, .25, -1.5], 60); cam("street", [.62, -4.6, -4.2], [.66, .2, .9], 52); cam("landing", [6.4, -1.55, 1.15], [1.6, .45, .55], 50)
    cam("blimp", [-2.2, 1.6, 2.9], [-2.6, 6.4, 3.85], 45)
    cam("jury", [3.3, -1.0, .75], [5.1, .95, .25], 45)
    return spec, tr


def render(ren, d, cam, strength=.35):
    ren.update_scene(d, cam); return glow(ren.render(), strength, 200)


if __name__ == "__main__":
    from pathlib import Path
    from PIL import Image
    spec, tr = build_spec(); m = spec.compile(); d = make_data(m, tr, tr.inrun_profile()[0][0] + .28)
    CrowdAnimator(m).apply(d, .4, .7, look_at=[.7, 0, 1.0]); mujoco.mj_forward(m, d)
    out = Path(__file__).resolve().parent / "renders" / "tower"; out.mkdir(parents=True, exist_ok=True)
    ren = mujoco.Renderer(m, 1080, 1920, max_geom=20000)
    for c in sys.argv[1:] or [m.camera(i).name for i in range(m.ncam)]:
        Image.fromarray(render(ren, d, c)).save(out / f"{c}.png"); print("saved", c, "geoms", ren.scene.ngeom)

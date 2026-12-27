"""Ninja-Arena "Dojo of Doom": Parcours ueber dem Wasser, Vollmond, Torii, Kirschbaeume, Taiko, Laternen.

Fahrtrichtung +x, die Rampe endet bei x = 0. Es kollidieren nur Bahn und Hindernisse aus ninja_track.
    python ninja_arena.py [Kamera ...]      # Bilder nach renders/ninja/
"""
from __future__ import annotations

import math
import sys

import mujoco
import numpy as np

import arena
import arena_crowd
import ninja_track as N
from arena import BOX, CAP, CYL, ELL, SPH, look_quat, qy, qz
from pool_arena import grid_faces, oriented, spot
from stunt_arena import C, STREET, CrowdAnimator, Tex, glow, pipe, strip
from stunt_track import roller_spec

WZ = -.42                                              # Wasserspiegel
RED, DARK, GOLD, PAPER, WOOD = (.80, .07, .07, 1), (.05, .05, .08, 1), (1., .72, .20, 1), (1., .42, .22, 1), (.42, .24, .13, 1)
STEEL, BLOSSOM = (.55, .36, .20, 1), ((1., .55, .72, 1), (1., .70, .82, 1), (.95, .42, .62, 1))
QX = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0]                                 # Zylinder laengs y
NP, NC = 260, 420                                      # Bluetenblaetter, Konfetti


def torii(kit, wb, x, y, w, h, z0, s=1., ry=0.):
    """Torii quer zur Fahrtrichtung (Oeffnung in x)."""
    b = wb.add_body(name=f"torii_{x:.2f}_{y:.2f}", pos=[x, y, z0], quat=qz(ry))
    for sy in (-1, 1):
        arena.cap(kit, b, [0, sy * w * 1.03, 0], [0, sy * w * .97, h], .026 * s, RED, shiny=.6); kit.deco(b, CYL, DARK, size=[.036 * s, .03 * s, 0], pos=[0, sy * w * 1.03, .03 * s])
    kit.deco(b, BOX, RED, size=[.016 * s, w * 1.16, .018 * s], pos=[0, 0, h * .80]); kit.deco(b, BOX, GOLD, emission=.4, size=[.020 * s, .032 * s, h * .055], pos=[0, 0, h * .885])
    n = 10
    for i in range(n):                                                                      # geschwungener Dachbalken
        a, c = (-1 + 2 * i / n), (-1 + 2 * (i + 1) / n); f = lambda t: h + .02 * s + .07 * s * abs(t) ** 2.5; W = w * 1.42
        for dz, r, col in ((0, .024, RED), (.036, .022, DARK)):
            arena.cap(kit, b, [0, a * W, f(a) + dz * s], [0, c * W, f(c) + dz * s], r * s, col, shiny=.6)


def lantern(kit, body, p, r=.05, col=PAPER):
    kit.deco(body, ELL, col, emission=1., size=[r, r, r * 1.18], pos=list(p))
    for s in (-1, 1):
        kit.deco(body, CYL, DARK, size=[r * .5, r * .12, 0], pos=[p[0], p[1], p[2] + s * r * 1.14])
    for k in (-.5, 0, .5):
        kit.deco(body, CYL, (.85, .22, .10, 1), emission=.6, size=[r * 1.012 * math.sqrt(1 - k * k), r * .025, 0], pos=[p[0], p[1], p[2] + k * r * 1.18])


def lantern_line(kit, wb, a, b, sag, n, r=.045):
    a, b = np.array(a, float), np.array(b, float); pt = lambda s: a + (b - a) * s - np.array([0, 0, 4 * sag * s * (1 - s)])
    for i in range(3 * n):
        arena.cap(kit, wb, pt(i / 3 / n), pt((i + 1) / 3 / n), .003, DARK)
    for i in range(1, n):
        lantern(kit, wb, pt(i / n) - [0, 0, r * 1.3], r, PAPER if i % 2 else (1., .78, .40, 1))


def cherry(kit, wb, x, y, z, s, rng):
    """Kirschbaum: verzweigter Stamm, Bluetenwolken."""
    p = np.array([x, y, z]); tips = []
    def branch(p, d, L, r, k):
        q = p + d * L; arena.cap(kit, wb, p, q, r, (.20, .11, .09, 1))
        if k == 0:
            tips.append(q); return
        for _ in range(3 if k > 1 else 2):
            e = d + rng.uniform(-.75, .75, 3) * [1, 1, .45] + [0, 0, .12]; branch(q, e / np.linalg.norm(e), L * rng.uniform(.62, .82), r * .66, k - 1)
        tips.append(q)
    branch(p, np.array([.10, 0, .99]), .42 * s, .045 * s, 3)
    for q in tips[1:]:
        for _ in range(4):
            kit.deco(wb, ELL, BLOSSOM[rng.integers(3)], shiny=.05, emission=.22, size=(s * rng.uniform(.07, .13, 3)).tolist(), pos=(q + s * rng.uniform(-.13, .13, 3)).tolist())


def taiko(kit, tex, wb, x, y, z, r):
    """Grosse Trommel, Fell zur Kamera (-y)."""
    kit.deco(wb, CYL, (.55, .10, .08, 1), shiny=.7, size=[r, r * .55, 0], pos=[x, y, z + r * 1.25], quat=QX)
    for s in (-1, 1):
        kit.deco(wb, CYL, GOLD, size=[r * 1.03, r * .05, 0], pos=[x, y + s * r * .5, z + r * 1.25], quat=QX)
        pipe(kit, wb, [x + s * r * .9, y, z], [x + s * r * .55, y, z + r * .55], r * .09, DARK)
    n = 32; a = np.linspace(0, 2 * math.pi, n, endpoint=False); yy = y - r * .56
    v = [(x, yy, z + r * 1.25)] + [(x + r * .97 * math.cos(t), yy, z + r * (1.25 + .97 * math.sin(t))) for t in a]; uv = [(.5, .5)] + [(.5 + .49 * math.cos(t), .5 - .49 * math.sin(t)) for t in a]
    tex.surface(wb, v, uv, oriented(v, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], lambda c: np.array([0, -1, 0])), "ninja_drum", emission=.15)


def island(kit, wb, x0, x1, y0, y1, top, rng):
    """Steinplattform im Wasser."""
    kit.deco(wb, BOX, (.17, .18, .24, 1), size=[(x1 - x0) / 2, (y1 - y0) / 2, (top - WZ + .1) / 2], pos=[(x0 + x1) / 2, (y0 + y1) / 2, (top + WZ - .1) / 2])
    kit.deco(wb, BOX, RED, emission=.12, size=[(x1 - x0) / 2 + .01, .004, .012], pos=[(x0 + x1) / 2, y0 - .002, top - .014])
    for x in np.arange(x0 + .1, x1, .17):
        kit.deco(wb, ELL, (.24, .25, .31, 1), shiny=.1, size=[rng.uniform(.07, .11), .06, rng.uniform(.05, .09)], pos=[x, y0 - .02, WZ + .02])


def course_dressing(kit, tex, spec, wb, c, gy=1.0):
    r, hw = c.ramp(), c.half_w; yo = hw + .018; strip(tex, wb, r, hw, "wood"); e = c.end(); strip(tex, wb, e, hw, "wood")
    for a, b in ((0, c.b0 - .002), (c.b1 + .002, c.rise0)):
        strip(tex, wb, np.array([[a, 0], [b, 0]]), hw, "wood")
    h, x0 = c.deck - WZ, r[0][0]
    for y in (-yo, yo):                                                                      # Rampenseiten
        v, uv, f = [], [], []
        for x, z in r:
            for zz in (WZ - .02, z - .018):
                v.append((x, y, zz)); uv.append(((x - x0) / (h * 3.41), 1 - (zz - WZ) / h))
        for i in range(len(r) - 1):
            a = 2 * i; f += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
        tex.surface(wb, v, uv, f, "ninja_side", two_sided=True, emission=.25)
    kit.deco(wb, BOX, (.06, .07, .12, 1), size=[.006, yo, h / 2], pos=[x0, 0, WZ + h / 2])
    for P in (r, np.array([[0, 0], [c.b0, 0]]), np.array([[c.b1, 0], [c.rise0, 0]]), e):      # rote Handlaeufe
        for y in (-yo, yo):
            for p, q in zip(P[:-1], P[1:]):
                pipe(kit, wb, [p[0], y, p[1] + .034], [q[0], y, q[1] + .034], .008, RED)
    for a, b in ((0., c.b0), (c.b1, c.rise0)):                                               # Stege auf Pfaehlen
        kit.deco(wb, BOX, WOOD, size=[(b - a) / 2, yo, .016], pos=[(a + b) / 2, 0, -.036])
        for x in np.linspace(a + .05, b - .05, max(2, int((b - a) / .55) + 1)):
            for y in (-yo, yo):
                kit.deco(wb, CYL, RED, shiny=.6, size=[.022, (-.03 - WZ + .1) / 2, 0], pos=[x, y, (-.03 + WZ - .1) / 2]); kit.deco(wb, CYL, DARK, size=[.026, .012, 0], pos=[x, y, -.04])
    v = []; f = []
    for i, (x, z) in enumerate(e):                                                           # Zielpodest: Seiten
        for y in (-yo, yo):
            kit.deco(wb, BOX, (.10, .10, .16, 1), size=[.004 if i in (0, len(e) - 1) else max(.004, (e[min(i + 1, len(e) - 1)][0] - e[i - 1][0]) / 4 + .001), .005, (z - WZ) / 2], pos=[x, y, (z + WZ) / 2 - .012])
    kit.deco(wb, BOX, (.10, .10, .16, 1), size=[(e[-1][0] - e[-2][0]) / 2, yo, (e[-1][1] - WZ) / 2 - .02], pos=[(e[-1][0] + e[-2][0]) / 2, 0, (e[-1][1] + WZ) / 2 - .02])
    L = (c.b1 - c.b0) / c.planks                                                              # Bruecke: Pfosten und Seile haengen an den Brettern
    for i in range(c.planks):
        b = spec.body(f"plank_{i}")
        for y in (-1, 1):
            Y = y * (hw - .008); kit.deco(b, CAP, (.75, .60, .38, 1), fromto=[0, Y, .10, L, Y, .10], size=[.006, 0, 0]); kit.deco(b, CAP, (.75, .60, .38, 1), fromto=[0, Y, .052, L, Y, .052], size=[.004, 0, 0])
            if i % 2 == 0:
                kit.deco(b, CAP, (.75, .60, .38, 1), fromto=[L / 2, Y, 0, L / 2, Y, .10], size=[.004, 0, 0])
    for x in (c.b0 - .03, c.b1 + .03):
        for y in (-1, 1):
            kit.deco(wb, CYL, RED, shiny=.6, size=[.024, .11, 0], pos=[x, y * (yo + .012), .07]); kit.deco(wb, SPH, GOLD, emission=.35, size=[.030, 0, 0], pos=[x, y * (yo + .012), .195])
    for i, x in enumerate(c.hx):                                                             # Galgen der Haemmer
        arena.cap(kit, wb, [x, gy + .05, WZ - .05], [x, gy, c.hz + .06], .030, RED, shiny=.6); lantern(kit, wb, [x, gy, c.hz + .17], .05); lantern(kit, wb, [x, -.16, c.hz - .10], .034)      # Kragarm von hinten, vorn bleibt es frei
        arena.cap(kit, wb, [x, -.18, c.hz + .02], [x, gy + .06, c.hz + .02], .022, DARK); arena.cap(kit, wb, [x, gy - .04, c.hz - .26], [x, gy - .38, c.hz + .02], .014, DARK); kit.deco(wb, CYL, GOLD, size=[.036, .05, 0], pos=[x, 0, c.hz], quat=qy(math.pi / 2))
        b = spec.body(f"hammer_{i}")
        for y in (-.085, .085):
            kit.deco(b, CYL, GOLD, shiny=.8, size=[.0655, .010, 0], pos=[0, y, -c.hl], quat=QX)
        for s in (-1, 1):
            kit.deco(b, CYL, RED, emission=.25, size=[.045, .0015, 0], pos=[0, s * .101, -c.hl], quat=QX)
    for i, x in enumerate(c.bx):                                                             # Drehbalken: Saeule, Ringe
        y = c.by * (1 if i % 2 == 0 else -1); zt = c.bz + .024
        kit.deco(wb, CYL, RED, shiny=.6, size=[.045, (zt - WZ + .05) / 2 - .02, 0], pos=[x, y, (zt + WZ - .05) / 2 - .02]); b = spec.body(f"beam_{i}"); lantern(kit, b, [0, 0, .10], .055)
        kit.deco(b, CYL, DARK, size=[.06, .032, 0])
        for k in range(4):
            a = math.pi / 2 * k; u = np.array([math.cos(a), math.sin(a), 0])
            for j, q in enumerate(np.arange(.14, c.br - .01, .10)):
                kit.deco(b, CAP, GOLD if j % 2 else DARK, emission=.2 if j % 2 else 0., fromto=[*(u * q), *(u * (q + .045))], size=[.0252, 0, 0])
    z = c.height(c.buzz); xb = c.buzz + .13                                                  # Buzzerwand
    kit.deco(wb, BOX, DARK, size=[.03, .26, .26], pos=[xb, 0, z + .26]); b = spec.body("buzzer"); n = 32
    a = np.linspace(0, 2 * math.pi, n, endpoint=False); v = [(-.0015, 0, 0)] + [(-.0015, .128 * math.cos(t), .128 * math.sin(t)) for t in a]; uv = [(.5, .5)] + [(.5 - .49 * math.cos(t), .5 - .49 * math.sin(t)) for t in a]
    tex.surface(b, v, uv, oriented(v, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], lambda q: np.array([-1, 0, 0])), "ninja_buzzer", emission=.7)
    for t in np.linspace(0, 2 * math.pi, 20, endpoint=False):
        kit.deco(wb, SPH, GOLD, emission=1., size=[.010, 0, 0], pos=[xb - .032, .19 * math.cos(t), z + .15 + .19 * math.sin(t) if z + .15 + .19 * math.sin(t) > z else z])


def headband(kit, spec, body="jaw_soft", emission=.12, col=(.92, .06, .08, 1)):
    """Rotes Ninja-Stirnband mit Knoten und Zipfeln fuer die Heldin (nur Optik). Kopfkoerper: x = oben, y = quer, z = hinten."""
    b = spec.body(body); n = 28; a = np.linspace(0, 2 * math.pi, n + 1); se = lambda v, e: np.sign(v) * np.abs(v) ** e
    P = np.stack([.0105 + .0305 * se(np.sin(a), .62), .0485 * se(np.cos(a), .62)], 1)
    for p, q in zip(P[:-1], P[1:]):
        c, v = (p + q) / 2, q - p; L = np.linalg.norm(v); w = math.atan2(v[1], v[0]) / 2
        kit.deco(b, BOX, col, emission=emission, size=[L / 2 + .0012, .0014, .0085], pos=[c[0], c[1], -.030], quat=[math.cos(w), 0, 0, math.sin(w)])
    kit.deco(b, ELL, col, emission=emission, size=[.008, .009, .007], pos=[.036, .030, -.018])
    for s, L in ((-1, .034), (1, .026)):                                                     # Zipfel wehen nach hinten
        w = np.array([.10 * s, .05 + .10 * s, 1.]); w /= np.linalg.norm(w); q = np.zeros(4); mujoco.mju_quatZ2Vec(q, w)
        kit.deco(b, BOX, col, emission=emission, size=[.0012, .0065, L], pos=(np.array([.036, .030, -.018]) + w * L).tolist(), quat=q.tolist())


def fans(spec, kit, tex, wb, c, rng):
    cols = [RED, DARK, GOLD, (.95, .94, .92, 1), (.15, .30, .75, 1)]; k = 0
    for x0, x1, y0, n, tiers in ((-.75, 1.75, 1.35, 10, 3), (3.95, 6.0, 1.35, 8, 3)):
        island(kit, wb, x0 - .15, x1 + .15, y0 - .16, y0 + .85, -.12, rng)
        for j in range(tiers):
            h = .10 + .13 * j; yy = y0 + .22 * j; kit.deco(wb, BOX, (.30, .16, .10, 1), size=[(x1 - x0) / 2 + .1, .11, h / 2], pos=[(x0 + x1) / 2, yy, -.12 + h / 2]); kit.deco(wb, BOX, GOLD, emission=.4, size=[(x1 - x0) / 2 + .1, .002, .005], pos=[(x0 + x1) / 2, yy - .111, -.12 + h - .008])
            for x in np.linspace(x0, x1, n - j % 2):
                xx = x + rng.uniform(-.03, .03); arena_crowd.add_fan(spec, wb, f"fan_{k}", [xx, yy, -.12 + h], -math.pi / 2 + rng.uniform(-.3, .3), cols[k % 5]); k += 1


def lane(kit, tex, spec, wb, c, gy=1.0):
    """Eine Bahn mit Physik und Optik."""
    M = lambda *a: kit.mat(*a)
    N.add_course(kit, wb, c, C["cream"], ((.62, .40, .22, 1), (.52, .32, .17, 1), (.70, .47, .27, 1)), ((M(DARK, .6, .4), M(STEEL, .9, .8)), (M(RED, .6, .4),), (M((1., .12, .15, 1), .8, .5),)))
    for g in spec.geoms:                                                                      # Kollisionskoerper der Hindernisse sind zugleich ihre Optik
        if g.name.startswith(("hammer", "beam", "buzzer")):
            g.group = 1
    N.harden(spec); course_dressing(kit, tex, spec, wb, c, gy)
    xr = c.ramp()[0][0]; torii(kit, wb, xr + .06, 0, .27, .58, c.deck - .02, .9); torii(kit, wb, c.rise0 + 1.05, 0, .33, .62, c.rise - .02, 1.)


def add_petals(spec, wb):
    for i, q in enumerate(BLOSSOM):
        spec.add_material(name=f"petal_{i}", rgba=list(q), emission=.5, specular=0., shininess=0.)
    for i, q in enumerate((RED, GOLD, (.95, .95, .95, 1), (.1, .8, .95, 1), (1., .3, .6, 1))):
        spec.add_material(name=f"confetti_{i}", rgba=list(q), emission=.6, specular=0., shininess=0.)
    for i in range(NP + NC):
        wb.add_geom(name=f"petal_{i}", type=ELL if i < NP else BOX, size=[.013, .008, .0016] if i < NP else [.011, .007, .001], pos=[0, 0, -5], material=f"petal_{i % 3}" if i < NP else f"confetti_{i % 5}", contype=0, conaffinity=0, group=1, density=0)


class Petals:
    """Fallende Kirschblueten; nach dem Buzzer schiessen zwei Konfettikanonen."""

    def __init__(self, model, c, seed=4):
        r = np.random.default_rng(seed); self.m, self.g0 = model, model.geom("petal_0").id; self.p = r.uniform([-3.2, -1.8, 0], [8., 3.2, 1], (NP, 3)); self.f = r.uniform(0, 1, (NP + NC, 4)); self.c = c; model.geom_sameframe[self.g0:self.g0 + NP + NC] = 0
        self.side = np.where(np.arange(NC) % 2, 1., -1.)

    def apply(self, t, since=-1.):
        f, m = self.f, self.m; H = 2.7; n = slice(self.g0, self.g0 + NP); z = np.mod(self.p[:, 2] * H - t * (.16 + .10 * f[:NP, 0]), H)
        m.geom_pos[n] = np.stack([self.p[:, 0] + .10 * np.sin(1.3 * t + 6 * f[:NP, 1]) + .05 * t % .5, self.p[:, 1] + .08 * np.sin(1.7 * t + 6 * f[:NP, 2]), WZ + z], 1)
        def quat(a, b): q = np.stack([np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), 0 * a], 1); return q
        m.geom_quat[n] = quat(1.2 * t * (1 + f[:NP, 0]) + 6 * f[:NP, 3], 6 * f[:NP, 1]); k = slice(self.g0 + NP, self.g0 + NP + NC)
        if since < 0:
            m.geom_pos[k] = [0, 0, -5]; return
        s, g = since, f[NP:]; tau = .30; e = tau * (1 - math.exp(-s / tau)); v = np.stack([(g[:, 0] - .75) * 2.6, -self.side * (.6 + 2.6 * g[:, 1]), 1.2 + 3.4 * g[:, 2]], 1); P = np.array([self.c.buzz - .05, 0, self.c.rise + .1]) + np.stack([0 * self.side, self.side * .42, 0 * self.side], 1) + v * e
        P[:, 2] -= .42 * max(0, s - .15) * (1 + .6 * g[:, 3]); P[:, 0] += .04 * np.sin(5 * s + 6 * g[:, 3]); P[:, 2] = np.maximum(P[:, 2], WZ + .003); m.geom_pos[k] = P; m.geom_quat[k] = quat(5 * s * (1 + g[:, 0]) + 6 * g[:, 1], 6 * g[:, 2])


def build_spec(c=None, seed=5, crowd=True, second=None):
    c = c or N.Course(); arena.C.clear(); arena.C.update(arena.C_GALA); arena.C.update(STREET); arena._STYLE[0] = "gala"
    rng = np.random.default_rng(seed); spec = roller_spec(); kit, tex, wb = arena.Kit(spec, 1, 1), Tex(spec), spec.worldbody
    spec.add_texture(name="ninja_dome", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.02, .04, .12], rgb2=[.02, .03, .09], width=512, height=3072)
    arena_crowd.reset_registry(); lane(kit, tex, spec, wb, c)
    wb.add_geom(name="water", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[30, 30, .1], pos=[0, 0, WZ], contype=0, conaffinity=0, group=1, material=kit.mat((.02, .06, .13, 1), .9, .5, .42, 0.))
    n, r = 144, 15.; th = np.linspace(-math.pi / 2, 1.5 * math.pi, n); z0, z1 = -5.2, 18.4
    v = [(2 + r * math.cos(t), r * math.sin(t), z) for z in (z0, z1) for t in th]; uv = [((.374 + (math.pi / 2 - t) / (2 * math.pi) + .04), 1 - j) for j in (0, 1) for t in th]
    tex.surface(wb, v, uv, oriented(v, grid_faces(2, n), lambda q: np.array([2, 0, 0]) - q * [1, 1, 0]), "ninja_sky", emission=1., shiny=0)
    zt, xr = c.deck, c.ramp()[0][0]
    tex.quad(wb, [xr + .04, .36, zt + .34], [0, -.72, 0], [0, 0, .24], "ninja_banner", two_sided=False, emission=.5)
    torii(kit, wb, 2.85, 5.6, 1.5, 2.3, WZ, 3.4, math.pi / 2)                                    # grosses Torii im Wasser
    w, h, xs, ys, zs = 2.1, .656, 2.85, 1.55, .72                                              # Leuchtschild
    kit.deco(wb, BOX, DARK, size=[w / 2 + .03, .02, h / 2 + .03], pos=[xs, ys + .022, zs + h / 2]); tex.quad(wb, [xs - w / 2, ys, zs], [w, 0, 0], [0, 0, h], "ninja_sign", emission=.6)
    for s in (-1, 1):
        kit.deco(wb, CYL, RED, shiny=.6, size=[.04, (zs + h + .12 - WZ) / 2, 0], pos=[xs + s * (w / 2 + .07), ys + .03, (zs + h + .12 + WZ) / 2])
    v = [(xs - w * .66, ys - .22, zs + h + .06), (xs + w * .66, ys - .22, zs + h + .06), (xs + w * .52, ys + .04, zs + h + .26), (xs - w * .52, ys + .04, zs + h + .26), (xs - w * .66, ys + .30, zs + h + .06), (xs + w * .66, ys + .30, zs + h + .06)]
    tex.surface(wb, v, [(0, 1), (4, 1), (4, 0), (0, 0), (0, 1), (4, 1)], [(0, 1, 2), (0, 2, 3), (3, 2, 5), (3, 5, 4)], "ninja_roof", two_sided=True, emission=.12)
    isl = [(1.98, 3.72, 1.62, 2.2, -.20)]
    for a in isl:
        island(kit, wb, *a, rng)
    for x in (2.25, 2.85, 3.45):
        taiko(kit, tex, wb, x, 1.90, -.20, .20)
    for x, y, s in ((-1.9, 2.3, 1.5), (6.9, 2.35, 1.6), (.9, 3.4, 1.5), (4.9, 3.5, 1.4)):
        island(kit, wb, x - .45, x + .45, y - .35, y + .35, -.28, rng); cherry(kit, wb, x, y, -.28, s, rng)
    for i, x in enumerate((-1.25, -.95, 1.98, 3.72, 6.25, 6.55)):                               # Fahnen
        y = 1.25 if i in (2, 3) else 1.1; pipe(kit, wb, [x, y, WZ], [x, y, 1.12], .012, DARK); tex.quad(wb, [x + .015, y, .42], [.22, .0, 0], [0, 0, .66], "ninja_flag_a" if i % 2 else "ninja_flag_b", two_sided=True, emission=.3)
    P = [(-2.6, 1.2, 1.55), (xs - w / 2 - .07, ys, zs + h + .1), (xs + w / 2 + .07, ys, zs + h + .1), (7.7, 1.2, 1.6)]
    for p in (P[0], P[3]):
        kit.deco(wb, CYL, RED, size=[.03, (p[2] - WZ) / 2, 0], pos=[p[0], p[1], (p[2] + WZ) / 2])
    lantern_line(kit, wb, P[0], P[1], .30, 15); lantern_line(kit, wb, P[2], P[3], .30, 13)
    for _ in range(90):                                                                       # schwimmende Blueten und Lichter
        x, y = rng.uniform(-3, 8), rng.uniform(-2.6, 1.2); kit.deco(wb, ELL, BLOSSOM[rng.integers(3)], emission=.3, size=[.018, .012, .003], pos=[x, y, WZ + .003], quat=qz(rng.uniform(0, 3)))
    far = 0. if second is None else second[1] - .1                                            # Lichter vor der vorderen Bahn
    for x, y in ((-1.4, -.95 + far), (.3, -1.25 + far), (1.5, -.85 + far), (4.0 if second is None else 4.7, -1.35 + far), (5.6, -.9 + far), (6.9, -1.2 + far), (.9, .8), (5.2, .85)):
        kit.deco(wb, BOX, WOOD, size=[.06, .06, .008], pos=[x, y, WZ + .008]); kit.deco(wb, BOX, (1., .70, .35, 1), emission=1., size=[.040, .040, .050], pos=[x, y, WZ + .066])
    arena_crowd.jury(kit, spec, wb, C, center=(c.buzz + .45, .95), yaw=.55)
    J = spec.body("jury"); J.pos = [J.pos[0], J.pos[1], -.05]; island(kit, wb, c.buzz + .1, c.buzz + 1.0, .45, 1.45, -.05, rng)
    if crowd:
        fans(spec, kit, tex, wb, c, rng)
    headband(kit, spec); add_petals(spec, wb)
    if second is not None:                                                                    # zweite Bahn (Course, y) mit blauer Ente davor
        c2, y2 = second; s2 = roller_spec(); k2 = arena.Kit(s2, 1, 1); lane(k2, Tex(s2), s2, s2.worldbody, c2, 1.0 - y2); headband(k2, s2, col=(.05, .42, 1., 1), emission=.3)
        spec.attach(s2, prefix="b_", frame=wb.add_frame(pos=[0, y2, 0]))
    p = np.array([0., -4.8, 4.6]); q = np.array([2.6, .2, 0]) - p; spot(wb, p, q / np.linalg.norm(q), [.52, .50, .58], 55, 1., shadow=True)
    p = np.array([5.5, 5.2, 3.8]); q = np.array([3.0, 0, .3]) - p; spot(wb, p, q / np.linalg.norm(q), [.34, .12, .10], 60, 1.)
    p = np.array([-1.5, 4.5, 3.8]); q = np.array([1.2, 0, .2]) - p; spot(wb, p, q / np.linalg.norm(q), [.10, .16, .36], 60, 1.)
    v = spec.visual; v.headlight.ambient = [.24, .25, .32]; v.headlight.diffuse = [.17, .17, .19]; v.headlight.specular = [.03] * 3
    v.map.fogstart, v.map.fogend, v.map.znear = 30., 80., .004; v.quality.shadowsize, v.quality.offsamples = 8192, 8; v.global_.offwidth, v.global_.offheight = 1920, 1080; v.quality.numslices, v.quality.numstacks = 16, 10
    spec.stat.extent = 3.5; spec.stat.center = [2.5, 0, .3]

    def cam(name, pos, target, fovy=45): wb.add_camera(name=name, pos=list(pos), quat=look_quat(pos, target), fovy=fovy)
    cam("duck", [xr + .62, -.42, c.deck + .30], [xr + .30, 0, c.deck + .22], 40)
    cam("wide", [2.4, -4.9, 1.5], [2.5, .4, .42], 50); cam("start", [xr - .75, -.62, 1.35], [1.2, .15, .05], 52); cam("bridge", [1.1, -1.3, .35], [1.2, .2, .10], 48); cam("hammers", [1.75, -.55, .55], [3.4, .1, .22], 52)
    cam("beams", [4.5, -1.35, .55], [4.6, .2, .16], 50); cam("goal", [5.9, -1.25, .75], [7.1, .25, .32], 50); cam("front", [7.6, -1.5, 1.05], [2.9, .3, .1], 52)
    return spec, c


def render(ren, d, cam, strength=.40):
    ren.update_scene(d, cam); return glow(ren.render(), strength, 190)


if __name__ == "__main__":
    from pathlib import Path
    from PIL import Image
    import stunt_track as S
    spec, c = build_spec(); m = spec.compile(); d = mujoco.MjData(m); e = S.make_data(m, c, c.ramp()[0][0] + .30); d.qpos[:] = e.qpos; d.ctrl[:] = e.ctrl; N.place(m, d, c, [.35, .55, .8, .2, .1])
    CrowdAnimator(m).apply(d, .4, .7, look_at=[1, 0, .3]); Petals(m, c).apply(2.3, .7); mujoco.mj_forward(m, d)
    out = Path(__file__).resolve().parent / "renders" / "ninja"; out.mkdir(parents=True, exist_ok=True); ren = mujoco.Renderer(m, 1080, 1920, max_geom=20000)
    for q in sys.argv[1:] or [m.camera(i).name for i in range(m.ncam)]:
        Image.fromarray(render(ren, d, q)).save(out / f"{q}.png"); print("saved", q, "geoms", ren.scene.ngeom)

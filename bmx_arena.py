"""BMX-Park im Abendrot: Holzrampe vom Startturm, Erdschanze, Landehuegel, Publikum, Ballons.

Kollision hat nur die Fahrbahn aus bmx_jump; alles hier ist Kulisse. Kante der Schanze bei x = 0, Boden z = 0.
    python bmx_arena.py [Kamera ...]      # Bilder nach renders/bmx/arena_*.png
"""
from __future__ import annotations

import json
import math
import sys

import mujoco
import numpy as np

import arena
import arena_crowd
import bmx_fit as F
import bmx_jump as J
import bmx_land as L
import bmx_ride as B
from arena import BOX, CYL, ELL, SPH, look_quat, qmul, qy, qz
from pool_arena import grid_faces, oriented, spot
from stunt_arena import C, STREET, CrowdAnimator, Tex, glow, pipe, scaffold, strip

WOOD, DARK, HAY, INK, LAMP = (.58, .37, .20, 1), (.30, .18, .10, 1), (.90, .70, .28, 1), (.05, .05, .07, 1), (1., .75, .36, 1)
COLS = [(1., .30, .10, 1), (.05, .62, .80, 1), (1., .80, .12, 1), (.95, .94, .92, 1), (.92, .15, .42, 1), (.25, .70, .30, 1)]
ND, NK, ST = 300, 380, 7                                                                  # Staub, Konfetti, Sterne
OPT = mujoco.MjvOption(); OPT.geomgroup[:] = [0, 1, 1, 0, 0, 0]


def course(geo):
    """Profile (Anlauf mit Schanze, Landung) genau wie in der Simulation."""
    B.SHOCK["k"] = geo[0]; R = J.Ride(geo[1], geo[2], math.radians(geo[3]), geo[4]); return R.prof, L.landing(R, *geo[5:])[0]


def mound(tex, wb, prof, half, y0=0., seed=0, front=None, back=None, spread=.62, crown="bmx_trail"):
    """Erdhuegel unter einem Laengsprofil: glatte Fahrspur oben, unregelmaessige Boeschung bis zum Rasen."""
    r = np.random.default_rng(seed); P = [tuple(p) for p in prof]; P = ([(P[0][0] - front, -.01)] if front else []) + P + ([(P[-1][0] + back, -.01)] if back else []); Q = [P[0]]
    for a, b in zip(P, P[1:]):                                                            # lange Stuecke teilen
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / .06)); Q += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]
    s = np.concatenate([[0], np.cumsum([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(Q, Q[1:])])]); tex.surface(wb, [(x, y0 + e * half, z + .0015) for x, z in Q for e in (1, -1)], [(u * .8, t) for u in s for t in (.2, .8)], oriented([(x, y0 + e * half, z) for x, z in Q for e in (1, -1)], grid_faces(len(Q), 2), lambda c: np.array([0, 0, 1.])), crown, emission=.10, shiny=.05)
    k = 7; n = r.normal(0, 1, (len(Q), k)); n = (n + np.roll(n, 1, 0) + np.roll(n, 2, 0)) / 2.2
    for e in (1, -1):
        v, uv = [], []
        for i, (x, z) in enumerate(Q):
            for j in range(k):
                q = j / (k - 1); h = max(z, 0) + .012; w = half - .004 + q ** 1.25 * (spread * h + .05); d = .085 * h * math.sin(math.pi * q) * n[i, j]; zz = z + .0015 - (h + .02) * q ** .9; v.append((x + .5 * d, y0 + e * (w + d), zz)); uv.append((s[i] * .9, .9 * (w + (h * q))))
        tex.surface(wb, v, uv, oriented(v, grid_faces(len(Q), k), lambda c: np.array([0, e, 1.])), "bmx_dirt", two_sided=True, emission=.10, shiny=.03)


def balloon(kit, tex, wb, p, r, name, face):
    """Heissluftballon mit Korb; face = Richtung, in die das Logo zeigt."""
    b = wb.add_body(name="ballon_" + name, pos=list(p), quat=qz(face)); n, k = 40, 22; v, uv = [], []
    for j in range(k + 1):
        q = j / k; t = math.pi * (.02 + .84 * q); R = r * math.sin(t) * (1 if q < .5 else 1 - .22 * ((q - .5) / .5) ** 2); z = r * (1.05 * math.cos(t) if q < .5 else 1.35 * math.cos(t))
        for i in range(n + 1):
            a = 2 * math.pi * i / n; v.append((R * math.cos(a), R * math.sin(a), z)); uv.append(((.25 - i / n) % 1. if 0 < i < n else .25 - i / n + (1 if i == n else 0), q))
    uv = [(.25 - i / n + 1, q) for q in [j / k for j in range(k + 1)] for i in range(n + 1)]; f = oriented(v, grid_faces(k + 1, n + 1), lambda c: c); tex.surface(b, v, uv, f, name, emission=.42, shiny=.2); zb = 1.35 * r * math.cos(math.pi * .86); rb = r * math.sin(math.pi * .86) * .78
    kit.deco(b, BOX, (.52, .33, .17, 1), size=[.16 * r, .16 * r, .12 * r], pos=[0, 0, zb - .55 * r]); kit.deco(b, BOX, DARK, size=[.175 * r, .175 * r, .02 * r], pos=[0, 0, zb - .43 * r]); kit.deco(b, ELL, (1., .62, .15, 1), emission=1., size=[.05 * r, .05 * r, .12 * r], pos=[0, 0, zb - .12 * r])
    for i in range(8):
        a = math.pi / 4 * i + .39; arena.cap(kit, b, [.16 * r * math.copysign(1, math.cos(a)), .16 * r * math.copysign(1, math.sin(a)), zb - .43 * r], [rb * math.cos(a), rb * math.sin(a), zb], .006 * r, INK)


def bike(spec, wb, name, p, yaw, col, lean=.0):
    """Geparktes BMX aus denselben Blender-Teilen."""
    b = wb.add_body(name=name, pos=list(p), quat=qmul(qz(yaw), [math.cos(lean / 2), math.sin(lean / 2), 0, 0])); spec.add_material(name=name, rgba=list(col), specular=.9, shininess=.8, emission=.12)
    O = dict(frame=[(0, 0, 0)], fork=[(0, 0, 0)], slider=[(0, 0, 0)], front=[(F.FRONT, 0, F.R)], rear=[(F.REAR, 0, F.R)], crank=[(0, 0, F.BB)], pedal=[(F.CRANK, F.PED_Y, F.BB), (-F.CRANK, -F.PED_Y, F.BB)])
    for m in [m.name for m in spec.meshes if m.name.startswith("bmx_") and "__" in m.name]:
        part, mat = m[4:].split("__")
        for o in O[part]:
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=m, material=name if mat == "paint" else "bmx_" + mat, pos=list(o), contype=0, conaffinity=0, group=1, density=0)


def hay(kit, wb, x, y, z=0., yaw=0., s=1.):
    kit.deco(wb, BOX, HAY, shiny=.05, emission=.08, size=[.17 * s, .085 * s, .075 * s], pos=[x, y, z + .075 * s], quat=qz(yaw)); c, d = math.cos(yaw), math.sin(yaw)
    for e in (-.08, .08):
        kit.deco(wb, BOX, (.75, .20, .12, 1), size=[.006 * s, .0865 * s, .0765 * s], pos=[x + e * s * c, y + e * s * d, z + .075 * s], quat=qz(yaw))


def pine(kit, wb, x, y, h, rng):
    arena.cap(kit, wb, [x, y, 0], [x, y, h * .4], .035 * h, (.36, .23, .15, 1), shiny=.1)
    for i in range(6):
        q = i / 6; kit.deco(wb, ELL, [(.13, .36, .22, 1), (.17, .43, .24, 1)][i % 2], shiny=.1, size=[h * (.25 - .20 * q), h * (.25 - .20 * q), h * .13], pos=[x + rng.uniform(-.01, .01), y, h * (.30 + .65 * q)], quat=qz(rng.uniform(0, 3)))


def bunting(kit, wb, a, b, sag, n):
    a, b = np.array(a, float), np.array(b, float); pt = lambda s: a + (b - a) * s - np.array([0, 0, 4 * sag * s * (1 - s)]); yaw = math.atan2(b[1] - a[1], b[0] - a[0])
    for i in range(n):
        p, q = pt(i / n), pt((i + 1) / n); arena.cap(kit, wb, p, q, .003, INK); m = (p + q) / 2
        kit.deco(wb, BOX, COLS[i % 6], emission=.25, size=[.034, .0015, .034], pos=(m - [0, 0, .035]).tolist(), quat=qmul(qz(yaw), qy(math.pi / 4)))


def scenery(spec, take=2, seed=3, crowd=True, geo=None):
    A, Z = course(geo); rng = np.random.default_rng(seed); kit, tex, wb = arena.Kit(spec, 1, 1), Tex(spec), spec.worldbody
    for l in list(wb.lights):
        spec.delete(l)
    J.surface(spec, A, "anlauf"); J.surface(spec, Z, "landung")                           # nur Kontrolle, Gruppe 0 ist unsichtbar
    n, r = 96, 17.; H, z0 = 2 * math.pi * r / 4, -3.45; th = np.linspace(0, 2 * math.pi, n + 1); v = [(r * math.cos(t) + 1, r * math.sin(t), z0 + H * q) for q in (1, .75, .5, .25, 0) for t in th]; uv = [(.855 - t / (2 * math.pi) + 1, 1 - q) for q in (1, .75, .5, .25, 0) for t in th]
    tex.surface(wb, v, uv, oriented(v, grid_faces(5, n + 1), lambda c: np.array([1, 0, c[2]]) - c), "bmx_sky", emission=6., shiny=0.); spec.add_texture(name="bmx_dome", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[.11, .18, .48], rgb2=[.11, .18, .48], width=128, height=768)
    g = 30; xs = np.linspace(-16, 18, g + 1); ys = np.linspace(-17, 17, g + 1); v = [(x, y, -.004) for y in ys for x in xs]; tex.surface(wb, v, [(x * .45, y * .45) for x, y, _ in v], oriented(v, grid_faces(g + 1, g + 1), lambda c: np.array([0, 0, 1.])), "bmx_grass", emission=.08, shiny=.02)
    i0 = next(i for i, p in enumerate(A) if abs(p[1]) < 1e-9); mound(tex, wb, A[i0:], .20, back=.16, seed=1); mound(tex, wb, Z, .23, front=.20, seed=2)
    v = [(x, y, -.0015) for y in (-.62, .62) for x in (-1.9, 8.2)]; tex.surface(wb, v, [(x * .9, y * .9) for x, y, _ in v], oriented(v, [(0, 1, 3), (0, 3, 2)], lambda c: np.array([0, 0, 1.])), "bmx_dirt", emission=.08, shiny=.02)
    W = A[:i0 + 1]; strip(tex, wb, W, .17, "wood", lift=.0015)                             # Startturm mit Holzrampe
    x0, h = W[0]; w = .17
    for y in (-w - .01, w + .01):
        for a, b in zip(W, W[1:]):
            arena.cap(kit, wb, [a[0], y, a[1] - .012], [b[0], y, b[1] - .012], .013, COLS[0], emission=.15)
    kit.deco(wb, BOX, WOOD, size=[.42, .42, .02], pos=[x0 - .41, 0, h - .022]); scaffold(kit, wb, x0 - .80, x0 - .04, -.38, .38, h - .04, 2, .014, 4)
    for x in np.linspace(x0 + .35, W[1][0] - .1, 5):
        z = np.interp(x, [p[0] for p in W], [p[1] for p in W]) - .03
        for y in (-w, w):
            pipe(kit, wb, [x, y, 0], [x, y, z], .011)
        pipe(kit, wb, [x, -w, z * .5], [x, w, z * .5], .008); x1 = x + .45; zz = np.interp(x1, [p[0] for p in W], [p[1] for p in W]) - .04
        if x1 < W[-1][0]:
            pipe(kit, wb, [x, -w, .03], [x1, -w, zz], .007); pipe(kit, wb, [x, w, .03], [x1, w, zz], .007)
    for y in (-.40, .40):                                                                 # Gelaender, Fahnen
        for x in (x0 - .80, x0 - .02):
            pipe(kit, wb, [x, y, h], [x, y, h + .24], .010)
        pipe(kit, wb, [x0 - .80, y, h + .24], [x0 - .02, y, h + .24], .010, COLS[2]); arena.cap(kit, wb, [x0 - .80, y, h], [x0 - .80, y, h + .85], .009, INK); kit.deco(wb, BOX, COLS[1 if y > 0 else 4], emission=.3, size=[.14, .003, .08], pos=[x0 - .65, y, h + .76])
    tex.quad(wb, [x0 - .80, -.40, h - .42], [.76, 0, 0], [0, 0, .119], "banner_hf_y", emission=.35, two_sided=True); tex.quad(wb, [x0 - .80, -.40, h - 1.1], [.76, 0, 0], [0, 0, .119], "banner_pollen", emission=.35, two_sided=True)
    kit.deco(wb, BOX, DARK, size=[1.34, .035, .36], pos=[1.45, 2.66, 1.93]); tex.quad(wb, [.15, 2.62, 1.61], [2.6, 0, 0], [0, 0, .65], "bmx_sign", emission=.6)                # Schild ueber dem Publikum
    for x in (.2, 2.7):
        pipe(kit, wb, [x, 2.70, 0], [x, 2.70, 2.35], .035)
    for x in np.linspace(.15, 2.75, 14):
        for z in (1.56, 2.31):
            kit.deco(wb, SPH, LAMP, emission=1., size=[.022, 0, 0], pos=[x, 2.61, z])
    X = Z[-1][0] - 1.35                                                                    # Torbogen am Auslauf
    for y in (-.52, .52):
        kit.deco(wb, CYL, COLS[0], emission=.2, size=[.035, .42, 0], pos=[X, y, .42]); hay(kit, wb, X - .02, y * 1.45, 0, 1.57)
    kit.deco(wb, BOX, INK, size=[.03, .60, .10], pos=[X, 0, .92]); tex.quad(wb, [X - .032, .58, .832], [0, -1.16, 0], [0, 0, .181], "banner_hf_y", emission=.5); tex.quad(wb, [X + .032, -.58, .832], [0, 1.16, 0], [0, 0, .181], "banner_pollen", emission=.5)
    kit.deco(wb, BOX, INK, size=[.16, .012, .085], pos=[-.62, .60, .235]); tex.quad(wb, [-.77, .586, .16], [.30, 0, 0], [0, 0, .15], f"bmx_take{take}", emission=.55); pipe(kit, wb, [-.62, .605, 0], [-.62, .605, .16], .012, WOOD)
    for x, y, a, nm in ((-2.75, 1.22, 0, "banner_pollen_p"), (-.35, -.0, 0, None), (4.35, 1.10, 0, "banner_hf"), (-4.75, 1.22, 0, "banner_hf_y")):      # Banden
        if nm:
            kit.deco(wb, BOX, INK, size=[.80, .012, .125], pos=[x + .8, y + .014, .135]); tex.quad(wb, [x, y, .01], [1.6, 0, 0], [0, 0, .25], nm, emission=.35)
    tiers = 4; xa, xb = -.35, 3.35                                                         # Holztribuene
    for j in range(tiers):
        hh, y = .14 + .19 * j, 1.35 + .27 * j; kit.deco(wb, BOX, WOOD if j % 2 else (.66, .44, .25, 1), shiny=.1, size=[(xb - xa) / 2 + .15, .135, .02], pos=[(xa + xb) / 2, y, hh - .02]); kit.deco(wb, BOX, DARK, size=[(xb - xa) / 2 + .12, .012, .085], pos=[(xa + xb) / 2, y + .12, hh + .06]); kit.deco(wb, BOX, COLS[(j * 2) % 6], emission=.15, size=[(xb - xa) / 2 + .15, .004, .02], pos=[(xa + xb) / 2, y - .137, hh - .02])
        for x in np.linspace(xa, xb, 6):
            pipe(kit, wb, [x, y, 0], [x, y, hh - .03], .012, DARK)
        if crowd:
            for i, x in enumerate(np.linspace(xa + .1 * (j % 2), xb - .1 * (j % 2), 15 - j % 2)):
                arena_crowd.add_fan(spec, wb, f"fan_{j}_{i}", [x + rng.uniform(-.03, .03), y, hh], -math.pi / 2 + rng.uniform(-.3, .3), COLS[rng.integers(6)])
    arena_crowd.jury(kit, spec, wb, C, center=(4.35, 1.75), yaw=math.pi / 2 - .32); jb = spec.body("jury"); jb.pos = [4.35, 1.75, .26]; kit.deco(wb, BOX, WOOD, size=[.62, .34, .13], pos=[4.35, 1.75, .13], quat=qz(-.32))
    mound(tex, wb, [(-3.9, 0), (-3.4, .34), (-3.15, .36), (-2.7, 0)], .22, 2.25, seed=5); mound(tex, wb, [(5.2, 0), (5.7, .42), (6.0, .44), (6.6, .02)], .26, 2.6, seed=6)                    # zweite Linie mit wartenden Fahrern
    bike(spec, wb, "park_a", [-3.28, 2.25, .362], -.5, (.05, .62, .80, 1), .10); bike(spec, wb, "park_b", [5.85, 2.6, .442], -2.6, (.95, .20, .50, 1), -.10); bike(spec, wb, "park_c", [-1.55, 1.75, .0], -.25, (.20, .72, .32, 1), .16)
    for i, (x, y, yaw) in enumerate(((-2.45, 1.75, -1.4), (-2.10, 1.85, -1.7), (5.0, 2.35, -1.8), (6.75, 1.9, -2.2))):
        hay(kit, wb, x, y, 0, yaw + 1.57); 
        if crowd:
            arena_crowd.add_fan(spec, wb, f"wait_{i}", [x, y, .15], yaw, COLS[i % 6])
    for x, y, a in ((-1.2, -.78, .1), (2.9, -.84, .04), (4.2, -.80, -.1), (5.4, -.85, .12), (-2.2, -.70, .3), (1.05, .62, .1), (3.4, .66, -.1), (4.6, .64, .1)):
        hay(kit, wb, x, y, 0, a)
    for x, y, hh in [(rng.uniform(-9, 11), rng.uniform(4.2, 9.5), rng.uniform(1.3, 2.7)) for _ in range(46)] + [(rng.uniform(-11, -7), rng.uniform(-6, 4), rng.uniform(1.2, 2.5)) for _ in range(12)] + [(rng.uniform(9.2, 13), rng.uniform(-6, 4), rng.uniform(1.2, 2.5)) for _ in range(12)]:
        pine(kit, wb, x, y, hh, rng)
    for _ in range(120):                                                                   # Steine und Blumen im Gras
        x, y = rng.uniform(-6, 9), rng.choice([rng.uniform(-3.2, -.72), rng.uniform(2.9, 5)]); q = rng.uniform(.012, .035)
        if rng.uniform() < .4:
            kit.deco(wb, ELL, (.55, .50, .48, 1), shiny=.1, size=[q * 1.3, q, q * .7], pos=[x, y, q * .2])
        else:
            arena.cap(kit, wb, [x, y, 0], [x, y, .05 + q], .003, (.25, .5, .2, 1)); kit.deco(wb, ELL, COLS[rng.integers(6)], emission=.25, size=[.013, .013, .006], pos=[x, y, .055 + q])
    for a, b, s, k in (([-.35, 2.68, 2.1], [-4.4, 2.6, 1.7], .30, 30), ([3.2, 2.68, 2.1], [6.6, 3.0, 1.7], .28, 26), ([X, .55, 1.0], [3.2, 2.68, 2.1], .25, 24)):
        bunting(kit, wb, a, b, s, k)
    for x, y in ((-4.4, 2.6), (6.6, 3.0)):
        pipe(kit, wb, [x, y, 0], [x, y, 1.72], .018, WOOD)
    pipe(kit, wb, [-.35, 2.68, 0], [-.35, 2.68, 2.12], .018, WOOD); pipe(kit, wb, [3.2, 2.68, 0], [3.2, 2.68, 2.12], .018, WOOD)
    for x, y, z, rr, nm in ((-2.1, 6.6, 3.6, 1.05, "bmx_balloon_hf"), (4.6, 7.6, 4.2, 1.15, "bmx_balloon_po"), (.9, 11.5, 5.4, .95, "bmx_balloon_c"), (9.5, 5.5, 3.4, .8, "bmx_balloon_hf")):
        balloon(kit, tex, wb, [x, y, z], rr, nm if x < 9 else "bmx_balloon_hf", math.atan2(-3 - y, 1.2 - x)) if x < 9 else None
    for i in range(ND):
        wb.add_geom(name=f"dust_{i}", type=ELL, size=[.01] * 3, pos=[0, 0, -3], rgba=[.80, .58, .38, 0], contype=0, conaffinity=0, group=1, density=0)
    for i in range(NK):
        wb.add_geom(name=f"konf_{i}", type=BOX, size=[.016, .011, .001], pos=[0, 0, -3], material=kit.mat(COLS[i % 6], .3, .2, 0., .5), contype=0, conaffinity=0, group=1, density=0)
    for i in range(3 * ST):
        wb.add_geom(name=f"star_{i}", type=BOX, size=[.010, .003, .003], pos=[0, 0, -3], material=kit.mat((1., .85, .15, 1), .3, .2, 0., .8), contype=0, conaffinity=0, group=1, density=0)
    aim = lambda p, q: (np.array(q, float) - p) / np.linalg.norm(np.array(q, float) - p)
    p = np.array([-3.2, -7.5, 7.6]); spot(wb, p, aim(p, [1., .4, .2]), [.80, .68, .55], 50, 1., shadow=True)
    p = np.array([5.5, 9.0, 4.6]); spot(wb, p, aim(p, [.8, 0, .4]), [.62, .36, .20], 60, 1.)
    q = spec.visual; q.headlight.ambient = [.36, .32, .36]; q.headlight.diffuse = [.18, .17, .17]; q.headlight.specular = [.04] * 3; q.map.fogstart, q.map.fogend, q.map.znear, q.map.zfar = 60., 160., .003, 12.; q.quality.shadowsize, q.quality.offsamples = 8192, 8; q.global_.offwidth, q.global_.offheight = 1920, 1080; q.quality.numslices, q.quality.numstacks = 18, 12; spec.stat.extent = 4.; spec.stat.center = [1.2, 0, .5]
    cam = lambda name, pos, target, fovy=45: wb.add_camera(name="k_" + name, pos=list(pos), quat=look_quat(pos, target), fovy=fovy)
    cam("wide", [1.2, -6.6, 1.5], [1.2, .5, 1.05], 52); cam("side", [.65, -2.3, .75], [.65, .3, .75], 50); cam("start", [x0 - 1.1, -1.4, h + .55], [x0 + 1.2, .2, h - .6], 55); cam("low", [2.4, -1.05, .16], [.9, .1, .62], 60); cam("land", [5.0, -1.3, .55], [2.2, .3, .35], 50); cam("jury", [4.0, -.2, .75], [4.4, 1.75, .5], 50)


class Arena:
    """Kompilierte Arena; put(q) uebernimmt eine Gelenkstellung aus der Simulation."""

    def __init__(self, geo, take=2, crowd=True, size=(720, 1280)):
        arena.C.clear(); arena.C.update(arena.C_GALA); arena.C.update(STREET); arena._STYLE[0] = "gala"; arena_crowd.reset_registry(); self.geo = geo; B.SHOCK["k"] = geo[0]; self.m = m = B.build(False, True, lambda s: scenery(s, take, crowd=crowd, geo=geo)).compile(); self.d = mujoco.MjData(m); s = B.build(True).compile(); W = {0: 7, 1: 4}
        self.map = [(int(m.joint(s.joint(i).name).qposadr[0]), int(s.jnt_qposadr[i]), W.get(int(s.jnt_type[i]), 1)) for i in range(s.njnt)]; self.crowd = CrowdAnimator(m); self.ren = mujoco.Renderer(m, *size, max_geom=40000); self.fx = tuple(m.geom(n).id for n in ("dust_0", "konf_0", "star_0")); r = np.random.default_rng(1); self.fd, self.fk = r.uniform(0, 1, (ND, 5)), r.uniform(0, 1, (NK, 5))
        for i in range(m.nmat):
            if m.mat(i).name.endswith("bmx_sky"):
                m.mat_rgba[i] = [.155, .155, .155, 1]; m.mat_specular[i] = 0
        for g, n in zip(self.fx, (ND, NK, 3 * ST)):
            m.geom_sameframe[g:g + n] = 0

    def put(self, q):
        for i, j, w in self.map:
            self.d.qpos[i:i + w] = q[j:j + w]

    def dust(self, puffs):
        """puffs: je Wolke (Sekunden seit Beginn, Ort, Staerke, Fahrtrichtung in m/s)."""
        g, n, f = self.fx[0], ND // max(1, len(puffs)), self.fd; m = self.m; m.geom_rgba[g:g + ND, 3] = 0; m.geom_pos[g:g + ND] = [0, 0, -3]
        for i, (s, p, a, v) in enumerate(puffs):
            k = slice(g + i * n, g + (i + 1) * n); q = f[i * n:(i + 1) * n]
            if s <= 0 or s > 1.6 or a <= 0:
                continue
            e = .35 * (1 - math.exp(-s / .35)); m.geom_pos[k] = np.array(p) + np.stack([(v * (.15 + .5 * q[:, 0]) - .25 * (q[:, 3] - .3)) * e, (q[:, 1] - .5) * 1.1 * e, .02 + (.05 + .50 * q[:, 2]) * e * a], 1); r = (.006 + .030 * e / .35 * (.35 + q[:, 3])) * a; m.geom_size[k] = np.stack([r, r, .7 * r], 1); m.geom_rbound[k] = r; m.geom_rgba[k, 3] = .13 * max(0, 1 - s / 1.6) ** 1.4 * (.4 + .6 * q[:, 4])

    def confetti(self, s, x):
        g, f, m = self.fx[1], self.fk, self.m; k = slice(g, g + NK)
        if s <= 0:
            m.geom_pos[k] = [0, 0, -3]; return
        side = np.where(np.arange(NK) % 2, 1., -1.); e = .4 * (1 - math.exp(-s / .4)); P = np.stack([x + (f[:, 0] - .5) * 3.4 * e, side * .55 - side * (f[:, 1] * 2.2 - .3) * e, .75 + (.6 + 3.2 * f[:, 2]) * e], 1); P[:, 2] = np.maximum(P[:, 2] - .55 * max(0, s - .25) * (1 + .5 * f[:, 3]), .004); a, b = 6 * s * (1 + f[:, 0]) + 6 * f[:, 1], 6 * f[:, 2]; m.geom_pos[k] = P; m.geom_quat[k] = np.stack([np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), 0 * a], 1)

    def stars(self, w, c, t):
        m = self.m
        for i in range(ST):
            b = 2 * math.pi * i / ST + 3.4 * t; p = c + np.array([.10 * math.cos(b), .10 * math.sin(b), .10 + .01 * math.sin(5 * t + i)])
            for j in range(3):
                g = self.fx[2] + 3 * i + j; h = math.pi * j / 3 + .4; m.geom_pos[g] = p if w > 0 else [0, 0, -3]; m.geom_quat[g] = [math.cos(h / 2), 0, math.sin(h / 2), 0]; m.geom_size[g] = np.array([.011, .003, .003]) * max(w, .01)

    def render(self, cam, strength=.28):
        self.ren.update_scene(self.d, cam, scene_option=OPT); return glow(self.ren.render(), strength, 205)


if __name__ == "__main__":
    import os
    from PIL import Image
    P = json.load(open("assets/bmx/flip.json")); geo = tuple(P["geo"]); f = "renders/bmx/still.npz"; os.makedirs("renders/bmx", exist_ok=True)
    if not os.path.exists(f):
        R = L.ride(geo, None, T=.02)[2]; o, Q = R.run(4.2, L.control(P["p"], R.S), None, rec=True); np.savez(f, o=o, Q=Q)
    Z = np.load(f); o, Q = Z["o"], Z["Q"]; k = np.where(o[:, 11] > 0)[0][0]; A = Arena(geo, 2, True, (1080, 1920)); A.crowd.apply(A.d, .4, .8, look_at=[.6, 0, .9]); A.put(Q[(k + 17) * 10]); A.dust([(.3, [0, 0, .20], 1., 1.)]); mujoco.mj_forward(A.m, A.d); print("Koerperteile", A.m.nbody, "geoms", A.m.ngeom, flush=True)
    for c in sys.argv[1:] or ["wide", "side", "start", "low", "land", "jury"]:
        Image.fromarray(A.render("k_" + c)).save(f"renders/bmx/arena_{c}.png"); print("saved", c, A.ren.scene.ngeom, flush=True)

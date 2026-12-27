"""Looping-Arena: Mitternachts-Rummel mit brennendem Looping, Riesenrad, Zirkuszelt und Popcorngrube.

Fahrtrichtung +x, der Looping beginnt bei x = 0. Nur die Bahn kollidiert.
    python loop_arena.py [Kamera ...]      # Bilder nach renders/loop/
"""
from __future__ import annotations

import math
import sys

import mujoco
import numpy as np

import arena
import arena_crowd
import loop_track as L
from arena import BOX, CYL, ELL, SPH, look_quat, qy, qz
from pool_arena import grid_faces, oriented, spot, string_lights
from stunt_arena import C, FLAME, STREET, CrowdAnimator, Tex, glow, pipe, scaffold, strip
from stunt_track import roller_spec

GZ, WARM = -.024, (1., .80, .42, 1)                    # Festplatz, Gluehbirnen
WHEEL, WR, NW = np.array([-1.15, 3.1, 1.62]), 1.30, 8  # Riesenrad: Nabe, Radius, Gondeln
NF, NJ, NS = 1700, 420, 140                            # Flammen am Looping, Flammensaeulen, Funken
PIT_L, PIT_W = 1.35, .40


def layout(lp):
    p = lp.path(); e = p["P"][p["b"] - 1]
    return dict(p=p, exit=e, pit=(e[0] + 1.1, e[0] + 1.1 + PIT_L), mid=p["P"][(p["a"] + p["b"]) // 2])


def rims(lp, dy, dn):
    """Kurve laengs des Loopings: dy = quer (Rand), dn = nach aussen."""
    P, t, e2 = L.loop_nodes(lp); T = np.vstack([t, t[-1:]]); N = np.cross(T, e2)
    return P + dy * e2 - dn * N, N, T, e2


def dress_track(kit, tex, wb, lp, lay):
    r = lp.ramp(); yo = lp.half_w + .018; strip(tex, wb, r, lp.half_w, "wood")
    x0, w = r[0][0], -r[0][0]; h = lp.deck - GZ
    for y in (-yo, yo):                                                              # Seitenwaende der Rampe
        v, uv, f = [], [], []
        for x, z in r[:-1]:
            for zz in (GZ, max(z - .018, GZ + .001)):
                v.append((x, y, zz)); uv.append(((x - x0) / w, 1 - (zz - GZ) / h))
        for i in range(len(r) - 2):
            a = 2 * i; f += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
        tex.surface(wb, v, uv, f, "loop_side", two_sided=True, emission=.22)
        for i in range(len(r) - 1):
            pipe(kit, wb, [r[i][0], y, r[i][1] + .034], [r[i + 1][0], y, r[i + 1][1] + .034], .008, C["pink"])
    A, N, T, e2 = rims(lp, lp.half_w, -.0008); B = rims(lp, -lp.half_w, -.0008)[0]      # Holz innen, Lack aussen
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))])
    v = np.stack([A, B], 1).reshape(-1, 3); uv = np.stack([np.stack([s * .5, 0 * s], 1), np.stack([s * .5, 0 * s + 1], 1)], 1).reshape(-1, 2)
    tex.surface(wb, v, uv, [q for i in range(len(A) - 1) for q in ((2 * i, 2 * i + 1, 2 * i + 3), (2 * i, 2 * i + 3, 2 * i + 2))], "wood", shiny=.5, emission=.12)
    for dy in (lp.half_w + .017, -lp.half_w - .017):                                   # Rohre und Birnen an beiden Raendern
        R, N, *_ = rims(lp, dy, -.032); O = rims(lp, dy, .034)[0]; k = 0.0
        for i in range(len(R) - 1):
            pipe(kit, wb, R[i], R[i + 1], .008, C["lemon"]); pipe(kit, wb, O[i], O[i + 1], .010, C["pink"])
            k += np.linalg.norm(O[i + 1] - O[i])
            if k > .085:
                k = 0; kit.deco(wb, SPH, WARM, emission=1., size=[.0125, 0, 0], pos=(rims_side(O[i], dy, e2)).tolist())
    O = rims(lp, 0, .040)[0]; n = len(O); top = O[n // 2]                               # Stahlgeruest beiderseits
    for dy in (lp.half_w + .11, -lp.half_w - .11):
        for fr in ((.24, .36, .5, .64, .76) if dy > 0 else (.26, .74)):          # vorn nur zwei Stuetzen, sonst verdecken sie die Fahrt
            q = O[int(fr * n)] + dy * e2
            foot = np.array([q[0] + (fr - .5) * (-1.6 if dy > 0 else -2.6), q[1] + .25 * np.sign(dy), GZ])
            pipe(kit, wb, q, foot, .013, C["silver"]); pipe(kit, wb, q, q - (dy - np.sign(dy) * lp.half_w) * e2, .010, C["silver"])
            kit.deco(wb, CYL, C["black"], size=[.04, .008, 0], pos=[foot[0], foot[1], GZ + .008])
    e = lay["exit"]; x1 = e[0] + lp.runout
    tex.quad(wb, [e[0] - .02, e[1] + lp.half_w, .0008], [x1 - e[0], 0, 0], [0, -2 * lp.half_w, 0], "wood", u=(0, lp.runout * .5), shiny=.5, two_sided=True)
    for s_ in (1, -1):
        pipe(kit, wb, [e[0], e[1] + s_ * yo, .034], [lay["pit"][0], e[1] + s_ * yo, .034], .008, C["sky"])
    xb, zt = r[0][0], lp.deck                                                           # Startturm
    scaffold(kit, wb, xb - .02, xb + lp.deck_len, -yo - .07, yo + .07, zt - .03, nx=2, bays=3)
    for y in (yo + .04, -yo - .04):
        pipe(kit, wb, [xb, y, zt + .17], [xb + lp.deck_len, y, zt + .17], .008, C["lemon"])
        for x in np.linspace(xb, xb + lp.deck_len, 3):
            pipe(kit, wb, [x, y, zt - .03], [x, y, zt + .17], .006)
        pipe(kit, wb, [xb + lp.deck_len + .02, y, GZ], [xb + lp.deck_len + .02, y, zt + .66], .012, C["black"])
    xs = xb + lp.deck_len + .02
    for s_, dx in ((1, -.014), (-1, .014)):
        tex.quad(wb, [xs + dx, s_ * .32, zt + .42], [0, -s_ * .64, 0], [0, 0, .213], "loop_banner", emission=.6)
    tex.quad(wb, [xb - .05, -yo - .10, zt + .38], [.62, 0, 0], [0, 0, .207], "loop_banner", emission=.6)


def rims_side(p, dy, e2): return p + np.sign(dy) * .012 * e2


def popcorn(kit, wb, tex, lay, rng):
    """Popcorngrube (nur Optik; die Bremswirkung rechnet loop_ride.popcorn)."""
    x0, x1 = lay["pit"]; yc = lay["exit"][1]; w = PIT_W; h = .26
    for y, s in ((yc - w - .03, -1), (yc + w + .03, 1)):
        kit.deco(wb, BOX, C["white"], size=[(x1 - x0) / 2 + .03, .012, h / 2], pos=[(x0 + x1) / 2, y, GZ + h / 2])
        tex.quad(wb, [x0 - .03 if s < 0 else x1 + .03, y + s * .013, GZ], [-s * (x1 - x0 + .06), 0, 0], [0, 0, h], "loop_popcorn", emission=.35)
        pipe(kit, wb, [x0 - .03, y, GZ + h], [x1 + .03, y, GZ + h], .012, C["lemon"])
    kit.deco(wb, BOX, C["white"], size=[.012, w + .04, h * .75], pos=[x1 + .03, yc, GZ + h * .75])
    tex.quad(wb, [x1 + .044, yc - w - .04, GZ], [0, 2 * w + .08, 0], [0, 0, 1.5 * h], "loop_popcorn", emission=.35); tex.quad(wb, [x1 + .016, yc + w + .04, GZ], [0, -2 * w - .08, 0], [0, 0, 1.5 * h], "loop_popcorn", emission=.35)
    cols = ((1, .95, .80, 1), (1, .90, .62, 1), (1, .82, .42, 1))

    def corn(p, s):
        for k in range(3):
            a = rng.uniform(0, 2 * math.pi); kit.deco(wb, ELL, cols[rng.integers(3) if k else 0], shiny=.05, emission=.02, size=(s * rng.uniform(.55, .9, 3)).tolist(), pos=(p + s * .55 * np.array([math.cos(a), math.sin(a), rng.uniform(-.3, .7)])).tolist())
    for z in (.10, .165):
        for x in np.arange(x0 + .05, x1 - .01, .062):
            for y in np.arange(-w + .02, w, .062):
                corn(np.array([x, yc + y, z - (.07 if x < x0 + .1 else 0)]) + rng.uniform(-.02, .02, 3), .036)
    for z, dx in ((.005, -.05), (.045, 0.), (.08, .04)):                                  # vorn schraeg auslaufen lassen
        for y in np.arange(-w + .02, w, .058):
            corn(np.array([x0 + dx, yc + y, z]) + rng.uniform(-.015, .015, 3), .036)
    for _ in range(70):                                                                 # danebengegangen
        a = rng.uniform(0, 2 * math.pi); corn(np.array([(x0 + x1) / 2 + rng.uniform(.55, 1.05) * math.cos(a) * 1.1, yc + rng.uniform(.6, 1.0) * math.sin(a) * .95, GZ + .012]), .017)


def ferris(kit, wb):
    """Riesenrad: das Rad ist ein Mocap-Koerper, die Gondeln bleiben waagerecht."""
    x, y, z = WHEEL
    for s in (-1, 1):
        for d in (-.62, .62):
            pipe(kit, wb, [x + d, y + s * .34, GZ], [x, y + s * .24, z], .022, C["white"])
        pipe(kit, wb, [x - .31, y + s * .29, z / 2], [x + .31, y + s * .29, z / 2], .012, C["white"])
    b = wb.add_body(name="ferris", pos=WHEEL.tolist(), mocap=True); kit.deco(b, CYL, C["lemon"], emission=.5, size=[.09, .25, 0], quat=arena.qmul([math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0], [1, 0, 0, 0]))
    N = 40
    P = lambda i, r, yy: [r * math.cos(2 * math.pi * i / N), yy, r * math.sin(2 * math.pi * i / N)]
    for yy in (-.20, .20):
        for i in range(N):
            pipe(kit, b, P(i, WR, yy), P(i + 1, WR, yy), .013, C["pink"]); pipe(kit, b, P(i, WR * .62, yy), P(i + 1, WR * .62, yy), .007, C["sky"])
            kit.deco(b, SPH, (WARM, C["pink"], C["sky"], C["mint"])[i % 4], emission=1., size=[.021, 0, 0], pos=P(i, WR, yy * 1.10))
        for i in range(0, N, N // NW):
            pipe(kit, b, [0, yy, 0], P(i, WR, yy), .009, C["white"])
            for r in (.3, .5, .7, .9):
                kit.deco(b, SPH, WARM, emission=1., size=[.014, 0, 0], pos=P(i, WR * r, yy * 1.07))
    cols = [C[c] for c in ("coral", "sky", "lemon", "mint", "orange", "violet", "pink", "white")]
    for i in range(NW):
        g = wb.add_body(name=f"gondola_{i}", pos=[x, y, z], mocap=True)
        pipe(kit, g, [0, -.20, 0], [0, .20, 0], .010); pipe(kit, g, [0, -.17, 0], [0, -.17, -.34], .006); pipe(kit, g, [0, .17, 0], [0, .17, -.34], .006)
        kit.deco(g, BOX, cols[i], size=[.15, .17, .012], pos=[0, 0, -.38])
        for sx in (-1, 1):
            kit.deco(g, BOX, cols[i], size=[.010, .17, .055], pos=[sx * .15, 0, -.33])
        for sy in (-1, 1):
            kit.deco(g, BOX, cols[i], size=[.15, .008, .055], pos=[0, sy * .17, -.33])
        kit.deco(g, ELL, cols[i], size=[.19, .20, .035], pos=[0, 0, .01])


class Ferris:
    """Dreht Rad, Gondeln und ihre Fahrgaeste."""

    def __init__(self, model, crowd):
        mid = lambda n: model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)]
        self.w, self.g = mid("ferris"), [mid(f"gondola_{i}") for i in range(NW)]
        ids = {mid(f"rider_{i}"): i for i in range(NW)}; self.r = {ids[f["mocap"]]: f for f in crowd.fans if f["mocap"] in ids}

    def apply(self, d, t, speed=.32):                                                  # vor CrowdAnimator.apply aufrufen
        a = speed * t; d.mocap_quat[self.w] = qy(-a)
        for i, g in enumerate(self.g):
            b = a + 2 * math.pi * i / NW; p = WHEEL + WR * np.array([math.cos(b), 0, math.sin(b)]); d.mocap_pos[g] = p
            if i in self.r:
                self.r[i]["base"] = p + [0, -.02, -.365 + arena_crowd.SIT_Z]


def tent(kit, tex, wb, x, y, r, h):
    """Zirkuszelt mit gestreifter Plane."""
    n, wall = 32, h * .42
    prof = [(r, 0), (r, wall), (r * 1.06, wall - .05), (r * 1.06, wall), (r * .62, wall + (h - wall) * .30), (r * .30, wall + (h - wall) * .62), (.03, h)]
    for a, b, rows in ((0, 2, (.0, 1.)), (3, 7, (0., .9))):
        q = prof[a:b]; v, uv = [], []
        for j, (rr, z) in enumerate(q):
            for i in range(n + 1):
                t = 2 * math.pi * i / n; v.append((x + rr * math.cos(t), y + rr * math.sin(t), GZ + z)); uv.append((2 * i / n, (j / (len(q) - 1)) * .9))
        tex.surface(wb, v, uv, oriented(v, grid_faces(len(q), n + 1), lambda c: c - np.array([x, y, .2])), "loop_tent", emission=.16, shiny=.05)
    for i in range(n):
        t = 2 * math.pi * i / n; kit.deco(wb, SPH, WARM, emission=1., size=[.022, 0, 0], pos=[x + r * 1.07 * math.cos(t), y + r * 1.07 * math.sin(t), GZ + wall - .02])
    pipe(kit, wb, [x, y, h - .05], [x, y, h + .30], .012); kit.deco(wb, BOX, C["pink"], emission=.4, size=[.13, .004, .055], pos=[x + .13, y, h + .23])


def fans(kit, spec, wb, lay, rng):
    sc, k = [C[c] for c in ("pink", "sky", "mint", "lemon", "peach", "violet")], 0
    for i in range(NW):
        arena_crowd.add_fan(spec, wb, f"rider_{i}", [*(WHEEL + WR * np.array([math.cos(2 * math.pi * i / NW), 0, math.sin(2 * math.pi * i / NW)]) + [0, 0, -.365])], -math.pi / 2, sc[i % 6])
    cx = lay["mid"][0]
    for x0, x1, y, n, tiers in ((-2.45, -.55, 1.10, 8, 2), (1.75, 3.65, 1.35, 8, 3)):
        for j in range(tiers):
            h = .10 + .12 * j; yy = y + .21 * j
            kit.deco(wb, BOX, (.16, .12, .28, 1), size=[(x1 - x0) / 2 + .1, .105, h / 2], pos=[(x0 + x1) / 2, yy, GZ + h / 2])
            kit.deco(wb, BOX, (C["pink"], C["sky"], C["lemon"])[j], emission=.6, size=[(x1 - x0) / 2 + .1, .002, .006], pos=[(x0 + x1) / 2, yy - .106, GZ + h - .008])
            for x in np.linspace(x0, x1, n - j % 2):
                xx = x + rng.uniform(-.03, .03); arena_crowd.add_fan(spec, wb, f"fan_{k}", [xx, yy, GZ + h], math.atan2(.1 - yy, cx - .5 * (cx - xx) - xx), sc[k % 6]); k += 1
    for x, y in ((-.75, -.95), (-1.05, -1.02), (2.2, -.75), (1.95, -.92)):
        arena_crowd.add_fan(spec, wb, f"fan_{k}", [x, y, GZ], math.atan2(.2 - y, cx - x), sc[k % 6]); k += 1


def add_fire(spec, wb, lay):
    for i, c in enumerate(FLAME):
        spec.add_material(name=f"flame_{i}", rgba=[*c[:3], c[3] * .8], emission=.8 if i < 5 else .1, specular=0., shininess=0.)
    for i in range(NF + NJ + NS):
        wb.add_geom(name=f"fire_{i}", type=ELL, size=[.001] * 3, pos=[0, 0, -1], material="flame_0", contype=0, conaffinity=0, group=1, density=0)
    m = lay["mid"]
    for nm, p in (("fire_l0", [m[0], m[1] - .55, m[2] + .25]), ("fire_l1", [m[0], m[1] + .1, .55])):
        lt = wb.add_light(name=nm, pos=list(map(float, p)), dir=[0, 0, -1], diffuse=[.62, .29, .09], specular=[.2, .1, .03], castshadow=False, cutoff=180., exponent=0., attenuation=[1., .45, 1.1])
        lt.type = mujoco.mjtLightType.mjLIGHT_POINT


class LoopFire:
    """Flammen auf der Aussenseite des Loopings plus vier Saeulen am Boden; innen bleibt es frei."""

    def __init__(self, model, lp, lay, seed=1):
        self.m, rng, self.n = model, np.random.default_rng(seed), NF + NJ + NS
        nid = lambda k, s: mujoco.mj_name2id(model, k, s)
        self.g0 = nid(mujoco.mjtObj.mjOBJ_GEOM, "fire_0"); self.mats = np.array([nid(mujoco.mjtObj.mjOBJ_MATERIAL, f"flame_{i}") for i in range(len(FLAME))])
        self.li = [nid(mujoco.mjtObj.mjOBJ_LIGHT, f"fire_l{i}") for i in (0, 1)]; self.l0 = model.light_diffuse[self.li].copy()
        P, N, T, self.e2 = rims(lp, 0, .035); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        ok = np.where((P[:, 2] > .20))[0]; s0, s1 = s[ok[0]], s[ok[-1]]; u = rng.uniform(s0, s1, self.n)
        I = lambda A: np.stack([np.interp(u, s, A[:, k]) for k in range(3)], 1); self.P, self.N = I(P), I(N); self.w = lp.half_w
        self.u, self.s0 = u, s0; self.span = s1 - s0
        self.phase, self.r = rng.uniform(0, 1, self.n), rng.uniform(0, 1, (self.n, 4)); self.kind = np.zeros(self.n, int); self.kind[NF:NF + NJ] = 1; self.kind[NF + NJ:] = 2
        e = lay["exit"]; self.J = np.array([[-.38, -.48], [-.38, .52], [e[0] + .30, e[1] - 1.0], [e[0] + .30, e[1] + .55]])

    def apply(self, t, jets=0., heat=1.):
        """jets 0..1 = Flammensaeulen, heat 0..1 = wie stark der Looping brennt."""
        r, kind = self.r, self.kind; life = np.choose(kind, [.36 + .24 * r[:, 1], .42 + .1 * r[:, 1], .7 + .6 * r[:, 1]]); c = t / life + self.phase
        cyc = np.floor(c); a = c - cyc; h = lambda k: np.modf(np.abs(np.sin(r[:, k] * 91.7 + cyc * (12.9 + k)) * 4375.5))[0]; r1, r2, r3 = h(0), h(2), h(3)
        side = np.where(r1 < .40, -1., np.where(r1 < .80, 1., (r1 - .9) * 10 * .8)); pos = self.P + (side * (self.w + .010))[:, None] * self.e2 - (.012 + .055 * a)[:, None] * self.N
        up = np.clip(-self.N[:, 2], -.2, 1)                                             # oben schlagen die Flammen hoch, unten nur zur Seite
        pos[:, 2] += a * (.05 + .13 * np.clip(up + .35, 0, 1) * (.5 + .7 * r3)) * heat; pos[:, 0] += .018 * np.sin(9 * t + 14 * self.u) * a; pos[:, 1] += (side * .02 + .014 * np.sin(8 * t + 11 * self.u)) * a
        spark = kind == 2; pos[spark] += np.stack([.3 * (r2 - .5), .3 * (r3 - .5), .5 * a], 1)[spark] * a[spark, None]
        j = kind == 1; q = self.J[(r1 * 4).astype(int) % 4]; sp = .11 * (.35 + a) * (1.25 - a)
        pos[j, 0] = (q[:, 0] + sp * (r2 - .5))[j]; pos[j, 1] = (q[:, 1] + sp * (r3 - .5))[j]; pos[j, 2] = (GZ + .05 + .75 * a * jets)[j]
        w = np.sin(np.pi * np.clip(a * .85 + .18, 0, 1)); b = np.choose(kind, [(.009 + .0085 * r2) * heat, .014 + .013 * r2, np.full(self.n, .0026) * heat]) * w
        size = np.stack([b, b, b * np.choose(kind, [2.4, 2.8, 1.])], 1); size[j] *= max(jets, 0.) ** .5; size = np.maximum(size, 1e-5)
        m, i = self.m, slice(self.g0, self.g0 + self.n); m.geom_pos[i], m.geom_size[i], m.geom_rbound[i] = pos, size, size.max(1)
        k = np.clip((a * len(FLAME)).astype(int), 0, len(FLAME) - 1); k[spark] = np.minimum(k[spark], 2); m.geom_matid[i] = self.mats[k]
        m.light_diffuse[self.li] = self.l0 * ((.85 + .10 * math.sin(23 * t) + .07 * math.sin(41.3 * t + 1)) * heat + .5 * jets)


def build_spec(lp=None, seed=5, crowd=True):
    lp = lp or L.Loop(); lay = layout(lp)
    arena.C.clear(); arena.C.update(arena.C_GALA); arena.C.update(STREET); arena._STYLE[0] = "gala"
    rng = np.random.default_rng(seed); spec = roller_spec(); kit, tex, wb = arena.Kit(spec, 1, 1), Tex(spec), spec.worldbody
    spec.add_texture(name="loop_dome", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.03, .03, .10], rgb2=[.10, .05, .20], width=512, height=3072)
    L.add_track(kit, wb, lp); L.harden(spec); arena_crowd.reset_registry(); dress_track(kit, tex, wb, lp, lay)
    cx = lay["mid"][0]; G = GZ + .0006
    kit.deco(wb, BOX, (.10, .05, .18, 1), size=[16, 16, .01], pos=[0, 0, GZ - .012]); tex.quad(wb, [cx - 5, -2.8, G], [10, 0, 0], [0, 6, 0], "loop_ground", emission=.12)
    n, r = 144, 14.; th = np.linspace(-math.pi / 2, 1.5 * math.pi, n); z0, z1 = -4.95, 17.05
    v = [(r * math.cos(t), r * math.sin(t), z) for z in (z0, z1) for t in th]; uv = [(.35 + (math.pi / 2 - t) / (2 * math.pi) + .06, 1 - j) for j in (0, 1) for t in th]
    tex.surface(wb, v, uv, oriented(v, grid_faces(2, n), lambda c: -c * [1, 1, 0]), "loop_sky", emission=1., shiny=0)
    popcorn(kit, wb, tex, lay, np.random.default_rng(8)); ferris(kit, wb); tent(kit, tex, wb, 4.0, 3.7, 1.25, 1.9); tent(kit, tex, wb, -4.6, 2.6, .8, 1.25)
    w, h, ys, zs = 2.3, .8625, 1.75, 1.18                                                # Leuchtschild hinter dem Looping
    kit.deco(wb, BOX, C["black"], size=[w / 2 + .02, .02, h / 2 + .02], pos=[cx, ys + .022, zs + h / 2]); tex.quad(wb, [cx - w / 2, ys, zs], [w, 0, 0], [0, 0, h], "loop_sign", emission=.5)
    for s in (-1, 1):
        pipe(kit, wb, [cx + s * w * .42, ys + .05, GZ], [cx + s * w * .42, ys + .05, zs + h + .05], .024, C["black"])
    M = [np.array(p) for p in ((-3.6, 1.7, 1.9), (cx - w * .42, ys, zs + h + .05), (cx + w * .42, ys, zs + h + .05), (4.4, 1.9, 1.8))]
    for p in (M[0], M[3]):
        pipe(kit, wb, [p[0], p[1], GZ], p, .016, C["black"])
    for a, b, sag, k in ((M[0], M[1], .22, 22), (M[2], M[3], .22, 24), (M[0], np.array([-3.9, -1.9, 1.9]), .2, 26)):
        string_lights(kit, wb, a, b, sag, k)
    pipe(kit, wb, [-3.9, -1.9, GZ], [-3.9, -1.9, 1.9], .016, C["black"])
    x1 = lay["pit"][1]; arena_crowd.jury(kit, spec, wb, C, center=(x1 + .55, lay["exit"][1] + .15), yaw=0.)
    if crowd:
        fans(kit, spec, wb, lay, rng)
    add_fire(spec, wb, lay)
    p = np.array([-1.5, -4.5, 5.]); d = np.array([.8, .2, 0]) - p; spot(wb, p, d / np.linalg.norm(d), [.30, .28, .46], 45, 1., shadow=True)
    p = np.array([3.5, 5., 4.]); d = np.array([.6, 0, .4]) - p; spot(wb, p, d / np.linalg.norm(d), [.26, .09, .26], 50, 1.)
    v = spec.visual
    v.headlight.ambient = [.20, .18, .27]; v.headlight.diffuse = [.11, .10, .12]; v.headlight.specular = [.03] * 3
    v.map.fogstart, v.map.fogend, v.map.znear = 30., 80., .004
    v.quality.shadowsize, v.quality.offsamples = 8192, 8; v.global_.offwidth, v.global_.offheight = 1920, 1080; v.quality.numslices, v.quality.numstacks = 14, 9
    spec.stat.extent = 3.; spec.stat.center = [cx, 0, .4]

    def cam(name, pos, target, fovy=45): wb.add_camera(name=name, pos=list(pos), quat=look_quat(pos, target), fovy=fovy)
    cam("wide", [cx, -4.3, 1.25], [cx, .5, .72], 50); cam("start", [-3.75, -.55, 1.75], [cx, .25, .55], 55); cam("front", [lay["exit"][0] + 1.6, -1.3, .75], [cx, .2, .5], 52)
    cam("pit", [x1 - .1, -1.45, .85], [x1 - .65, .5, .05], 48); cam("inside", [cx - .02, -1.45, .48], [cx, .3, .52], 48); cam("ferris", [-.6, -.6, .9], [WHEEL[0], WHEEL[1], 1.45], 55); cam("jury", [x1 - .35, -1.0, .62], [x1 + .5, .5, .16], 45)
    return spec, lp


def render(ren, d, cam, strength=.45):
    ren.update_scene(d, cam); return glow(ren.render(), strength, 190)


if __name__ == "__main__":
    from pathlib import Path
    from PIL import Image
    import loop_ride as R
    spec, lp = build_spec(); m = spec.compile(); d = mujoco.MjData(m); lay = layout(lp)
    R._W.update(lp=lp); q, u = R.S.stand_pose(); d.qpos[:len(q)] = q; d.qpos[0] = lp.ramp()[0][0] + .30; d.qpos[2] += lp.deck + .0205; mujoco.mj_forward(m, d)
    cr = CrowdAnimator(m); Ferris(m, cr).apply(d, 1.3); cr.apply(d, .4, .7, look_at=[0, 0, .6]); LoopFire(m, lp, lay).apply(2.3, 1.); mujoco.mj_forward(m, d)
    out = Path(__file__).resolve().parent / "renders" / "loop"; out.mkdir(parents=True, exist_ok=True); ren = mujoco.Renderer(m, 1080, 1920, max_geom=20000)
    for c in sys.argv[1:] or [m.camera(i).name for i in range(m.ncam)]:
        Image.fromarray(render(ren, d, c)).save(out / f"{c}.png"); print("saved", c, "geoms", ren.scene.ngeom)

"""Piraten-Zirkus "The Flying Quacks": Zelt ueber einer Lagune, zwei schwebende Schiffe, vier Schaukeln.

Aufhaengung der Schaukeln bei z = 0 (Fangkoerbe etwas tiefer), linkes Schiff um x = 0, rechtes um x = D, Wasser bei WZ.
Nur die Koerbe aus basket_check kollidieren, alles andere ist Kulisse.
    python circus_arena.py [Kamera ...]      # Bilder nach renders/circus/
"""
from __future__ import annotations

import math
import sys

import mujoco
import numpy as np

import arena
import arena_crowd
import basket_check as B
import circus_run as R
import circus_show as SH
from arena import BOX, CAP, CYL, ELL, SPH, look_quat, qy, qz
from ninja_arena import headband
from pool_arena import grid_faces, oriented, spot
from stunt_arena import C, STREET, CrowdAnimator, Tex, glow, pipe
from stunt_track import roller_spec

WZ, GY = SH.WZ, SH.GY
WOOD, DARK, GOLD, RED, ROPE, INK = (.40, .22, .11, 1), (.16, .08, .04, 1), (1., .72, .20, 1), (.72, .06, .12, 1), (.80, .66, .42, 1), (.04, .04, .06, 1)
LAMP, FOAM, BLUE, CREAM = (1., .68, .30, 1), (.16, .50, .95, 1), (.10, .32, .85, 1), (.95, .88, .75, 1)
QX = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0]
NC, ND, NR, KR, ST = 420, 320, 4, 44, 7                                                    # Konfetti, Tropfen, Ringe, Teile je Ring, Sterne


def hat(kit, b, s=1.):
    """Zweispitz fuer den Kopfkoerper (x = oben, y = quer, z = hinten)."""
    kit.deco(b, ELL, INK, size=[.010 * s, .060 * s, .034 * s], pos=[.044, 0, -.012]); kit.deco(b, ELL, INK, size=[.034 * s, .046 * s, .013 * s], pos=[.052, 0, -.020])
    for y in (-1, 1):
        kit.deco(b, SPH, GOLD, emission=.4, size=[.005 * s, 0, 0], pos=[.048, y * .058 * s, -.014])
    kit.deco(b, SPH, (.95, .95, .92, 1), emission=.3, size=[.008 * s, 0, 0], pos=[.064, 0, -.032])


def lamp(kit, body, p, r=.035):
    p = np.array(p, float); kit.deco(body, CYL, LAMP, emission=1., size=[r * .62, r, 0], pos=p.tolist())
    for s in (-1, 1):
        kit.deco(body, CYL, GOLD, size=[r * .85, r * .16, 0], pos=(p + [0, 0, s * r * 1.05]).tolist())
    for a in range(4):
        q = p + [r * .7 * math.cos(a * 1.571 + .4), r * .7 * math.sin(a * 1.571 + .4), 0]; kit.deco(body, CYL, INK, size=[r * .07, r, 0], pos=q.tolist())


def bulbs(kit, wb, a, b, sag, n, r=.022, cols=(LAMP,)):
    a, b = np.array(a, float), np.array(b, float); pt = lambda s: a + (b - a) * s - np.array([0, 0, 4 * sag * s * (1 - s)])
    for i in range(n):
        arena.cap(kit, wb, pt(i / n), pt((i + 1) / n), .004, INK)
        if i:
            kit.deco(wb, SPH, cols[i % len(cols)], emission=1., size=[r, 0, 0], pos=(pt(i / n) - [0, 0, r]).tolist())


def dress_lane(sp, lane):
    """Koerbe und Ente einer Bahn (Kind-Spec vor dem Einhaengen): Kollisionskoerper bleiben, sind aber unsichtbar."""
    kit = arena.Kit(sp, 1, 1); L = R.L
    for n, (hx, hy, h), f in (("A", B.A_IN, R.LIP), ("B", B.B_IN, B.B_IN[2])):
        b = sp.body("bar" + n)
        for g in list(b.geoms):
            g.group = 5
        t = .01 if n == "A" else .03
        for s in (-1, 1):                                                                    # Seile
            Y = s * (hy + t)
            for e in (-1, 1):
                arena.cap(kit, b, [0, Y, 0], [e * hx * .85, Y, -L + (h if e < 0 or n == "B" else f + .05)], .006, ROPE)
            kit.deco(b, SPH, GOLD, size=[.018, 0, 0], pos=[0, Y, 0])
        if n == "A":                                                                         # Schatzkiste
            col = (.62, .33, .13, 1); ez = -L - t
            kit.deco(b, BOX, col, size=[hx + 2 * t, hy + 2 * t, t], pos=[0, 0, ez]); kit.deco(b, BOX, col, size=[t, hy, f / 2], pos=[hx + t, 0, -L + f / 2]); kit.deco(b, BOX, col, size=[t, hy, h / 2], pos=[-hx - t, 0, -L + h / 2])
            for s in (-1, 1):
                kit.deco(b, BOX, col, size=[hx + 2 * t, t, h / 2], pos=[0, s * (hy + t), -L + h / 2])
                for x in (-hx, 0, hx):
                    kit.deco(b, BOX, GOLD, emission=.15, size=[.012, .002, h / 2 + .01], pos=[x, s * (hy + 2 * t + .002), -L + h / 2 - .005])
                kit.deco(b, BOX, GOLD, emission=.15, size=[hx + 2 * t + .002, t + .002, .006], pos=[0, s * (hy + t), -L + h])
            kit.deco(b, BOX, GOLD, emission=.15, size=[t + .002, hy, .006], pos=[-hx - t, 0, -L + h]); kit.deco(b, BOX, RED, emission=.2, size=[t + .001, hy, .008], pos=[hx + t, 0, -L + f - .008])
        else:                                                                                # Netzkorb mit Schaumboden
            kit.deco(b, BOX, FOAM, shiny=.05, emission=.15, size=[hx + .05, hy + .05, t], pos=[0, 0, -L - t])
            top = -L + h - .02
            for s in (-1, 1):
                arena.cap(kit, b, [-hx - t, s * (hy + t), top], [hx + t, s * (hy + t), top], .028, RED if lane == "a" else BLUE, emission=.15); arena.cap(kit, b, [s * (hx + t), -hy - t, top], [s * (hx + t), hy + t, top], .028, RED if lane == "a" else BLUE, emission=.15)
                for z in np.linspace(-L + .05, top - .06, 4):
                    arena.cap(kit, b, [-hx - .01, s * (hy + .01), z], [hx + .01, s * (hy + .01), z], .003, ROPE); arena.cap(kit, b, [s * (hx + .01), -hy, z], [s * (hx + .01), hy, z], .003, ROPE)
                for x in np.linspace(-hx, hx, 9):
                    arena.cap(kit, b, [x, s * (hy + .01), -L], [x, s * (hy + .01), top], .003, ROPE)
                for y in np.linspace(-hy, hy, 7):
                    arena.cap(kit, b, [s * (hx + .01), y, -L], [s * (hx + .01), y, top], .003, ROPE)
    headband(kit, sp, "F_jaw_soft", emission=.3, col=(.92, .06, .08, 1) if lane == "a" else (.05, .42, 1., 1))
    return sp


def ship(kit, tex, spec, wb, x0, dr, sails, name):
    """Schwebendes Schiff, Bug in Richtung dr; Aufhaengung der Schaukeln unter dem Vorschiff bei x0."""
    yc, S0, S1 = GY / 2, -2.75, .72; X = lambda s: x0 + dr * s
    deck = lambda s: .98 + .20 * (max(0, -s - 1.2) / 1.5) ** 1.6 * 1.4 + .16 * max(0, s) ** 2; keel = lambda s: .16 + (.72 * (max(0, s + .15) / .87) ** 2.4) + .20 * (max(0, -s - 1.6) / 1.15) ** 2
    wid = lambda s: .46 * min(1., max(.0, (S1 - s) / 1.0)) ** .55 * (1 - .22 * max(0, (-s - 1.4) / 1.35)); ns, nf = 40, 14; v, uv = [], []
    for i in range(ns + 1):
        s = S0 + (S1 - S0) * i / ns; w, d, k = max(.012, wid(s)), deck(s), min(keel(s), deck(s) - .05)
        for j in range(nf + 1):
            a = math.pi * j / nf; q = math.sin(a) ** .62; y = -w * math.copysign(abs(math.cos(a)) ** .55, math.cos(a)); v.append((X(s), yc + y, d + (k - d) * q)); u = i / ns; uv.append((u if dr > 0 else u, min(.99, .02 + .96 * q * (.5 if True else 1))))
    c0 = np.array([X(-1.1), yc, .75]); tex.surface(wb, v, uv, oriented(v, grid_faces(ns + 1, nf + 1), lambda c: c - np.array([c[0], yc, .80])), "circus_hull", emission=.22, two_sided=True)
    for i in range(24):                                                                      # Deck, Reling
        s, e = S0 + (S1 - .12 - S0) * i / 24, S0 + (S1 - .12 - S0) * (i + 1) / 24; m = (s + e) / 2; kit.deco(wb, BOX, WOOD, size=[(e - s) / 2 + .003, wid(m) * .97, .012], pos=[X(m), yc, deck(m) - .05])
        for y in (-1, 1):
            p, q = [X(s), yc + y * wid(s), deck(s)], [X(e), yc + y * wid(e), deck(e)]; arena.cap(kit, wb, p, q, .018, GOLD, emission=.2); up = np.array([0, 0, .12]); arena.cap(kit, wb, np.array(p) + up, np.array(q) + up, .011, DARK); arena.cap(kit, wb, p, np.array(p) + up, .008, GOLD)
    a = [X(S1 - .05), yc, deck(S1) - .02]; b = [X(S1 + .62), yc, deck(S1) + .34]; arena.cap(kit, wb, a, b, .024, DARK)                      # Bugspriet
    f = np.array([X(S1 + .10), yc, deck(S1) - .17]); Y = (1., .80, .12, 1)                    # goldene Ente als Galionsfigur
    kit.deco(wb, ELL, Y, shiny=.9, emission=.25, size=[.12, .075, .080], pos=f.tolist(), quat=qy(-dr * .5)); h = f + [dr * .12, 0, .10]; kit.deco(wb, SPH, Y, shiny=.9, emission=.25, size=[.062, 0, 0], pos=h.tolist()); kit.deco(wb, ELL, (1., .42, .08, 1), emission=.25, size=[.045, .030, .012], pos=(h + [dr * .070, 0, -.008]).tolist())
    for y in (-1, 1):
        kit.deco(wb, SPH, INK, size=[.011, 0, 0], pos=(h + [dr * .035, y * .046, .022]).tolist())
    sx = [S0 + .02, S0 + .75]; xm = X((sx[0] + sx[1]) / 2)                                  # Achterkastell
    z = deck(-2.4); kit.deco(wb, BOX, (.45, .10, .10, 1), size=[.36, .33, .20], pos=[xm, yc, z + .16]); kit.deco(wb, BOX, GOLD, emission=.2, size=[.38, .35, .014], pos=[xm, yc, z + .37])
    for k in range(3):
        kit.deco(wb, BOX, LAMP, emission=1., size=[.055, .003, .065], pos=[xm + (k - 1) * .22, yc - .332, z + .18]); kit.deco(wb, BOX, GOLD, size=[.066, .002, .076], pos=[xm + (k - 1) * .22, yc - .331, z + .18])
    lamp(kit, wb, [X(S0 + .02), yc - .30, z + .50], .055); lamp(kit, wb, [X(.42), yc - .30, deck(.4) + .20], .045)
    for k, (s, H, sw, sh, sail) in enumerate(((-1.62, 2.35, 1.12, 1.22, sails[0]), (-.42, 2.05, 1.0, 1.05, sails[1]))):       # Masten, Segel laengs zum Schiff
        zb = deck(s) - .05; arena.cap(kit, wb, [X(s), yc, zb], [X(s), yc, zb + H], .032, DARK); zt = zb + H - .30; zd = zt - sh; ys = yc - .06; n = 12; v, uv = [], []
        for zz, w in ((zt, sw * .5), (zd, sw * .56)):
            arena.cap(kit, wb, [X(s) - w, ys, zz], [X(s) + w, ys, zz], .019, WOOD)
        for i in range(n + 1):
            for j in range(n + 1):
                p, q = i / n, j / n; w = sw * (.5 + .06 * q); bul = .17 * math.sin(math.pi * p) * math.sin(math.pi * (.12 + .82 * q)); v.append((X(s) + (2 * p - 1) * w * .97, ys - .02 - bul, zt - sh * q + .03 * math.sin(math.pi * p) * (1 - q))); uv.append((p, q))
        tex.surface(wb, v, uv, oriented(v, grid_faces(n + 1, n + 1), lambda c: np.array([0, -1, 0])), sail, two_sided=True, emission=.42, shiny=.05)
        for e in (-1, 1):
            for y in (-1, 1):
                arena.cap(kit, wb, [X(s), yc, zb + H - .12], [X(s + .42 * e), yc + y * wid(s + .42 * e), deck(s)], .005, ROPE)
        kit.deco(wb, CYL, DARK, size=[.13, .05, 0], pos=[X(s), yc, zb + H - .12]); tex.quad(wb, [X(s) + .02, yc, zb + H + .02], [.34, 0, 0], [0, 0, .17], "circus_sail_a" if k == 0 else "circus_stripes", two_sided=True, emission=.3)
        arena.cap(kit, wb, [X(s), yc, zb + H], [X(s), yc, zb + H + .22], .010, DARK)
    for s in (-2.3, .10):                                                                    # Ketten zum Zeltdach
        for y in (-1, 1):
            p, q = np.array([X(s), yc + y * wid(s), deck(s)]), np.array([X(s) - dr * .1, yc + y * .5, 5.6]); arena.cap(kit, wb, p, q, .010, (.55, .55, .60, 1))
    for i, s in enumerate((-2.0, -1.1, -.75, .02)):                                          # Kanonen
        kit.deco(wb, CYL, INK, shiny=.9, size=[.036, .10, 0], pos=[X(s), yc - wid(s) - .03, .74], quat=QX); kit.deco(wb, CYL, GOLD, size=[.042, .012, 0], pos=[X(s), yc - wid(s) - .12, .74], quat=QX)


def rig(kit, wb, x0, dr, dz, ya, yb):
    """Gestell unter dem Bug: Querbalken fuer Wurfschaukel (Hoehe 0) und Fangschaukel (Hoehe dz), Anschlag."""
    for y, w, z, col in ((ya, B.A_IN[1] + .06, 0., RED), (yb, B.B_IN[1] + .09, dz, BLUE)):
        arena.cap(kit, wb, [x0, y - w, z], [x0, y + w, z], .022, GOLD, shiny=.9)
        for s in (-1, 1):
            for e in (-1, 1):
                arena.cap(kit, wb, [x0, y + s * w, z], [x0 + e * .16, y + s * min(w, .30), .34], .015, col, shiny=.7)


def add_pool(spec, wb):
    for n, q in (("drop", (.72, .90, 1., 1)), ("star", (1., .85, .15, 1))):
        spec.add_material(name=f"fx_{n}", rgba=list(q), emission=.7, specular=.3, shininess=.3)
    for i, q in enumerate((RED, GOLD, (.95, .95, .95, 1), (.1, .8, .95, 1), (1., .3, .6, 1))):
        spec.add_material(name=f"confetti_{i}", rgba=list(q), emission=.6, specular=0., shininess=0.)
    kw = dict(contype=0, conaffinity=0, group=1, density=0, pos=[0, 0, -9])
    for i in range(NC):
        wb.add_geom(name=f"confetti_{i}", type=BOX, size=[.024, .017, .0015], material=f"confetti_{i % 5}", **kw)
    for i in range(2 * (ND // 2) + NR * KR):
        wb.add_geom(name=f"fx_{i}", type=ELL, size=[.01] * 3, material="fx_drop", **kw)
    for i in range(6 * ST):
        wb.add_geom(name=f"star_{i}", type=BOX, size=[.013, .0045, .0045], material="fx_star", **kw)


class Effects:
    """Konfetti aus beiden Schiffen, zwei Platscher mit Ringen, Sterne ueber den Koepfen."""

    def __init__(self, m, D, seed=3):
        r = np.random.default_rng(seed); self.m, self.D = m, D; self.c, self.g, self.s = (m.geom(n).id for n in ("confetti_0", "fx_0", "star_0")); self.f = r.uniform(0, 1, (NC, 4)); self.side = np.where(np.arange(NC) % 2, 1., -1.); a, q = r.uniform(0, 2 * np.pi, ND), r.uniform(0, 1, ND)
        self.v = np.stack([np.cos(a) * (.3 + 1.3 * q), np.sin(a) * (.3 + 1.3 * q) - .2, 4.0 - 2.5 * q + r.uniform(-.5, .5, ND)], 1); self.r = r.uniform(.005, .015, ND); self.d = r.uniform(0, .08, ND)
        for g, n in ((self.c, NC), (self.g, ND + NR * KR), (self.s, 6 * ST)):
            m.geom_sameframe[g:g + n] = 0

    def confetti(self, s):
        m, k, f = self.m, slice(self.c, self.c + NC), self.f
        if s < 0:
            m.geom_pos[k] = [0, 0, -9]; return
        e = .42 * (1 - math.exp(-s / .42)); v = np.stack([-self.side * (1.2 + 3.6 * f[:, 0]), (f[:, 1] - .62) * 3.0, .8 + 4.2 * f[:, 2]], 1); P = np.stack([np.where(self.side > 0, self.D - .75, .75), np.full(NC, GY / 2), np.full(NC, 1.15)], 1) + v * e
        P[:, 2] -= .62 * max(0, s - .2) * (1 + .6 * f[:, 3]); P[:, 0] += .06 * np.sin(4 * s + 6 * f[:, 3]); P[:, 2] = np.maximum(P[:, 2], WZ + .004); a, b = 5 * s * (1 + f[:, 0]) + 6 * f[:, 1], 6 * f[:, 2]; m.geom_pos[k] = P; m.geom_quat[k] = np.stack([np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), 0 * a], 1)

    def water(self, items):
        """items: je Ente (Sekunden seit dem Platscher, Ort)."""
        m = self.m; h = ND // 2; a = np.linspace(0, 2 * np.pi, KR, endpoint=False)
        for i, (since, p) in enumerate(items):
            k = slice(self.g + i * h, self.g + (i + 1) * h); s = np.maximum(since - self.d[i * h:(i + 1) * h], 0)[:, None]; P = np.array([p[0], p[1], WZ]) + self.v[i * h:(i + 1) * h] * s - np.array([0, 0, 4.905]) * s * s; m.geom_pos[k] = np.where(((s[:, 0] > 0) & (P[:, 2] > WZ - .01))[:, None], P, [0, 0, -9]); m.geom_size[k] = self.r[i * h:(i + 1) * h, None] * np.array([1, 1, 1.5])
            for j in range(NR // 2):
                u = since - .05 - .28 * j; q = slice(self.g + ND + (2 * i + j) * KR, self.g + ND + (2 * i + j + 1) * KR); f = max(0., 1 - u / 1.8); r = .08 + .85 * u
                if u <= 0 or f <= 0:
                    m.geom_pos[q] = [0, 0, -9]; continue
                m.geom_pos[q] = np.stack([p[0] + r * np.cos(a), p[1] + r * np.sin(a), 0 * a + WZ + .002], 1); m.geom_quat[q] = np.stack([np.cos(a / 2), 0 * a, 0 * a, np.sin(a / 2)], 1); m.geom_size[q] = np.stack([0 * a + .014 * f, 0 * a + r * 2 * np.pi / KR * .52, 0 * a + .004], 1)

    def stars(self, w, heads, clock):
        m = self.m
        for i in range(2 * ST):
            b = 2 * np.pi * i / ST + 3.4 * clock; c = heads[i // ST] + np.array([.12 * math.cos(b), .12 * math.sin(b), .13 + .012 * math.sin(5 * clock + i)])
            for j in range(3):
                g = self.s + 3 * i + j; h = math.pi / 3 * j / 2 + math.pi / 4; q = np.zeros(4); mujoco.mju_mulQuat(q, np.array([math.cos(clock), 0, 0, math.sin(clock)]), np.array([math.cos(h / .75), 0, math.sin(h / .75), 0])); m.geom_pos[g] = c if w > 0 else [0, 0, -9]; m.geom_quat[g] = q; m.geom_size[g] = np.array([.012, .0035, .0035]) * max(w, .01)


def tentacle(kit, wb, x, y, h, lean, curl, r0=.12):
    """Krakenarm aus dem Wasser mit Saugnaepfen."""
    p = np.array([x, y, WZ - .1]); a = 0.; n = 26
    for i in range(n):
        s = i / n; r = r0 * (1 - .86 * s); a = lean * s + curl * s ** 3; q = p + h / n * np.array([math.sin(a), 0, math.cos(a)]); arena.cap(kit, wb, p, q, r, (.44, .13, .50, 1), shiny=.7, emission=.10); o = np.array([math.cos(a), 0, -math.sin(a)]) * math.copysign(1, curl)
        if i % 2 == 0:
            for e in (-1, 1):
                kit.deco(wb, SPH, (1., .55, .72, 1), emission=.35, size=[r * .30, 0, 0], pos=(q + .80 * r * o + [0, -.50 * r + e * r * .30, 0]).tolist())
        p = q


def stand(spec, kit, wb, x0, x1, y0, n, tiers, rng, tag):
    cols = [RED, GOLD, (.95, .94, .92, 1), BLUE, (.1, .6, .45, 1)]; k = 0; zb = WZ + .16
    kit.deco(wb, BOX, DARK, size=[(x1 - x0) / 2 + .2, .55, .05], pos=[(x0 + x1) / 2, y0 + .32, zb - .04])
    for x in np.linspace(x0 - .1, x1 + .1, 7):
        kit.deco(wb, CYL, (.55, .30, .14, 1), size=[.11, .10, 0], pos=[x, y0 - .16, WZ + .04], quat=qy(math.pi / 2)); kit.deco(wb, CYL, GOLD, size=[.112, .012, 0], pos=[x, y0 - .16, WZ + .04], quat=qy(math.pi / 2))
    for j in range(tiers):
        h = .10 + .17 * j; y = y0 + .24 * j; kit.deco(wb, BOX, RED if j % 2 == 0 else CREAM, size=[(x1 - x0) / 2 + .12, .12, h / 2], pos=[(x0 + x1) / 2, y, zb + h / 2]); kit.deco(wb, BOX, GOLD, emission=.4, size=[(x1 - x0) / 2 + .12, .003, .007], pos=[(x0 + x1) / 2, y - .121, zb + h - .01])
        for x in np.linspace(x0, x1, n - j % 2):
            nm = f"fan_{tag}_{k}"; arena_crowd.add_fan(spec, wb, nm, [x + rng.uniform(-.03, .03), y, zb + h], -math.pi / 2 + rng.uniform(-.35, .35) + .25 * (x0 + x1 - 3.5) / 5, cols[k % 5]); k += 1
            if rng.uniform() < .62:
                hat(kit, spec.body(f"{nm}/jaw_soft"))


def build_spec(h, mode="duo", seed=5, crowd=True):
    """h: Werte aus circus_run.split; mode wie in circus_show (outtake: eine Bahn, keine Fangkoerbe)."""
    arena.C.clear(); arena.C.update(arena.C_GALA); arena.C.update(STREET); arena._STYLE[0] = "gala"; D, dz = h["D"], h["dz"]; out = mode == "outtake"; gy = 0. if out else GY
    rng = np.random.default_rng(seed); spec = roller_spec(); kit, tex, wb = arena.Kit(spec, 1, 1), Tex(spec), spec.worldbody; arena_crowd.reset_registry(); hat(kit, spec.body("jaw_soft"), 1.1)      # die Ente des Grundmodells ist der Kapitaen
    spec.add_texture(name="circus_dome", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.10, .02, .05], rgb2=[.05, .01, .04], width=512, height=3072)
    cx, cy, r = D / 2, .6, 8.6; n = 96; th = np.linspace(0, 2 * math.pi, n + 1)
    for prof, u in ((((r, WZ - .3), (r, 3.7)), 10), (((r * 1.0, 3.7), (r * .72, 4.5), (r * .40, 5.5), (.05, 6.9)), 10)):                    # Zeltwand und Dach
        v = [(cx + q * math.cos(t), cy + q * math.sin(t), z) for q, z in prof for t in th]; k = len(prof); uv = [(u * t / (2 * math.pi), (1 - i / (k - 1)) if u and k == 2 else .06 + .9 * i / (k - 1)) for i in range(k) for t in th]
        tex.surface(wb, v, uv, oriented(v, grid_faces(k, n + 1), lambda c: np.array([cx, cy, 1.5]) - c), "circus_stripes", emission=.13, shiny=.02)
    tex.quad(wb, [cx - 4.6, 7.55, WZ - .15], [9.2, 0, 0], [0, 0, 5.29], "circus_moon", emission=6., shiny=0)
    for t in np.linspace(0, 2 * math.pi, 60, endpoint=False):                                  # Lichterkranz und Lichterketten zum Mast
        kit.deco(wb, SPH, LAMP, emission=1., size=[.05, 0, 0], pos=[cx + (r - .1) * math.cos(t), cy + (r - .1) * math.sin(t), 3.72])
    for t in np.linspace(0, 2 * math.pi, 14, endpoint=False):
        bulbs(kit, wb, [cx + (r - .2) * math.cos(t), cy + (r - .2) * math.sin(t), 3.75], [cx, cy, 6.1], .45, 22, .030, (LAMP, (1., .85, .55, 1)))
    wb.add_geom(name="water", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[12, 12, .1], pos=[cx, 0, WZ], contype=0, conaffinity=0, group=1, material=kit.mat((.02, .20, .27, 1), .9, .5, .38, .10))
    ship(kit, tex, spec, wb, 0., 1, ("circus_sail_a", "circus_sail_b"), "left"); ship(kit, tex, spec, wb, D, -1, ("circus_sail_d", "circus_sail_c"), "right")
    if out:
        for x, dr in ((0., 1), (D, -1)):
            arena.cap(kit, wb, [x, -.2, 0], [x, .2, 0], .022, GOLD)
            for s in (-1, 1):
                for e in (-1, 1):
                    arena.cap(kit, wb, [x, s * .18, 0], [x + e * .16, s * .18, .34], .015, RED)
    else:
        rig(kit, wb, 0., 1, dz, 0., GY); rig(kit, wb, D, -1, dz, GY, 0.)
    w, hh, zs, ys = 2.0, .703, 1.08, 1.45                                                    # Leuchtschild zwischen den Schiffen
    if out:
        w, hh, zs = 1.7, .465, 1.2
    kit.deco(wb, BOX, DARK, size=[w / 2 + .04, .03, hh / 2 + .04], pos=[cx, ys + .034, zs + hh / 2]); tex.quad(wb, [cx - w / 2, ys, zs], [w, 0, 0], [0, 0, hh], "circus_rehearsal" if out else "circus_sign", emission=.45 if out else .75)
    for e in (-1, 1):
        arena.cap(kit, wb, [cx + e * w * .4, ys + .03, zs + hh], [cx + e * w * .4, ys + .03, 5.6], .008, ROPE)
        for k in range(9):
            for z in (zs - .05, zs + hh + .05):
                if e > 0:
                    kit.deco(wb, SPH, LAMP, emission=1., size=[.020, 0, 0], pos=[cx - w / 2 + w * k / 8, ys - .01, z])
    for x, y, hgt, le, cu in ((-1.9, 1.7, 1.55, .35, 3.6), (D + 1.95, 1.75, 1.7, -.4, -3.8), (cx + .1, 3.0, 1.25, -.5, 4.6)):
        tentacle(kit, wb, x, y, hgt, le, cu)
    for x, y, s in ((-2.6, 3.7, 1), (D + 2.7, 3.8, -1)):                                      # Goldhaufen auf Felsen
        kit.deco(wb, ELL, (.20, .20, .26, 1), size=[.62, .5, .30], pos=[x, y, WZ]); kit.deco(wb, ELL, GOLD, shiny=1., emission=.25, size=[.36, .3, .22], pos=[x, y - .05, WZ + .24])
        for _ in range(70):
            a, q = rng.uniform(0, 6.28), rng.uniform(0, 1) ** .5; kit.deco(wb, CYL, GOLD, shiny=1., emission=.35, size=[.030, .005, 0], pos=[x + .40 * q * math.cos(a), y - .05 + .32 * q * math.sin(a), WZ + .27 + .21 * math.sqrt(max(0, 1 - q * q))], quat=[.9, *rng.uniform(-.4, .4, 3)])
    for _ in range(26):                                                                       # schwimmende Fass-Laternen
        x, y = rng.uniform(-3.6, D + 3.6), rng.uniform(-2.4, 5.5)
        if abs(y - .25) > .9:
            kit.deco(wb, BOX, WOOD, size=[.08, .08, .012], pos=[x, y, WZ + .012]); lamp(kit, wb, [x, y, WZ + .085], .055)
    arena_crowd.jury(kit, spec, wb, C, center=(cx, 1.75), yaw=math.pi / 2); J = spec.body("jury"); J.pos = [cx, 1.75, WZ + .20]; kit.deco(wb, BOX, WOOD, size=[.72, .34, .05], pos=[cx, 1.75, WZ + .15])
    for x in np.linspace(-.6, .6, 6):
        kit.deco(wb, CYL, (.55, .30, .14, 1), size=[.10, .32, 0], pos=[cx + x, 1.75, WZ + .04], quat=QX)
    if crowd:
        stand(spec, kit, wb, -1.75, .80, 2.55, 11, 4, rng, "l"); stand(spec, kit, wb, D - .80, D + 1.75, 2.55, 11, 4, rng, "r")
        for x, dr, t in ((0., 1, "sl"), (D, -1, "sr")):                                       # Mannschaft an Deck
            for i, s in enumerate((-2.38, -1.95, -1.05, -.75, .10)):
                nm = f"crew_{t}_{i}"; z = 1.02 if i else 1.42; arena_crowd.add_fan(spec, wb, nm, [x + dr * s, GY / 2 - .16, z], -math.pi / 2 + .5 * dr, (RED, GOLD, BLUE)[i % 3]); hat(kit, spec.body(f"{nm}/jaw_soft"))
    add_pool(spec, wb)
    for k, (x, y, q) in dict(a=(0., 0., [1, 0, 0, 0]), b=(D, gy, [0, 0, 0, 1])).items():       # die beiden Bahnen mit Physik-Koerpern
        s = dress_lane(B.build(R.LIP), k); [s.delete(l) for l in list(s.lights) if l.parent.name == "world"]
        spec.attach(s, prefix=k + "_", frame=wb.add_frame(pos=[x, y, 0], quat=q))
    p = np.array([cx, -5.2, 4.2]); q = np.array([cx, .2, -.7]) - p; spot(wb, p, q / np.linalg.norm(q), [.62, .56, .50], 60, 1., shadow=True)
    for x, tx, col in ((-2.8, 2.2, [.40, .16, .30]), (D + 2.8, D - 2.2, [.14, .26, .44])):
        p = np.array([x, 4.6, 3.2]); q = np.array([tx, 0, -.8]) - p; spot(wb, p, q / np.linalg.norm(q), col, 60, 1.)
    v = spec.visual; v.headlight.ambient = [.30, .28, .32]; v.headlight.diffuse = [.20, .19, .19]; v.headlight.specular = [.03] * 3; v.map.fogstart, v.map.fogend, v.map.znear = 30., 80., .004; v.quality.shadowsize, v.quality.offsamples = 8192, 8; v.global_.offwidth, v.global_.offheight = 1920, 1080; v.quality.numslices, v.quality.numstacks = 16, 10
    spec.stat.extent = 5.; spec.stat.center = [cx, 0, -.6]

    def cam(name, pos, target, fovy=45): wb.add_camera(name=name, pos=list(pos), quat=look_quat(pos, target), fovy=fovy)
    cam("wide", [cx, -7.4, .55], [cx, .3, .42], 50); cam("hero", [cx, -3.6, -.9], [cx, .4, -.55], 50); cam("left", [-2.0, -3.2, -.2], [.4, .3, .4], 55); cam("low", [cx + 1.0, -3.4, WZ + .35], [cx - .3, .6, .3], 58); cam("jury", [cx, -.4, WZ + .75], [cx, 1.9, WZ + .45], 45); cam("top", [cx + .8, -1.2, 2.4], [cx, .3, -1.], 60)
    return spec


def finish(m, h, mode):
    """Nach dem Kompilieren: Aufhaengung der Fangkoerbe wie in der Simulation."""
    for i in range(m.nmat):
        if m.mat(i).name.endswith("circus_moon"):                                              # leuchtet selbst, nimmt kaum Schatten an
            m.mat_rgba[i] = [.13, .13, .13, 1]
    gy = 0. if mode == "outtake" else GY; far = 60. if mode == "outtake" else 0.; m.body_pos[m.body("a_barB").id] = [h["D"], far, h["dz"]]; m.body_pos[m.body("b_barB").id] = [0, gy + far, h["dz"]]


def captain(m, d, h):
    """Kapitaen steht am Bug des linken Schiffs."""
    from stunt_track import stand_pose
    q, u = stand_pose(); a = m.joint("trunk_base_freejoint").qposadr[0]; d.qpos[a:a + len(q)] = q; d.qpos[a:a + 3] = [.30, GY / 2, .96 + q[2]]; d.qpos[a + 3:a + 7] = qz(-.6)


WIDTH = {mujoco.mjtJoint.mjJNT_FREE: 7, mujoco.mjtJoint.mjJNT_BALL: 4}


def mapping(m, sim):
    """[(Adresse in der Arena, Adresse in der Simulation, Breite)] ueber die Gelenknamen."""
    return [(int(m.joint(sim.joint(i).name).qposadr[0]), int(sim.jnt_qposadr[i]), WIDTH.get(sim.jnt_type[i], 1)) for i in range(sim.njnt)]


def render(ren, d, cam, strength=.40):
    ren.update_scene(d, cam, scene_option=OPT); return glow(ren.render(), strength, 190)


OPT = mujoco.MjvOption(); OPT.geomgroup[:] = [1, 1, 1, 0, 0, 0]


if __name__ == "__main__":
    from pathlib import Path
    from PIL import Image
    mode = "outtake" if "outtake" in sys.argv else "duo"; Q, ev, sim = SH.play(mode); spec = build_spec(ev["h"], mode); m = spec.compile(); finish(m, ev["h"], mode); d = mujoco.MjData(m); I = mapping(m, sim); q = Q[int((ev["cross"] - .10) / R.DT)]
    CrowdAnimator(m).apply(d, .4, .7, look_at=[ev["h"]["D"] / 2, 0, 0]); captain(m, d, ev["h"])
    for i, j, w in I:
        d.qpos[i:i + w] = q[j:j + w]
    if mode == "duo":
        Effects(m, ev["h"]["D"]).confetti(.9)
    mujoco.mj_forward(m, d); out = Path(__file__).resolve().parent / "renders" / "circus"; out.mkdir(parents=True, exist_ok=True); ren = mujoco.Renderer(m, 1080, 1920, max_geom=40000)
    for k in [a for a in sys.argv[1:] if a not in ("outtake", "duo")] or [m.camera(i).name for i in range(m.ncam)]:
        Image.fromarray(render(ren, d, k)).save(out / f"{k}.png"); print("saved", k, "geoms", ren.scene.ngeom)

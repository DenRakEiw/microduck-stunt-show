"""Leerer Nierenpool fuer die Rollschuh-Ente: Form und Kollision.

Beckenrand bei z = 0, Boden bei z = -depth. Die Fahrlinie ist y = 0: links vom
als Rampe verlaengerten Sprungbrett hinein, rechts senkrecht wieder hinaus. An beiden
Enden steht der Rand dort rechtwinklig zur Fahrlinie.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import arena
from stunt_track import add_surface


@dataclass
class Pool:
    a: float = 1.70            # halbe Laenge
    b: float = 1.70            # Formwerte der Niere (y = b sin t -+ k sin^2 t)
    k: float = 1.10
    k2: float = 0.55
    depth: float = 0.55
    trans: float = 0.55        # waagrechte Laenge der Rundung (Viertelellipse)
    n_s: int = 112             # Kacheln am Umfang
    n_a: int = 20              # Kacheln in der Rundung
    board_z: float = 0.60      # Brettoberkante ueber dem Beckenrand
    board_r: float = 0.50      # Kuppe: bei 45 Grad bleibt die Ente bis v0 ~ 0.75 m/s auf der Bahn
    board_deg: float = 45.0
    board_dip: float = 0.65    # Rundung unten in den Beckenboden
    board_flat: float = 0.62
    board_hw: float = 0.13

    def __post_init__(self):
        t = np.linspace(0, 2 * math.pi, 8001)
        s = np.sin(t)
        P = np.stack([self.a * np.cos(t), np.where(s > 0, self.b * s - self.k * s * s, self.b * s + self.k2 * s * s)], 1)
        c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        self.perimeter = float(c[-1])
        u = np.arange(self.n_s) / self.n_s * c[-1]
        self.rim = np.stack([np.interp(u, c, P[:, i]) for i in (0, 1)], 1)           # gegen den Uhrzeigersinn
        d = np.roll(self.rim, -1, 0) - np.roll(self.rim, 1, 0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.normal = np.stack([-d[:, 1], d[:, 0]], 1)                                # nach innen
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        turn = np.angle(np.exp(1j * (np.roll(th, -1) - np.roll(th, 1))))
        kap = turn / (2 * c[-1] / self.n_s)
        w = np.where(kap > 1e-6, np.minimum(self.trans, 0.72 / np.maximum(kap, 1e-6)), self.trans)
        w = np.min([np.roll(w, i) for i in range(-3, 4)], axis=0)                     # enge Ecken: steilere Wand
        for _ in range(8):
            w = (np.roll(w, 1) + 2 * w + np.roll(w, -1)) / 4
        self.w = w

    def ring(self, a):
        """Punkte der Wand beim Winkel a (0 = Rand, senkrecht; pi/2 = Boden)."""
        xy = self.rim + self.normal * (self.w * (1 - math.cos(a)))[:, None]
        return np.column_stack([xy, np.full(self.n_s, -self.depth * math.sin(a))])

    def rings(self):
        return np.array([self.ring(a) for a in np.linspace(0, math.pi / 2, self.n_a + 1)])

    def inside(self, xy, margin=0.0):
        """Liegt der Punkt im Becken (margin > 0: auch knapp ausserhalb)?"""
        p, q = self.rim, np.roll(self.rim, -1, 0)
        x, y = xy
        cr = (p[:, 1] > y) != (q[:, 1] > y)
        xs = p[:, 0] + (y - p[:, 1]) * (q[:, 0] - p[:, 0]) / np.where(q[:, 1] == p[:, 1], 1e-9, q[:, 1] - p[:, 1])
        return bool((cr & (x < xs)).sum() % 2) or float(np.linalg.norm(p - [x, y], axis=1).min()) < margin

    def board_profile(self):
        """(x, z) des Bretts: gerade, Kuppe, 45-Grad-Gefaelle ueber den Rand, Rundung auf den Beckenboden.

        Biegt man das Brett steiler, verliert die Ente den Kontakt und schlaegt fast
        senkrecht auf dem Boden auf (pool_check.py): Der ganze Schwung ist weg."""
        A, r, r2 = math.radians(self.board_deg), self.board_r, self.board_dip
        z1 = self.board_z - r * (1 - math.cos(A))
        x1 = -self.a - (z1 - 0.03) / math.tan(A)               # 3 cm Luft ueber dem Randstein
        xa = x1 - r * math.sin(A)
        t = np.linspace(0, A, 19)
        top = np.stack([xa + r * np.sin(t), self.board_z - r * (1 - np.cos(t))], 1)
        z0 = -self.depth + 0.002
        z2 = z0 + r2 * (1 - math.cos(A))
        x2 = x1 + (z1 - z2) / math.tan(A)
        dip = np.stack([x2 + r2 * (math.sin(A) - np.sin(t[::-1])), z0 + r2 * (1 - np.cos(t[::-1]))], 1)
        return np.vstack([[xa - self.board_flat, self.board_z], top, dip])


def _quad_box(kit, wb, p00, p10, p11, p01, toward, name, rgba, thick=0.03):
    """Kiste unter einem (fast ebenen) Viereck; Oberseite zeigt nach 'toward'."""
    c = (p00 + p10 + p11 + p01) / 4
    x = (p10 + p11 - p00 - p01) / 2
    y = (p01 + p11 - p00 - p10) / 2
    lx = max(np.linalg.norm(p10 - p00), np.linalg.norm(p11 - p01))
    ly = np.linalg.norm(y)
    x = x / np.linalg.norm(x)
    y = y - x * (x @ y); y /= np.linalg.norm(y)
    z = np.cross(x, y)
    if z @ (toward - c) < 0:
        x, z = -x, -z
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).flatten())
    kit.solid(wb, arena.BOX, rgba, name=name, size=[lx / 2 + 0.0005, ly / 2 + 0.0005, thick / 2],
              pos=(c - z * thick / 2).tolist(), quat=q.tolist())


def add_pool(kit, wb, pool: Pool, rgba=(0.55, 0.75, 0.78, 1), extent=(4.4, 3.4)):
    """Kollision: Wandkacheln, Boden, Beckenumrandung und Terrasse (Oberkante z = 0)."""
    import mujoco
    R = pool.rings()
    n = pool.n_s
    for j in range(pool.n_a):
        for i in range(n):
            i2 = (i + 1) % n
            c = (R[j, i] + R[j + 1, i2]) / 2
            m = pool.normal[i]
            _quad_box(kit, wb, R[j, i], R[j, i2], R[j + 1, i2], R[j + 1, i], c + [m[0], m[1], 1.0], f"pool_{j}_{i}", rgba)
    wb.add_geom(name="pool_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, -pool.depth],
                contype=1, conaffinity=1, group=0, material=kit.mat(rgba))
    out = 0.26                                    # Randplatten ausserhalb des Beckens
    for i in range(n):
        p, q = pool.rim[i], pool.rim[(i + 1) % n]
        nn = -(pool.normal[i] + pool.normal[(i + 1) % n]); nn /= np.linalg.norm(nn)
        c, L = (p + q) / 2, np.linalg.norm(q - p)
        kit.solid(wb, arena.BOX, rgba, name=f"rim_{i}", size=[out / 2, L / 2 + 0.012, 0.02],
                  pos=[*(c + nn * (out / 2 + 0.003)), -0.02], quat=arena.qz(math.atan2(nn[1], nn[0])))
    s, k = 0.11, 0                                 # Rest der Terrasse in Streifen
    for y in np.arange(-extent[1], extent[1], s) + s / 2:
        xs = np.arange(-extent[0], extent[0], s) + s / 2
        free = [not pool.inside((x, y), 0.10) for x in xs]
        i = 0
        while i < len(xs):
            if free[i]:
                j = i
                while j + 1 < len(xs) and free[j + 1]:
                    j += 1
                kit.solid(wb, arena.BOX, rgba, name=f"deck_{k}", size=[(xs[j] - xs[i] + s) / 2, s / 2, 0.02],
                          pos=[(xs[i] + xs[j]) / 2, y, -0.02])
                k += 1; i = j
            i += 1


def add_board(kit, wb, pool: Pool, rgba=(0.85, 0.85, 0.82, 1)):
    add_surface(kit, wb, pool.board_profile(), pool.board_hw, rgba, "board", thick=0.014, walls=False)


HARD = [0.004, 1.0]


def harden(spec):
    """Beton statt Schaumstoff: Mit der weichen Standardeinstellung sinken die Raeder in
    der Kurve (rund 5 g) fast einen Zentimeter ein und der Schwung ist weg."""
    for g in spec.geoms:
        if g.name.startswith(("pool_", "board_", "kicker_", "runin_", "rim_", "deck_")):
            g.solref = HARD; g.solmix = 100.0


# Rampe und Stange zum Ueben des Grinds: zwischen die Raeder passen 35 mm,
# unter dem Rahmen sind 16.9 mm Luft (grind_check.py) -> Stange 16 mm.
RAIL_R = 0.008
RAIL_Y = 1.12
RAIL_DY = 0.026                                 # Stange seitlich zur Rampe versetzt: dort fliegt der Schwerpunkt entlang
LIP_X, LIP_Z, KICK_DEG = -1.15, 0.16, 40.0      # Absprungkante
KICK_LEN = 0.10                                 # gerades Endstueck (> Radstand 65 mm), sonst dreht die Biegung einen Rueckwaertssalto an
RAIL_X = (-0.72, 0.50)
RAIL_Z = 0.247                                  # Oberkante; Raeder haengen 17 mm tiefer
RUN_Z = 0.75                                    # Starthoehe der Anlauframpe (grind_run.py)
RAIL_HW = 0.16


def kicker_profile():
    A = math.radians(KICK_DEG)
    r = (LIP_Z - KICK_LEN * math.sin(A)) / (1 - math.cos(A))
    t = np.linspace(0, A, 16)
    x, z = np.append(r * np.sin(t), r * math.sin(A) + KICK_LEN * math.cos(A)), np.append(r * (1 - np.cos(t)), LIP_Z)
    return np.stack([x - x[-1] + LIP_X, z + 0.001], 1)


def runin_profile(z=None, flat=0.12, deck=0.42, deg=45.0, r=0.50, dip=0.65):
    """Anlauf: Startdeck, Kuppe, 45-Grad-Gefaelle, Rundung, kurzes Flachstueck bis zum Kicker."""
    z = RUN_Z if z is None else z
    A, xe = math.radians(deg), kicker_profile()[0][0]
    t = np.linspace(0, A, 19)
    lo = np.stack([xe - flat - dip * np.sin(t[::-1]), 0.001 + dip * (1 - np.cos(t[::-1]))], 1)
    z1 = z - r * (1 - math.cos(A))
    x1 = lo[0][0] - (z1 - lo[0][1]) / math.tan(A)
    if z1 < lo[0][1]:
        raise ValueError("Anlauf zu niedrig fuer diese Radien")
    up = np.stack([x1 - r * math.sin(A) + r * np.sin(t), z - r * (1 - np.cos(t))], 1)
    return np.vstack([[up[0][0] - deck, z], up, lo, [xe, 0.001]])


def add_rail(kit, wb, rgba=(0.8, 0.8, 0.85, 1), run_z=None):
    import mujoco
    b = wb.add_body(name="grind", pos=[0, RAIL_Y, 0])
    add_surface(kit, b, kicker_profile(), RAIL_HW, rgba, "kicker", thick=0.008, walls=False)
    add_surface(kit, b, runin_profile(run_z), RAIL_HW, rgba, "runin", thick=0.012, walls=False)
    g = kit.solid(b, mujoco.mjtGeom.mjGEOM_CAPSULE, rgba, name="grind_rail", shiny=0.9, spec=0.9,
                  fromto=[RAIL_X[0], RAIL_DY, RAIL_Z - RAIL_R, RAIL_X[1], RAIL_DY, RAIL_Z - RAIL_R], size=[RAIL_R, 0, 0])
    g.friction = [0.15, 0.001, 0.0001]
    return b

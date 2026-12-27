"""Pool-Arena: nachts heimlich im ausgetrockneten Swimmingpool.

Kalifornien, siebziger Jahre: Nierenpool mit Graffiti, Sprungbrett mit Rampe,
Palmen, Bungalow, Kofferradio, Microducks mit Taschenlampen und ein Reachy Mini als
Hausmeister. Daneben Kicker und Grindstange. Nur Becken, Terrasse, Brett, Kicker und
Stange kollidieren (pool_track.py). Einzige Logos: Hugging Face und Pollen Robotics.

    spec, pool = build_spec(); model = spec.compile()
    crowd = CrowdAnimator(model)        # pro Frame: crowd.apply(data, t, ...)
    python pool_arena.py [kamera ...]   # Vorschaubilder nach renders/pool
"""
from __future__ import annotations

import math
import sys

import mujoco
import numpy as np

import arena
import arena_crowd
import pool_track as PT
from arena import BOX, CYL, ELL, SPH, look_quat, qmul, qy, qz
from arena_crowd import CrowdAnimator
from stunt_arena import C, STREET, Tex, glow, pipe
from stunt_track import roller_spec, stand_pose

PLASTER = (0.62, 0.80, 0.78, 1)
WARM = (1.0, 0.82, 0.48, 1)
MESH = mujoco.mjtGeom.mjGEOM_MESH


def grid_faces(nr, nc, wrap=False):
    f = []
    for j in range(nr - 1):
        for i in range(nc if wrap else nc - 1):
            a, b = j * nc + i, j * nc + (i + 1) % nc
            f += [(a, b, b + nc), (a, b + nc, a + nc)]
    return f


def oriented(verts, faces, toward):
    """Dreiecke so drehen, dass ihre Normale zu toward(Mittelpunkt) zeigt."""
    v, f = np.asarray(verts, float), np.asarray(faces)
    p = v[f]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    c = p.mean(1)
    flip = np.einsum("ij,ij->i", n, np.array([toward(q) for q in c])) < 0
    f = f.copy(); f[flip] = f[flip][:, ::-1]
    return f[np.linalg.norm(n, axis=1) > 1e-10]


# ── Becken und Terrasse ──────────────────────────────────────────────────────
def pool_shell(kit, tex, wb, pool):
    R, n = pool.rings(), pool.n_s
    R = np.concatenate([R, R[:, :1]], 1)                     # Naht schliessen
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R[:, 0], axis=0), axis=1))])
    v = R.reshape(-1, 3)
    uv = [(1 - i / n, a / arc[-1]) for a in arc for i in range(n + 1)]
    cen = np.array([0, -0.2, 0.3])
    tex.surface(wb, v, uv, oriented(v, grid_faces(pool.n_a + 1, n + 1), lambda c: cen - c), "pool_wall", emission=0.02, shiny=0.5)
    ring = R[-1, :-1]                                        # Boden als Faecher
    fv = np.vstack([[0.0, -0.15, -pool.depth], ring]) + [0, 0, 0.0005]
    fuv = [((x + 1.75) / 3.5, (0.70 - y) / 1.9) for x, y, _ in fv]
    ff = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    tex.surface(wb, fv, fuv, oriented(fv, ff, lambda c: np.array([0, 0, 1.0])), "pool_floor", emission=0.0, shiny=0.5)
    # Randsteine
    for i in range(0, n, 2):
        p, q = pool.rim[i], pool.rim[(i + 2) % n]
        d, L = q - p, np.linalg.norm(q - p)
        nn = pool.normal[(i + 1) % n]
        c = pool.rim[(i + 1) % n] - nn * 0.043
        kit.deco(wb, BOX, (0.90, 0.86, 0.76, 1) if (i // 2) % 2 else (0.80, 0.76, 0.67, 1), shiny=0.5,
                 size=[L / 2 - 0.0025, 0.043, 0.012], pos=[*c, -0.0095], quat=qz(math.atan2(d[1], d[0])))
    # Terrasse und Rasen: Ring vom Beckenrand bis zum Rechteck
    cc = np.array([0.0, -0.2])
    vs, fr = [], (0.0, 0.12, 0.35, 1.0)
    for i in range(n + 1):
        p = pool.rim[i % n] - pool.normal[i % n] * 0.02
        d = p - cc
        k = min((4.5 / abs(d[0])) if abs(d[0]) > 1e-9 else 1e9, ((3.6 - cc[1] if d[1] > 0 else 3.6 + cc[1]) / abs(d[1])) if abs(d[1]) > 1e-9 else 1e9)
        vs.append([p + (cc + d * k - p) * f for f in fr])
    vs = np.array(vs).transpose(1, 0, 2).reshape(-1, 2)
    dv = np.column_stack([vs, np.full(len(vs), 0.0006)])
    duv = [((x + 4.5) / 9, (3.6 - y) / 7.2) for x, y in vs]
    tex.surface(wb, dv, duv, oriented(dv, grid_faces(len(fr), n + 1), lambda c: np.array([0, 0, 1.0])), "pool_deck", shiny=0.3)
    kit.deco(wb, BOX, (0.07, 0.12, 0.09, 1), shiny=0.05, spec=0.02, size=[14, 14, 0.01], pos=[0, 0, -pool.depth - 0.06])
    for sx, sy, px, py in ((5, 2.5, 0, 6.09), (5, 2.5, 0, -6.09), (2.5, 9, 6.99, 0), (2.5, 9, -6.99, 0)):   # Garten weiter draussen
        kit.deco(wb, BOX, (0.085, 0.15, 0.10, 1), shiny=0.05, spec=0.02, size=[sx, sy, 0.01], pos=[px, py, -0.0105])


def ladder(kit, wb, pool, i):
    p, nn = pool.rim[i], pool.normal[i]
    t = np.array([-nn[1], nn[0]])
    for s in (-0.075, 0.075):
        b = p + t * s
        pts = [(-0.13, 0.0), (-0.13, 0.17), (-0.09, 0.215), (-0.02, 0.215), (0.03, 0.17), (0.035, -0.30)]
        for (a0, z0), (a1, z1) in zip(pts, pts[1:]):
            pipe(kit, wb, [*(b + nn * a0), z0], [*(b + nn * a1), z1], 0.0085)
    for z in (-0.06, -0.15, -0.24):
        pipe(kit, wb, [*(p + nn * 0.035 - t * 0.075), z], [*(p + nn * 0.035 + t * 0.075), z], 0.007)


def board_dressing(kit, tex, wb, pool):
    prof, w = pool.board_profile(), pool.board_hw
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(prof, axis=0).T))])
    v = [(x, y, z + 0.0012) for x, z in prof for y in (w, -w)]
    uv = [(si / s[-1], t) for si in s for t in (0, 1)]
    tex.surface(wb, v, uv, oriented(v, grid_faces(len(prof), 2), lambda c: np.array([0.6, 0, 1.0])), "pool_board", shiny=0.6)
    x0, xa, z = prof[0][0], prof[1][0], pool.board_z
    for x in (x0 + 0.05, xa - 0.06):                         # Gestell
        for y in (w + 0.012, -w - 0.012):
            pipe(kit, wb, [x, y, 0], [x, y, z + 0.17], 0.010)
        pipe(kit, wb, [x, -w - 0.012, z - 0.02], [x, w + 0.012, z - 0.02], 0.012)
    for y in (w + 0.012, -w - 0.012):
        pipe(kit, wb, [x0 + 0.05, y, z + 0.17], [xa - 0.06, y, z + 0.17], 0.010)
        pipe(kit, wb, [x0 + 0.05, y, 0.02], [xa - 0.06, y, z - 0.02], 0.007)
        for k, c in enumerate((C["lemon"], C["orange"], C["coral"])):     # Klebeband am Knick
            kit.deco(wb, BOX, c, size=[0.012, 0.004, 0.012], pos=[xa + 0.02 + 0.028 * k, y * 0.97, z - 0.007])
    for z in (-0.12, -0.32):                                 # Stuetzen unter der Rampe im Becken
        x = float(np.interp(-z, -prof[1:, 1], prof[1:, 0]))
        for y in (w - 0.02, 0.02 - w):
            pipe(kit, wb, [x, y, -pool.depth], [x, y, z - 0.012], 0.008, C["lemon"])
        pipe(kit, wb, [x, w - 0.02, z - 0.03], [x, 0.02 - w, z - 0.03], 0.006, C["lemon"])
    for y in (w + 0.004, -w - 0.004):                        # Kantenprofil
        for p, q in zip(prof, prof[1:]):
            pipe(kit, wb, [p[0], y, p[1] - 0.006], [q[0], y, q[1] - 0.006], 0.008, C["pink"])
    for k in range(3):                                       # Stufen hinten
        kit.deco(wb, BOX, C["silver"], shiny=0.8, size=[0.03, w, 0.006], pos=[x0 - 0.05 * (3 - k) + 0.02, 0, z * (k + 1) / 4])
    for y in (w, -w):
        pipe(kit, wb, [x0 - 0.17, y, 0], [x0 + 0.03, y, z], 0.008)


def rail_dressing(kit, tex, b):
    w = PT.RAIL_HW
    for prof, art, per in ((PT.kicker_profile(), "art_ramp", 0.5), (PT.runin_profile(), "art_a", 1.9)):
        n = len(prof)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(prof, axis=0).T))])
        v = [(x, y, z + 0.001) for x, z in prof for y in (w, -w)]
        uv = [(si * 0.7, t) for si in s for t in (0, 1)]
        tex.surface(b, v, uv, oriented(v, grid_faces(n, 2), lambda c: np.array([0, 0, 1.0])), "wood", shiny=0.5)
        for y in (w, -w):
            sv = [(x, y, zz) for x, z in prof for zz in (0.0, z - 0.001)]
            suv = [((x - prof[0][0]) / per, 1 - zz / max(prof[:, 1].max(), 0.12)) for x, _, zz in sv]
            tex.surface(b, sv, suv, oriented(sv, grid_faces(n, 2), lambda c, y=y: np.array([0, y, 0])), art, emission=0.12)
            for p, q in zip(prof, prof[1:]):
                pipe(kit, b, [p[0], y, p[1] - 0.004], [q[0], y, q[1] - 0.004], 0.006, C["pink"])
    x1, z1 = PT.kicker_profile()[-1]
    kit.deco(b, BOX, C["pink"], emission=0.3, size=[0.002, w, z1 / 2], pos=[x1 + 0.002, 0, z1 / 2])
    (x0, z0), xa = PT.runin_profile()[0], PT.runin_profile()[1][0]
    kit.deco(b, BOX, C["black"], size=[0.003, w, z0 / 2], pos=[x0 - 0.003, 0, z0 / 2])
    for y in (w + 0.012, -w - 0.012):                        # Gelaender am Start
        for x in (x0 + 0.02, xa - 0.05):
            pipe(kit, b, [x, y, z0 - 0.05], [x, y, z0 + 0.16], 0.008)
        pipe(kit, b, [x0 + 0.02, y, z0 + 0.16], [xa - 0.05, y, z0 + 0.16], 0.008, C["lemon"])
    for k in range(6):                                       # Leiter hinten
        pipe(kit, b, [x0 - 0.02, -0.07, z0 * (k + 0.5) / 6], [x0 - 0.02, 0.07, z0 * (k + 0.5) / 6], 0.006)
    for y in (-0.07, 0.07):
        pipe(kit, b, [x0 - 0.02, y, 0], [x0 - 0.02, y, z0 + 0.10], 0.007)
    for x in (PT.RAIL_X[0] + 0.12, PT.RAIL_X[1] - 0.12):
        pipe(kit, b, [x, PT.RAIL_DY, 0], [x, PT.RAIL_DY, PT.RAIL_Z - 0.014], 0.008, C["lemon"])
        kit.deco(b, BOX, C["black"], size=[0.05, 0.05, 0.004], pos=[x, PT.RAIL_DY, 0.004])


# ── Garten ───────────────────────────────────────────────────────────────────
def leaf_mesh(spec):
    """Palmwedel (Laenge 1, waagrecht nach +x, haengt nach unten), beidseitig."""
    n, v, f = 13, [], []
    rib = lambda s: np.array([s * (1 - 0.18 * s), 0, 0.30 * s - 0.72 * s * s])
    for side in (1, -1):
        for i in range(n):
            s = 0.10 + 0.88 * i / n
            a, b = rib(s), rib(s + 0.055)
            L = 0.30 * math.sin(math.pi * (0.12 + 0.86 * s)) ** 0.7
            tip = a + np.array([0.16, side * L, -0.10 - 0.10 * s])
            k = len(v); v += [a, b, tip]; f += [(k, k + 1, k + 2)]
            k = len(v); v += [a, b, tip]; f += [(k, k + 2, k + 1)]
    m = spec.add_mesh(name="palm_leaf", uservert=np.array(v).flatten().tolist(), userface=np.array(f).flatten().tolist())
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    for i, sc in enumerate((0.55, 0.72, 0.90)):
        m = spec.add_mesh(name=f"palm_leaf_{i}", uservert=(np.array(v) * sc).flatten().tolist(), userface=np.array(f).flatten().tolist())
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL


def palm(kit, wb, rng, x, y, h, lean, size=1):
    p = np.array([x, y, 0.0]); n = 13
    a = rng.uniform(0, 2 * math.pi)
    d = np.array([math.cos(a), math.sin(a), 0]) * lean
    for i in range(n):
        q = np.array([x, y, 0]) + d * ((i + 1) / n) ** 2 + [0, 0, h * (i + 1) / n]
        r = 0.050 - 0.022 * i / n
        arena.cap(kit, wb, p, q, r, (0.42, 0.30, 0.20, 1) if i % 2 else (0.34, 0.24, 0.16, 1), shiny=0.1)
        p = q
    for i in range(15):
        up = (i % 3) * 0.32 - 0.30
        col = [(0.16, 0.46, 0.24, 1), (0.12, 0.38, 0.22, 1), (0.24, 0.54, 0.25, 1)][i % 3]
        q = qmul(qz(2 * math.pi * i / 15 + rng.uniform(-.15, .15)), qy(-up))
        kit.deco(wb, MESH, col, shiny=0.3, meshname=f"palm_leaf_{(size + i) % 2 + size - 1 if size else i % 2}", pos=p.tolist(), quat=q)
    for i in range(3):
        kit.deco(wb, SPH, (0.36, 0.22, 0.12, 1), size=[0.035, 0, 0], pos=(p + [0.04 * math.cos(2.1 * i), 0.04 * math.sin(2.1 * i), -0.03]).tolist())


def string_lights(kit, wb, a, b, sag, n):
    a, b = np.array(a, float), np.array(b, float)
    pt = lambda s: a + (b - a) * s - np.array([0, 0, 4 * sag * s * (1 - s)])
    cols = (WARM, C["coral"], WARM, C["mint"], WARM, C["sky"])
    for i in range(n):
        p, q = pt(i / n), pt((i + 1) / n)
        arena.cap(kit, wb, p, q, 0.0025, C["black"])
        if i:
            kit.deco(wb, ELL, cols[i % 6], emission=1.0, size=[0.014, 0.014, 0.019], pos=(p - [0, 0, 0.018]).tolist())


def boombox(kit, tex, wb, pos, yaw):
    b = wb.add_body(name="boombox", pos=list(pos), quat=qz(yaw))      # Front = lokal -y
    w, h, t = 0.17, 0.17, 0.045
    kit.deco(b, BOX, (0.16, 0.17, 0.21, 1), size=[w, t, h / 2], pos=[0, 0, h / 2])
    tex.quad(b, [-w, -t - 0.001, 0], [2 * w, 0, 0], [0, 0, h], "pool_radio", emission=0.35)
    for s in (-1, 1):
        pipe(kit, b, [s * 0.13, 0, h], [s * 0.13, 0, h + 0.045], 0.007, C["silver"])
    pipe(kit, b, [-0.13, 0, h + 0.045], [0.13, 0, h + 0.045], 0.009, C["black"])
    pipe(kit, b, [0.14, 0.03, h], [0.24, 0.03, h + 0.20], 0.0025)
    for i, (dx, dz, s) in enumerate(((-0.10, 0.31, 1.0), (0.02, 0.37, 1.25), (0.13, 0.33, 0.9))):   # Noten
        c = (C["pink"], C["lemon"], C["sky"])[i]
        kit.deco(b, ELL, c, emission=0.8, size=[0.015 * s, 0.005, 0.011 * s], pos=[dx, -0.01, dz], quat=qy(0.4))
        pipe(kit, b, [dx + 0.013 * s, -0.01, dz], [dx + 0.013 * s, -0.01, dz + 0.055 * s], 0.0028 * s, c)
        pipe(kit, b, [dx + 0.013 * s, -0.01, dz + 0.055 * s], [dx + 0.034 * s, -0.01, dz + 0.040 * s], 0.0034 * s, c)


def lounger(kit, wb, pos, yaw, col):
    b = wb.add_body(name=f"lounger_{pos[0]:.2f}_{pos[1]:.2f}", pos=list(pos), quat=qz(yaw))
    for i in range(7):
        kit.deco(b, BOX, col if i % 2 else C["white"], size=[0.026, 0.115, 0.006], pos=[-0.12 + 0.056 * i, 0, 0.095])
    for i in range(5):
        kit.deco(b, BOX, col if i % 2 else C["white"], size=[0.026, 0.115, 0.006], pos=[-0.165 - 0.036 * i, 0, 0.115 + 0.044 * i], quat=qy(0.88))
    for y in (0.115, -0.115):
        pipe(kit, b, [-0.15, y, 0.09], [0.24, y, 0.09], 0.006)
        pipe(kit, b, [-0.15, y, 0.09], [-0.33, y, 0.31], 0.006)
        for x in (-0.13, 0.20):
            pipe(kit, b, [x, y, 0], [x, y, 0.09], 0.006)


def beam(spec, kit, body, name, length, half_deg, p, q):
    """Sichtbarer Lichtkegel laengs lokal +x ab Punkt p."""
    n, r = 28, length * math.tan(math.radians(half_deg))
    v = [(0.0, 0.012 * math.cos(2 * math.pi * i / n), 0.012 * math.sin(2 * math.pi * i / n)) for i in range(n)]
    v += [(length, r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    f = [t for i in range(n) for t in ((i, n + i, n + (i + 1) % n), (i, n + (i + 1) % n, (i + 1) % n))]
    m = spec.add_mesh(name=name, uservert=np.array(v).flatten().tolist(), userface=np.array(f).flatten().tolist())
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    if not any(x.name == "beam" for x in spec.materials):
        spec.add_material(name="beam", rgba=[1.0, 0.95, 0.72, 0.16], emission=1.0, specular=0, shininess=0)
    body.add_geom(type=MESH, meshname=name, material="beam", pos=list(p), quat=list(q), contype=0, conaffinity=0, group=4, density=0)


def spot(body, pos, direc, col, cutoff, exponent=6.0, shadow=False):
    lt = body.add_light(pos=list(pos), dir=list(direc), diffuse=list(col), specular=[.2, .2, .15], castshadow=shadow,
                        cutoff=cutoff, exponent=exponent, attenuation=[1.0, 0.0, 0.0])
    lt.type = mujoco.mjtLightType.mjLIGHT_SPOT
    return lt


def torch(kit, body, p, q):
    b = body.add_body(name=f"torch_{body.name}", pos=list(p), quat=list(q))
    kit.deco(b, CYL, C["black"], size=[0.010, 0.030, 0], pos=[-0.045, 0, 0], quat=qy(math.pi / 2))
    kit.deco(b, CYL, C["coral"], size=[0.016, 0.012, 0], pos=[-0.010, 0, 0], quat=qy(math.pi / 2))
    kit.deco(b, CYL, (1, 0.97, 0.8, 1), emission=1.0, size=[0.0135, 0.001, 0], pos=[0.003, 0, 0], quat=qy(math.pi / 2))
    return b


# ── Figuren ──────────────────────────────────────────────────────────────────
def caretaker(kit, tex, spec, wb, pos, yaw):
    """Reachy Mini als Hausmeister: Kappe mit Stirnlampe, Blaumann-Kiste, Wischmopp, Eimer."""
    parts = arena_crowd._reachy_assets(spec)
    name = "judge_0"
    zc = 0.15
    J = wb.add_body(name="caretaker", pos=[pos[0], pos[1], 0], quat=qz(yaw))   # blickt nach lokal +x
    for z in (0.025, 0.075, 0.125):                                            # Kiste
        for s in (-1, 1):
            kit.deco(J, BOX, (0.62, 0.43, 0.24, 1), shiny=0.1, size=[0.004, 0.13, 0.021], pos=[s * 0.12, 0, z])
            kit.deco(J, BOX, (0.56, 0.38, 0.21, 1), shiny=0.1, size=[0.12, 0.004, 0.021], pos=[0, s * 0.13, z])
    kit.deco(J, BOX, (0.62, 0.43, 0.24, 1), shiny=0.1, size=[0.124, 0.134, 0.004], pos=[0, 0, zc - 0.004])
    root = J.add_body(name=name, pos=[0, 0, zc])
    H = arena_crowd.HEAD_PIVOT
    head = root.add_body(name=name + "/head", pos=H.tolist())
    head.gravcomp = 1.0; head.mass = 0.05; head.inertia = [1e-4] * 3; head.explicitinertial = True
    for ax, jn in (((0, 0, 1), "yaw"), ((0, 1, 0), "pitch"), ((1, 0, 0), "roll")):
        head.add_joint(name=f"{name}/head_{jn}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(ax), damping=0.05)
    ants = {}
    for side, piv in arena_crowd.ANT_PIVOT.items():
        a = head.add_body(name=f"{name}/{side}", pos=(piv - H).tolist())
        a.gravcomp = 1.0; a.mass = 0.01; a.inertia = [1e-5] * 3; a.explicitinertial = True
        a.add_joint(name=f"{name}/{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0], damping=0.02)
        ants[side] = (a, piv)
    top = -9.0
    for p in parts:
        body, off = {"reachy_base": (root, np.zeros(3)), "reachy_head": (head, H)}.get(p["group"]) or ants[p["group"]]
        body.add_geom(type=MESH, meshname="rm_" + p["name"], material="rm_" + p["name"], pos=(-off).tolist(),
                      contype=0, conaffinity=0, group=1, density=0)
    # Kappe und Stirnlampe
    zt, blue = 0.088, (0.13, 0.27, 0.62, 1)
    kit.deco(head, ELL, blue, shiny=0.2, size=[0.062, 0.062, 0.042], pos=[0.0, 0, zt])
    kit.deco(head, ELL, (0.10, 0.21, 0.50, 1), shiny=0.2, size=[0.055, 0.050, 0.006], pos=[0.062, 0, zt + 0.004])
    tilt = qy(0.12)
    b = head.add_body(name="headlamp", pos=[0.066, 0, zt + 0.032], quat=tilt)
    kit.deco(b, CYL, C["black"], size=[0.017, 0.010, 0], pos=[-0.008, 0, 0], quat=qy(math.pi / 2))
    kit.deco(b, CYL, (1, 0.97, 0.8, 1), emission=1.0, size=[0.014, 0.001, 0], pos=[0.003, 0, 0], quat=qy(math.pi / 2))
    beam(spec, kit, b, "beam_care", 1.9, 9, [0.006, 0, 0], [1, 0, 0, 0])
    spot(b, [0.01, 0, 0], [1, 0, 0], [1.0, 0.9, 0.62], 14, 6.0, shadow=True)
    for s in (-1, 1):                                                          # boese Augenbrauen
        arena.cap(kit, head, [0.070, s * 0.012, 0.045], [0.060, s * 0.046, 0.062], 0.0045, C["black"])
    # Mopp und Eimer
    pipe(kit, J, [0.02, 0.19, 0.02], [-0.03, 0.22, 0.50], 0.008, (0.75, 0.55, 0.30, 1))
    for i in range(9):
        a = 2 * math.pi * i / 9
        arena.cap(kit, J, [0.02, 0.19, 0.05], [0.02 + 0.05 * math.cos(a), 0.19 + 0.05 * math.sin(a), 0.010], 0.009, C["white"], shiny=0.05)
    kit.deco(J, CYL, C["lemon"], size=[0.055, 0.05, 0], pos=[0.06, -0.21, 0.05])
    kit.deco(J, CYL, (0.35, 0.55, 0.65, 1), size=[0.049, 0.001, 0], pos=[0.06, -0.21, 0.1005])
    arena_crowd._judges.append(dict(name=name, phase=0.0, pos=np.array([pos[0], pos[1], zc + H[2]]), yaw=yaw))


def fans(kit, spec, wb, pool, rng):
    sc = [C[c] for c in ("pink", "sky", "mint", "lemon", "peach", "violet")]
    k = 0

    def fan(x, y, z, tx, ty):
        nonlocal k
        arena_crowd.add_fan(spec, wb, f"fan_{k}", [x, y, z + 0.003], math.atan2(ty - y, tx - x), sc[k % 6]); k += 1
    for x in (-1.45, -1.12, 0.72, 1.02, 1.32):                 # Bank vor dem Haus
        fan(x + rng.uniform(-.02, .02), 1.56, 0.10, x * 0.3, -0.2)
    for i in (16, 70, 94):                                     # auf dem Beckenrand
        p = pool.rim[i] - pool.normal[i] * 0.15
        fan(p[0], p[1], 0.0, 0, -0.3)
    for i in (64, 67, 97, 100):
        p = pool.rim[i] - pool.normal[i] * 0.16
        fan(p[0], p[1], 0.0, 0, 0.0)


# ── Zusammenbau ──────────────────────────────────────────────────────────────
def bare_spec(pool=None):
    """Nur Ente und Kollisionsflaechen, fuer Physiktests."""
    pool = pool or PT.Pool()
    spec = roller_spec()
    kit = arena.Kit(spec, 1, 1)
    PT.add_pool(kit, spec.worldbody, pool); PT.add_board(kit, spec.worldbody, pool); PT.add_rail(kit, spec.worldbody)
    PT.harden(spec)
    return spec, pool


def build_spec(pool=None, seed=3, crowd=True):
    pool = pool or PT.Pool()
    arena.C.clear(); arena.C.update(arena.C_GALA); arena.C.update(STREET); arena._STYLE[0] = "gala"
    rng = np.random.default_rng(seed)
    spec = roller_spec()
    kit, tex, wb = arena.Kit(spec, 1, 1), Tex(spec), spec.worldbody
    spec.add_texture(name="pool_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.035, 0.035, 0.13], rgb2=[0.05, 0.04, 0.12], width=512, height=3072)
    PT.add_pool(kit, wb, pool, PLASTER); PT.add_board(kit, wb, pool)
    PT.harden(spec)
    for g in spec.geoms:                                       # Kollisionskisten unsichtbar, die Huelle zeigt das Bild
        if g.name.startswith(("pool_", "rim_", "deck_")):
            g.group = 3
    pool_shell(kit, tex, wb, pool); board_dressing(kit, tex, wb, pool)
    rail_dressing(kit, tex, PT.add_rail(kit, wb, C["silver"]))
    ladder(kit, wb, pool, 44)

    # Rundhorizont, Haus, Zaun
    r, n = 8.5, 120
    th = np.linspace(-math.pi / 2, 1.5 * math.pi, n)          # Naht hinter der Kamera
    sv = [(r * math.cos(t), r * math.sin(t), z) for z in (-0.25, 5.2) for t in th]
    suv = [(1.31 - 1.6 * i / (n - 1), 1 - j) for j in (0, 1) for i in range(n)]
    tex.surface(wb, sv, suv, oriented(sv, grid_faces(2, n), lambda c: -c * [1, 1, 0]), "pool_night", emission=1.0, shiny=0)
    hy, hw, hh = 2.45, 2.0, 0.82
    kit.deco(wb, BOX, (0.30, 0.17, 0.16, 1), size=[hw, 0.4, hh / 2], pos=[0, hy + 0.41, hh / 2])
    tex.quad(wb, [-hw, hy, 0], [2 * hw, 0, 0], [0, 0, hh], "pool_house", emission=0.42)
    kit.deco(wb, BOX, (0.88, 0.82, 0.70, 1), size=[hw + 0.22, 0.62, 0.035], pos=[0, hy + 0.32, hh + 0.035])
    kit.deco(wb, BOX, C["orange"], emission=0.25, size=[hw + 0.222, 0.004, 0.016], pos=[0, hy - 0.303, hh + 0.035])
    for x in (-hw - 0.1, -0.75, 0.75, hw + 0.1):
        kit.deco(wb, BOX, (0.88, 0.82, 0.70, 1), size=[0.02, 0.02, hh / 2], pos=[x, hy - 0.24, hh / 2])
    sw, sh, sy, sz = 1.35, 0.45, hy - 0.20, hh + 0.13                      # DUCKSHER-Leuchtschild auf dem Dach
    kit.deco(wb, BOX, C["ink"] if "ink" in C else (0.05, 0.05, 0.08, 1), size=[sw / 2 + 0.012, 0.02, sh / 2 + 0.012], pos=[0, sy + 0.021, sz + sh / 2])
    tex.quad(wb, [-sw / 2, sy, sz], [sw, 0, 0], [0, 0, sh], "pool_ducksher", emission=0.6)
    for x in (-0.5, 0.5):
        kit.deco(wb, BOX, C["silver"], size=[0.012, 0.012, 0.04], pos=[x, sy + 0.02, hh + 0.10])
    fl = 3.0
    for s in (-1, 1):                                          # Zaun links und rechts, zum Garten gedreht
        p = np.array([s * (hw + 0.15), hy - 0.02, 0.0]); a = s * -0.62
        d = np.array([math.cos(a), math.sin(a), 0]) * fl
        p0, ux = (p, d) if s > 0 else (p - d, d)
        tex.quad(wb, p0, ux, [0, 0, fl * 0.137 * 1.25], "pool_fence", emission=0.03)
    # Bank, Logos
    kit.deco(wb, BOX, (0.86, 0.80, 0.68, 1), size=[1.72, 0.10, 0.05], pos=[0, 1.60, 0.05])
    kit.deco(wb, BOX, C["orange"], emission=0.35, size=[1.72, 0.002, 0.006], pos=[0, 1.499, 0.092])
    for x, nm in ((-0.42, "banner_hf_y"), (0.02, "banner_pollen_p")):
        tex.quad(wb, [x - 0.21, 1.53, 0.115], [0.42, 0, 0], [0, 0.02, 0.066], nm, emission=0.45)
    # Palmen, Lichterketten, Moebel
    leaf_mesh(spec)
    for x, y, h, ln, s in ((-2.45, 1.75, 1.75, 0.35, 2), (-2.95, 0.55, 1.35, 0.25, 1), (2.55, 1.85, 1.95, 0.30, 2), (3.05, 1.0, 1.45, 0.3, 1),
                           (-1.0, 3.45, 2.1, 0.2, 2), (1.35, 3.5, 1.9, 0.25, 2), (3.3, -0.7, 1.3, 0.2, 1), (-3.5, -0.9, 1.5, 0.3, 1)):
        palm(kit, wb, rng, x, y, h, ln, s)
    for a, b in (((-2.45, 1.75, 1.10), (0, 2.12, 0.95)), ((0, 2.12, 0.95), (2.55, 1.85, 1.10)), ((-2.95, 0.55, 1.0), (-2.45, 1.75, 1.10)),
                 ((2.55, 1.85, 1.10), (3.05, 1.0, 1.05))):
        string_lights(kit, wb, a, b, 0.16, 15)
    boombox(kit, tex, wb, [0.42, 1.60, 0.10], 0.05)
    lounger(kit, wb, [-2.45, -1.05, 0], 0.45, C["orange"]); lounger(kit, wb, [2.40, 1.30, 0], math.pi + 0.7, C["sky"])
    tex.quad(wb, [-2.13, 0.42, 0.20], [0.26, 0.05, 0], [0, 0, 0.175], "pool_sign", emission=0.35)     # Schild
    kit.deco(wb, BOX, C["silver"], size=[0.134, 0.003, 0.092], pos=[-2.00, 0.449, 0.2875], quat=qz(math.atan2(0.05, 0.26)))
    pipe(kit, wb, [-2.00, 0.456, 0], [-2.00, 0.456, 0.37], 0.007)
    for i, (x, y) in enumerate(((0.80, 1.38), (0.88, 1.41), (-1.75, 1.35), (1.95, -0.85), (2.02, -0.78))):    # Dosen
        kit.deco(wb, CYL, (C["coral"], C["mint"], C["lemon"])[i % 3], shiny=0.9, size=[0.014, 0.024, 0],
                 pos=[x, y, 0.024 if i % 2 == 0 else 0.0145], quat=[1, 0, 0, 0] if i % 2 == 0 else qmul(qz(0.7 * i), qy(math.pi / 2)))
    for _ in range(70):                                        # Laub auf der Terrasse
        x, y = rng.uniform(-2.6, 2.6), rng.uniform(-1.75, 1.45)
        if not pool.inside((x, y), 0.05):
            kit.deco(wb, ELL, [(0.54, 0.35, 0.14, 1), (0.42, 0.42, 0.17, 1)][rng.integers(2)], size=[0.018, 0.007, 0.001],
                     pos=[x, y, 0.002], quat=qz(rng.uniform(0, 6)))

    arena_crowd.reset_registry()
    if crowd:
        fans(kit, spec, wb, pool, rng)
    caretaker(kit, tex, spec, wb, (2.12, 0.42), math.atan2(-0.42, -2.12))
    tex.quad(wb, [2.20, 0.62, 0.52], [0.40, 0.05, 0.02], [0, 0, 0.235], "pool_bubble", emission=0.55)      # Sprechblase
    for k in range(3):
        kit.deco(wb, SPH, C["lemon"], emission=0.5, size=[0.012 + 0.006 * k, 0, 0], pos=[2.16 + 0.04 * k, 0.52 + 0.04 * k, 0.44 + 0.035 * k])
    # Taschenlampen: drei Ducks leuchten ins Becken
    if crowd:
        for i, t in ((1, (-0.62, 1.12, 0.24)), (3, (0.35, 1.12, 0.24)), (10, (1.3, -0.1, -0.3))):
            f = arena_crowd._fans[i]
            c, s = math.cos(f["yaw"]), math.sin(f["yaw"])
            p = np.array([f["pos"][0] + 0.09 * c - 0.05 * s, f["pos"][1] + 0.09 * s + 0.05 * c, f["pos"][2] + 0.02])
            d = np.array(t) - p; L = np.linalg.norm(d)
            q = qmul(qz(math.atan2(d[1], d[0])), qy(-math.atan2(d[2], math.hypot(d[0], d[1]))))
            b = wb.add_body(name=f"flash_{i}", pos=p.tolist())
            tb = torch(kit, b, [0, 0, 0], q)
            beam(spec, kit, tb, f"beam_{i}", L * 0.95, 8, [0.005, 0, 0], [1, 0, 0, 0])
            if i != 10:
                spot(tb, [0.01, 0, 0], [1, 0, 0], [0.85, 0.78, 0.55], 13, 6.0)

    # Mondlicht, Poollicht, Hauslicht
    p = np.array([-2.2, -3.2, 5.0]); d = np.array([0.2, 0.1, 0]) - p
    spot(wb, p, d / np.linalg.norm(d), [0.25, 0.31, 0.56], 50, 1.0, shadow=True)
    lt = wb.add_light(pos=[0, 1.9, 1.2], dir=[0, -0.5, -1], diffuse=[0.50, 0.27, 0.10], specular=[.1, .08, .04], castshadow=False,
                      cutoff=180, exponent=0, attenuation=[1.0, 0.25, 0.18])
    lt.type = mujoco.mjtLightType.mjLIGHT_POINT
    lt = wb.add_light(pos=[0, -0.2, -0.12], dir=[0, 0, -1], diffuse=[0.03, 0.21, 0.25], specular=[.05, .1, .1], castshadow=False,
                      cutoff=180, exponent=0, attenuation=[1.0, 0.2, 0.35])
    lt.type = mujoco.mjtLightType.mjLIGHT_POINT
    for i in (12, 24, 32, 48, 72, 84):                          # alte Poolleuchten in der Wand
        A = pool.ring(math.radians(27)); q3 = A[i]
        nn = np.array([*(pool.normal[i] * math.cos(0.5)), math.sin(0.5)])
        q = np.zeros(4); mujoco.mju_quatZ2Vec(q, nn)
        kit.deco(wb, CYL, C["silver"], shiny=0.9, size=[0.040, 0.003, 0], pos=q3.tolist(), quat=q.tolist())
        kit.deco(wb, CYL, (0.55, 1.0, 0.95, 1), emission=1.0, size=[0.031, 0.004, 0], pos=q3.tolist(), quat=q.tolist())

    v = spec.visual
    v.headlight.ambient = [0.17, 0.17, 0.27]; v.headlight.diffuse = [0.06, 0.06, 0.08]; v.headlight.specular = [0.02] * 3
    v.map.fogstart, v.map.fogend, v.map.znear = 20.0, 60.0, 0.004
    v.quality.shadowsize, v.quality.offsamples = 8192, 8
    v.global_.offwidth, v.global_.offheight = 1920, 1080
    v.quality.numslices, v.quality.numstacks = 20, 12
    spec.stat.extent = 3.0; spec.stat.center = [0, 0, 0.2]

    def cam(name, pos, target, fovy=42):
        wb.add_camera(name=name, pos=list(pos), quat=look_quat(pos, target), fovy=fovy)
    cam("wide", [0.45, -2.75, 1.32], [0.02, 0.30, 0.02], 54)
    cam("dropin", [-3.05, -0.85, 0.85], [-0.6, 0.1, -0.05], 50)
    cam("pool", [1.05, -0.95, 0.02], [-1.2, 0.30, -0.15], 58)
    cam("caretaker", [1.05, -0.45, 0.42], [2.18, 0.45, 0.36], 42)
    cam("rail", [0.95, 0.05, 0.62], [-1.15, 1.15, 0.30], 60)
    cam("top", [0.0, -0.30, 3.3], [0.0, 0.05, 0.0], 56)
    cam("board", [-1.15, -0.55, 0.62], [-2.05, 0.05, 0.25], 50)
    return spec, pool


def make_data(model, pool, x=None):
    """Ente steht auf dem Sprungbrett, Blick zum Becken."""
    q, u = stand_pose()
    d = mujoco.MjData(model)
    d.qpos[:len(q)] = q
    d.qpos[0] = pool.board_profile()[1][0] - 0.22 if x is None else x
    d.qpos[2] = q[2] + pool.board_z + 0.0205          # Radunterkante der Standpose liegt bei -20.7 mm
    d.ctrl[:len(u)] = u
    mujoco.mj_forward(model, d)
    return d


def option(beams=False):
    o = mujoco.MjvOption()
    o.geomgroup[3], o.geomgroup[4] = 0, int(beams)
    return o


def render(ren, d, cam, strength=0.6):
    """Bild plus Lichtkegel. Die Kegel wuerden sonst Schatten werfen, deshalb kommen sie
    als Differenz zweier schattenloser Bilder additiv dazu (Verdeckung stimmt dabei)."""
    sh = mujoco.mjtRndFlag.mjRND_SHADOW
    ren.update_scene(d, cam, option())
    base = ren.render().astype(np.float32)
    ren.scene.flags[sh] = 0
    a = ren.render().astype(np.float32)
    ren.update_scene(d, cam, option(beams=True))
    b = ren.render().astype(np.float32)
    ren.scene.flags[sh] = 1
    return glow(np.clip(base + 1.3 * np.clip(b - a, 0, None), 0, 255).astype(np.uint8), strength)


if __name__ == "__main__":
    from pathlib import Path
    from PIL import Image
    spec, pool = build_spec()
    m = spec.compile(); d = make_data(m, pool)
    CrowdAnimator(m).apply(d, 0.4, 0.7, look_at=[0.4, 0.0, 0.0])
    mujoco.mj_forward(m, d)
    out = Path(__file__).resolve().parent / "renders" / "pool"; out.mkdir(parents=True, exist_ok=True)
    ren = mujoco.Renderer(m, 1080, 1920, max_geom=20000)
    for c in sys.argv[1:] or [m.camera(i).name for i in range(m.ncam)]:
        Image.fromarray(render(ren, d, c)).save(out / f"{c}.png")
        print("saved", c, "geoms", ren.scene.ngeom)

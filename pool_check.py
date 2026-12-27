"""Physikprobe im Pool: gibt die Form den Lauf Brett -> Becken -> Sprung -> Becken her?

    python pool_check.py sled [v0 ...] [z=Bretthoehe]   # reibungsarmer Schlitten (0.7 kg), zeigt die Grenzen der Form
    python pool_check.py duck   # Rollschuh-Ente, Servos halten nur die Standpose
"""
import sys

import mujoco
import numpy as np

import pool_arena as A
import pool_track as PT


def run(kind, v0, pool, T=3.6):
    spec, pool = A.bare_spec(pool)
    x0 = pool.board_profile()[1][0] - 0.12
    if kind == "sled":
        b = spec.worldbody.add_body(name="sled", pos=[x0, 0, pool.board_z + 0.03])
        b.add_freejoint()
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.04, 0.006], mass=0.7, contype=1, conaffinity=1, friction=[0.02, 0, 0], priority=1, solref=PT.HARD)
        for x in (-0.033, 0.033):
            for y in (-0.04, 0.04):
                b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0], pos=[x, y, -0.012], mass=0.001,
                           contype=1, conaffinity=1, friction=[0.002, 0, 0], priority=1, solref=PT.HARD)
    m = spec.compile()
    d = A.make_data(m, pool, x0)
    bid = m.body("sled" if kind == "sled" else "trunk_base").id
    if kind == "sled":
        d.qpos[0] = -4.0; d.qpos[1] = 3.0            # Ente parkt abseits
        d.qvel[m.jnt_dofadr[m.body_jntadr[bid]]] = v0
    else:
        d.qvel[0] = v0
        for j in range(m.njnt):                       # Raeder rollen schon mit
            if m.joint(j).name.startswith("passive_"):
                d.qvel[m.jnt_dofadr[j]] = v0 / 0.015 * np.sign(d.xaxis[j][1] or 1)
    mujoco.mj_forward(m, d)
    X, up = [], []
    for _ in range(int(T / m.opt.timestep)):
        mujoco.mj_step(m, d)
        X.append(d.xpos[bid].copy()); up.append(d.xmat[bid][8])
    X = np.array(X); t = np.arange(len(X)) * m.opt.timestep
    return X, np.array(up), t


kind = sys.argv[1]
board_z = next((float(a[2:]) for a in sys.argv if a.startswith('z=')), PT.Pool.board_z)
speeds = [float(a) for a in sys.argv[2:] if '=' not in a] or [0.3, 0.6]
for v0 in speeds:
    pool = PT.Pool(board_z=board_z)
    X, up, t = run(kind, v0, pool)
    s = f"{kind} Brett {board_z:.2f} v0={v0}: tiefster Punkt z={X[:, 2].min():.2f}, "
    v = np.linalg.norm(np.gradient(X, t, axis=0), axis=1)
    s += f"Hoechsttempo {v.max():.2f} m/s, "
    if kind == "duck":
        k = np.argmax(up < 0.5) if (up < 0.5).any() else -1
        s += f"gekippt (>60 Grad) bei x={X[k, 0]:.2f}, z={X[k, 2]:.2f}, t={t[k]:.2f} s; " if k >= 0 else "nicht gekippt; "
    r = X[:, 0] > 1.0
    s += f"rechts hoechstens z={X[r, 2].max():.2f} bei x={X[r][X[r, 2].argmax(), 0]:.2f}; " if r.any() else "rechte Wand nicht erreicht; "
    s += f"Ende x={X[-1, 0]:.2f} y={X[-1, 1]:.2f} z={X[-1, 2]:.2f}"
    print(s)

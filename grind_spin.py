"""Schafft die Ente die 90-Grad-Drehung zwischen Kicker und Stange?

Kopf und Hueften sind beim Anrollen schon ausgeholt; sie schwingt sie herum und hebt ab.
Gerechnet im mitfahrenden System: rollen = stehen, fliegen = ohne Boden und Schwerkraft. Gemessen: Drehung der Skates
und Kippwinkel. Zufallssuche mit Verfeinerung, Servos mit den Grenzen des Modells.
    python grind_spin.py air|full [Flugzeit]
"""
import sys

import mujoco
import numpy as np

import stunt_track as S

spec = S.roller_spec()
spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1, solref=[0.004, 1])
m = spec.compile()
d = mujoco.MjData(m)
q0, u0 = S.stand_pose()
ACT = {m.actuator(i).name: i for i in range(m.nu)}
FEET = [m.body(f"ankle_{s}_v1").id for s in "lr"]
TR, FL = m.body("trunk_base").id, m.geom("floor").id
mujoco.mj_resetData(m, d); d.qpos[:] = q0; mujoco.mj_forward(m, d)
W = S.wheel_geoms(m)
AX = [d.xmat[b].reshape(3, 3).T @ np.array([1.0, 0, 0]) for b in FEET]      # Fahrtrichtung im Fusssystem
ZB = min(d.geom_xpos[g][2] for g in W) - 0.015
LIM = {n: m.jnt_range[m.actuator_trnid[i, 0]] for n, i in ACT.items()}


def foot_yaw():
    v = sum(d.xmat[b].reshape(3, 3) @ a for b, a in zip(FEET, AX))
    return np.arctan2(v[1], v[0])


def run(p, t_air, w0=0.0):
    """p = Kopf vorher/nachher, Huefte vorher/nachher (Anteil -1..1), Schwung s vor dem Abheben, Gegen-Rollen."""
    head = 170 / 57.3 * np.clip(p[:2], -1, 1)
    hip = 25 / 57.3 * np.clip(p[2:4], -1, 1)
    pre = float(np.clip(abs(p[4]), 0, 1)) * 0.25
    mujoco.mj_resetData(m, d)
    d.qpos[:] = q0; d.qpos[2] -= ZB
    for n, a in (("head_yaw", head[0]), ("left_hip_yaw", hip[0]), ("right_hip_yaw", hip[0])):
        d.qpos[m.jnt_qposadr[m.actuator_trnid[ACT[n], 0]]] += a
    mujoco.mj_forward(m, d)
    m.opt.gravity[2] = -9.81; m.geom_contype[FL] = m.geom_conaffinity[FL] = 1
    u = u0.copy()
    dt, y, off, lift = m.opt.timestep, 0.0, 0.0, None
    n2 = int(pre / dt)
    N, best = n2 + int(t_air / dt), None
    last = foot_yaw(); off = last
    for k in range(N):
        h, a = head[1], hip[1]
        u[ACT["head_yaw"]] = u0[ACT["head_yaw"]] + h
        u[ACT["left_hip_yaw"]] = u[ACT["right_hip_yaw"]] = a
        u[ACT["left_hip_roll"]] = u0[ACT["left_hip_roll"]] + 0.35 * p[5]
        u[ACT["right_hip_roll"]] = u0[ACT["right_hip_roll"]] + 0.35 * p[5]
        d.ctrl[:] = u
        if k == n2:                                  # Abheben
            lift = (foot_yaw(), d.xmat[TR][8])
            m.opt.gravity[2] = 0; m.geom_contype[FL] = m.geom_conaffinity[FL] = 0
            d.qvel[5] += w0
        mujoco.mj_step(m, d)
        a1 = foot_yaw(); off += np.angle(np.exp(1j * (a1 - last))); last = a1
    tilt = np.degrees(np.arccos(np.clip(d.xmat[TR][8], -1, 1)))
    return dict(yaw=np.degrees(off), lift=np.degrees(lift[0]), tilt0=np.degrees(np.arccos(min(1, lift[1]))), tilt=tilt, rate=np.degrees(d.qvel[5]))


def score(r, goal=90):
    return -abs(abs(r["yaw"]) - goal) - 0.7 * max(0, r["tilt"] - 8) - 2 * max(0, abs(r["lift"]) - 5) - 0.7 * max(0, r["tilt0"] - 8)


def search(t_air, air, n=500, seed=0):
    rng = np.random.default_rng(seed)
    best, bp = -1e9, None
    for i in range(n):
        p = rng.uniform(-1, 1, 6) if bp is None or i < n * 0.45 else bp + rng.normal(0, 0.25 * (1 - i / n) + 0.03, 6)
        if air:
            p[4] = 0                               # kein Schwungholen am Boden, nur Gegendrehen in der Luft
        r = run(p, t_air); s = score(r)
        if s > best:
            best, bp, br = s, p.copy(), r
    return bp, br


if __name__ == "__main__":
    mode, T = sys.argv[1], [float(x) for x in sys.argv[2:]] or [0.25]
    for t in T:
        p, r = search(t, mode == "air")
        print(mode, f"Flugzeit {t:.2f} s:", {k: round(float(v), 1) for k, v in r.items()}, "p", p.round(2))

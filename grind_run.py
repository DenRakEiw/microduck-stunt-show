"""Wie hoch muss der Anlauf fuer den Grind sein?

Die Ente rollt mit Lager- und Kontaktverlusten den Anlauf hinunter und ueber den
Kicker. Eine gedachte Haltehand (Drehmoment am Rumpf) ersetzt den fehlenden
Balance-Regler; sie schiebt nicht. Gemessen: Tempo an der Kante, Flugzeit bis zur
Stange und Auftreffpunkt.
    python grind_run.py [Starthoehe ...]
"""
import math
import sys

import mujoco
import numpy as np

import arena
import pool_track as PT
import stunt_track as S


def run(run_z, v0=0.3):
    spec = S.roller_spec(); kit = arena.Kit(spec, 1, 1); wb = spec.worldbody
    wb.add_geom(name="deck_0", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1)
    PT.add_rail(kit, wb, run_z=run_z); PT.harden(spec)
    m = spec.compile(); d = mujoco.MjData(m)
    prof = np.vstack([PT.runin_profile(run_z), PT.kicker_profile()[1:]])
    d.qpos[:], d.ctrl[:] = S.stand_pose()
    d.qpos[0] = prof[1][0] - 0.10; d.qpos[1] = PT.RAIL_Y; d.qpos[2] += run_z + 0.0207
    d.qvel[0] = v0
    mujoco.mj_forward(m, d)
    tr, W = m.body("trunk_base").id, S.wheel_geoms(m)

    lip, lastA = None, 0.0
    for k in range(int(4 / m.opt.timestep)):
        x = np.mean([d.geom_xpos[g][0] for g in W])
        a = 0.0
        if x < PT.LIP_X:                             # Bahnneigung unter der Ente
            a = math.atan2(np.interp(x + .03, *prof.T) - np.interp(x - .03, *prof.T), .06)
            lastA = a
        else:
            a = lastA * max(0.0, 1 - (x - PT.LIP_X) / 0.5)
        R = d.xmat[tr].reshape(3, 3)
        want = np.array([-math.sin(a), 0, math.cos(a)])
        d.xfrc_applied[tr, 3:] = 6.0 * np.cross(R[:, 2], want) + 3.0 * np.cross(R[:, 0], [math.cos(a), 0, math.sin(a)]) - 0.12 * d.cvel[tr, :3]
        mujoco.mj_step(m, d)
        low = min(d.geom_xpos[g][2] for g in W) - 0.015
        if lip is None and min(d.geom_xpos[g][0] for g in W) > PT.LIP_X:
            lip = (d.time, np.hypot(d.qvel[0], d.qvel[2]), math.degrees(math.atan2(d.qvel[2], d.qvel[0])))
        if lip and d.qvel[2] < 0 and low <= PT.RAIL_Z - 0.017:
            return lip, d.time - lip[0], x, d.qvel[2], d.qvel[0]
    return lip, None, x, d.qvel[2], d.qvel[0]


if __name__ == "__main__":
    for z in [float(a) for a in sys.argv[1:]] or [PT.RUN_Z]:
        lip, t, x, vz, vx = run(z)
        if lip is None or t is None:
            print(f"Start {z:.2f} m: kommt nicht bis zur Stange (x={x:.2f})"); continue
        print(f"Start {z:.2f} m: Absprung {lip[1]:.2f} m/s bei {lip[2]:.0f} Grad, Flugzeit {t:.2f} s, trifft bei x={x:.2f} "
              f"(Stange {PT.RAIL_X[0]}..{PT.RAIL_X[1]}), faellt mit {-vz:.2f} m/s, vorwaerts {vx:.2f} m/s")

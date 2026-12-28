"""Sitzposition der Ente auf dem Mini-BMX: Masse des Rads und Beinstellung zu jeder Kurbelstellung.

Koordinaten des Rads: x = 0 am Tretlager, +x nach vorn, z = 0 am Boden, Masse in Metern.
    python bmx_fit.py        # sucht Kurbellaenge, Sitzhoehe und Neigung ohne Beruehrungen am eigenen Koerper
"""
import math
import os

import mujoco
import numpy as np
from scipy.optimize import least_squares

import arena

R, BB, REAR, FRONT, HTA, TRAIL = .050, .056, -.072, .128, math.radians(72), .012      # Radradius, Tretlagerhoehe, Achsen, Lenkwinkel, Nachlauf
PED_Y, CRANK, SEAT, TILT = .052, .022, (.018, .148), math.radians(12)                 # Pedalmitte, Kurbel, Rumpfursprung (x, z), Neigung nach vorn
LEG = ("hip_pitch", "knee", "ankle")


def steer_x(z): return FRONT + TRAIL - z / math.tan(HTA)                              # Lenkachse in Hoehe z


def duck_spec():
    """Ente mit normalen Fuessen, ohne Boden, Licht und Himmel."""
    s = mujoco.MjSpec.from_file(os.path.join(arena.ROBOT_DIR, "scene_allcollisions.xml")); [s.delete(k) for k in list(s.keys)]; s.delete(s.geom("floor"))
    for t in list(s.textures):
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX or t.name == "groundplane":
            s.delete(t)
    if s.material("groundplane") is not None:
        s.delete(s.material("groundplane"))
    [s.delete(l) for l in list(s.lights) if l.parent.name == "world"]; return s


class Rider:
    def __init__(self):
        self.m = duck_spec().compile(); self.d = mujoco.MjData(self.m); m = self.m; self.adr = {m.joint(i).name: int(m.jnt_qposadr[i]) for i in range(1, m.njnt)}; self.foot = [m.body("ankle_" + s).id for s in ("left", "right")]; self.sole, self.lim = [], {m.joint(i).name: m.jnt_range[i].copy() for i in range(1, m.njnt)}
        d = self.d; d.qpos[:] = 0; d.qpos[3] = 1; mujoco.mj_kinematics(m, d); self.R0 = [d.xmat[f].reshape(3, 3).copy() for f in self.foot]
        for f in self.foot:                                                          # Sohlenmitte im Fusssystem
            P = np.vstack([m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g in range(m.ngeom) if m.geom_bodyid[g] == f and (k := m.geom_dataid[g]) >= 0]); lo, hi = P.min(0), P.max(0); self.sole.append(d.xmat[f].reshape(3, 3).T @ (np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) - d.xpos[f]))

    def pose(self, phase, crank=CRANK, seat=SEAT, tilt=TILT, top=.005, guess=None):
        """Gelenkwinkel, wenn die linke Kurbel im Winkel phase steht (0 = vorn, dreht beim Fahren abwaerts)."""
        m, d = self.m, self.d; d.qpos[:] = 0; d.qpos[:3] = [seat[0], 0, seat[1]]; d.qpos[3:7] = arena.qy(tilt); err = 0
        for i, s in enumerate(("left", "right")):
            a = phase + i * math.pi; T = np.array([crank * math.cos(a), BB - crank * math.sin(a) + top]); J = [self.adr[f"{s}_{k}"] for k in LEG]; L = np.array([self.lim[f"{s}_{k}"] for k in LEG])

            def f(q):
                d.qpos[J] = q; mujoco.mj_kinematics(m, d); X = d.xmat[self.foot[i]].reshape(3, 3); p = d.xpos[self.foot[i]] + X @ self.sole[i]; n = X @ self.R0[i].T; return [(p[0] - T[0]) * 1e3, (p[2] - T[1]) * 1e3, .5 * math.degrees(math.atan2(-n[2, 0], n[0, 0])) / 10]
            r = min((least_squares(f, np.clip(g, L[:, 0] + .01, L[:, 1] - .01), bounds=(L[:, 0], L[:, 1])) for g in ([guess[i]] if guess is not None else [np.array([a0, k0, 0.]) * (1 if i == 0 else -1) for a0 in (-1., 0., 1.) for k0 in (-1., 1.)])), key=lambda r: r.cost); f(r.x); err = max(err, float(np.hypot(*r.fun[:2])))
        return d.qpos.copy(), err

    def touch(self, q):
        """Tiefste Beruehrung zwischen Koerperteilen (mm)."""
        self.d.qpos[:] = q; mujoco.mj_forward(self.m, self.d); d, m = self.d, self.m; return max([0.] + [-1e3 * d.contact[i].dist for i in range(d.ncon)])


if __name__ == "__main__":
    r = Rider(); q, e = r.pose(0); d = r.d; print("Vorgabe: Fehler %.2f mm" % e, "Beruehrung %.1f" % r.touch(q)); best = []
    for c in (.018, .020, .022, .024):
        for z in (.140, .146, .152, .158):
            for x in (.004, .014, .024):
                for t in (0, 12, 24):
                    E = [r.pose(a, c, (x, z), math.radians(t)) for a in np.linspace(0, math.pi, 4, endpoint=False)]; best.append((max(e for _, e in E) > .5, max(r.touch(q) for q, _ in E), -c, z, x, t, max(e for _, e in E)))
    for b in sorted(best)[:14]:
        print("Treffer" if not b[0] else "daneben", "Beruehrung %.1f mm, Kurbel %.0f mm, Sitz z %.3f x %.3f, Neigung %d, Fehler %.2f mm" % (b[1], -1e3 * b[2], *b[3:]))

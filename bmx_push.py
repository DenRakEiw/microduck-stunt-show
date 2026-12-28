"""Stoertest: Gleichgewicht nach einem seitlichen Stoss, mit und ohne Gewicht des Lenkers."""
import sys

import mujoco
import numpy as np

import bmx_ride as B

S = B.Sim(); m = S.m; f = S.id["_fork"]; M0, I0, E0 = m.body_mass[f], m.body_inertia[f].copy(), m.eq_data.copy()


def run(scale, v, push, seed, K, noise=.02):
    m.body_mass[f] = M0 * scale; m.body_inertia[f] = I0 * scale; mujoco.mj_setConst(m, mujoco.MjData(m)); m.eq_data[:] = E0; S.reset(v); r = np.random.default_rng(seed); p = push * r.choice([-1, 1])
    for j in (S.vb, m.jnt_dofadr[S.trunk]):                                              # Rad und Ente kippen gemeinsam um die Fahrbahn
        S.d.qvel[j + 3] += p; S.d.qvel[j + 1] -= p * S.d.qpos[(S.jb if j == S.vb else S.a) + 2]
    for i in range(200):
        s = S.state()
        if abs(s["roll"]) > .8:
            return 0
        S.d.ctrl[S.act["head_yaw"]] = S.u0[S.act["head_yaw"]] + B.steer(s, K) + r.normal(0, noise); mujoco.mj_step(m, S.d, 10)
    return 1


if __name__ == "__main__":
    kp, kd = float(sys.argv[1]), float(sys.argv[2])
    for n, sc in (("mit Lenker", 1.), ("Gabel halb so schwer", .5)):
        print(f"kp {kp} kd {kd}", n, {(v, p): "%d/6" % sum(run(sc, v, p, k, (kp, kd, .3, .3)) for k in range(6)) for v in (1.5, 2., 3.) for p in (0., .3, .8)}, flush=True)

"""Ninja-Duell: zwei Enten auf zwei Bahnen. Rot kommt durch, Blau bekommt den dritten Hammer voll ab und landet im Wasser.

Beide Laeufe werden getrennt simuliert (gleicher Regler, andere Hammerzeiten). Nach dem Treffer rechnet dieselbe Physik weiter,
dazu kommt ein einfaches Wassermodell (Auftrieb und Widerstand je Koerper). Die Bahnen beeinflussen sich nicht.
    python ninja_duel.py            # simulieren und Verlauf ausgeben
"""
import math

import mujoco
import numpy as np

import ninja_ride as R
import ninja_track as N

RUN, D, WZ = "assets/stunt/ninja_run.npz", 1.30, -.42                    # Bahn Blau liegt bei y = -D
LEAD = .16                                                             # Blau startet so viel frueher
AMP, HM = 80., 1.5                                                     # weiter Schwung, Kopf aus Vollholz (2,4 l)


def blue_course(): return N.Course(hx=(2.20, 2.70, 3.20), bz=.27, amp=AMP, hm=HM)


def water(m, d, rho=1.35, drag=(5., .02)):
    """Auftrieb (rho mal Gewicht, wenn ganz unter Wasser) und Widerstand fuer alle Koerper der Ente."""
    d.xfrc_applied[:] = 0
    for b in _DUCK:
        s = float(np.clip((WZ + .03 - d.xipos[b][2]) / .06, 0, 1))
        if s > 0:
            v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, b, v, 0); M = m.body_mass[b]
            d.xfrc_applied[b, :3] = -s * M * drag[0] * v[3:] * (1 + .8 * np.linalg.norm(v[3:])); d.xfrc_applied[b, 2] += s * M * 9.81 * rho; d.xfrc_applied[b, 3:] = -s * drag[1] * M * v[:3]


def blue(dt=0., gap=.13, tail=4., verbose=False):
    """Lauf von Blau: dt verschiebt den dritten Hammer gegen den Zeitpunkt, zu dem die Ente genau darunter ist."""
    global _DUCK
    f = {k: v for k, v in np.load(RUN).items() if k in "abc"}; c = blue_course(); R.setup(c, None); L = R.full(f)["LOG"]; t, x = np.array([q[0] for q in L]), np.array([q[1] for q in L])
    at = lambda s: float(np.interp(s, x, t)); T = np.array([at(c.hx[0]) + gap, at(c.hx[1]) - gap, at(c.hx[2]) + dt, 3.3, 3.6]); R.setup(c, T); r = R.full(f)
    m = R._W["m"]; d = mujoco.MjData(m); mujoco.mj_setState(m, d, r["st"], R.STATE); mujoco.mj_forward(m, d); mujoco.mj_setState(m, d, r["st"], R.STATE); Q = list(r["Q"]); hit, splash = r["t"], None
    tb = R._W["tb"]; _DUCK = [b for b in range(1, m.nbody) if m.body_rootid[b] == m.body_rootid[tb]]; u0, act = R._W["u0"], R._W["act"]; P = []
    for k in range(int(tail / R.DT)):
        s = d.time - hit; u = u0.copy(); w = (1.0 if splash is None else .55 * math.exp(-.5 * (d.time - splash)) + .10) * min(1, max(0, s - .06) / .1)      # vor Schreck zappeln
        for i, n in enumerate(("hip_pitch", "knee")):
            u[act["left_" + n]] += w * .9 * math.sin(17 * s + i); u[act["right_" + n]] += w * .9 * math.sin(17 * s + 1.3 * i + .4)
        d.ctrl[:] = u
        for _ in range(int(round(R.DT / m.opt.timestep))):
            water(m, d); mujoco.mj_step(m, d)
        Q.append(d.qpos.copy()); p = d.subtree_com[tb].copy(); P.append((d.time, *p, float(np.linalg.norm(d.cvel[tb][3:]))))
        if splash is None and p[2] < WZ + .05:
            splash = d.time
    if verbose:
        print("Blau", r["last"], r["why"], "x", round(r["z"]["x"], 2), "t", round(hit, 2), "Platsch", splash and round(splash, 2)); [print("  t %.2f  x %.2f y %.2f z %.2f  v %.2f" % q) for q in P[::8][:26]]
    return dict(Q=np.array(Q), T=T, c=c, why=r["why"], x=r["z"]["x"], hit=hit, splash=splash, P=np.array(P))


if __name__ == "__main__":
    for dt in (-.04, -.02, 0., .02, .04):
        b = blue(dt); P = b["P"]; print("dt", dt, b["why"], "x %.2f t %.2f" % (b["x"], b["hit"]), "Platsch", b["splash"], "vmax %.1f" % P[:, 4].max(), "hoch %.2f" % P[:, 3].max(), "Ende", P[-1, 1:4].round(2))

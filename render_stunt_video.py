"""Rendert eine Schanzenfahrt in der Stunt-Arena (mp4).

    python render_stunt_video.py renders/stunt/reflex2.npz --case 0 --out renders/stunt/stunt.mp4

Eingabe: Parameter von stunt_reflex.py ("p") oder eine Aufzeichnung ("Q", "dt").
Schnitt: Start -> Verfolgung -> Reifen in Zeitlupe -> Landung/Jury.
"""
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stunt_arena as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--case", type=int, default=0)
ap.add_argument("--out", default="renders/stunt/stunt.mp4")
ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
ap.add_argument("--fps", type=int, default=50)
ap.add_argument("--slow", type=float, default=0.3, help="Zeitlupe am Reifen")
ap.add_argument("--stills", type=float, nargs="*", default=None, help="nur Einzelbilder an diesen Bahnpositionen x")
a = ap.parse_args()

rec = np.load(a.npz)
if "Q" in rec:
    Q, dt = rec["Q"], float(rec["dt"])
else:
    import stunt_reflex as R
    R.setup()
    r = R.rollout(rec["p"], *R.CASES[a.case], record=True)
    print({k: v for k, v in r.items() if k != "Q"})
    Q, dt = r["Q"], R.CTRL_DT

spec, tr = A.build_spec()
m = spec.compile()
d = A.make_data(m, tr)
nq = Q.shape[1]
Q = np.vstack([d.qpos[:nq][None], Q])
fire, crowd = A.Fire(m, tr), A.CrowdAnimator(m)
for f in crowd.fans:
    f["hop"] *= 2.2                       # Skate-Publikum springt hoeher
W, H = a.size
ren = mujoco.Renderer(m, H, W, max_geom=20000)
X = Q[:, 0]


def pose(t):
    """Zwischen zwei Aufzeichnungsschritten interpolieren (Lage per nlerp)."""
    s = float(np.clip(t / dt, 0, len(Q) - 1.001))
    i, w = int(s), s - int(s)
    q = (1 - w) * Q[i] + w * Q[i + 1]
    b = Q[i + 1][3:7] * np.sign(np.dot(Q[i][3:7], Q[i + 1][3:7]) or 1)
    q[3:7] = (1 - w) * Q[i][3:7] + w * b
    q[3:7] /= np.linalg.norm(q[3:7])
    return q


free = mujoco.MjvCamera()
free.type = mujoco.mjtCamera.mjCAMERA_FREE


def frame(t_run, t_show, cam):
    q = pose(t_run)
    x = q[0]
    air = np.interp(x, [-0.35, 0.05, 0.6, 1.0], [0, 1, 1, 0])
    joy = np.interp(x, [tr.start_x, -0.6, 0.0, 0.5], [0.25, 0.4, 0.75, 1.0])
    fire.apply(t_show, float(air))
    crowd.apply(d, t_show, float(joy), look_at=q[:3].copy())
    d.qpos[:nq] = q
    mujoco.mj_forward(m, d)
    if cam == "chase":
        free.lookat[:] = [x + 0.10, 0.0, q[2] - 0.02]
        free.azimuth, free.elevation, free.distance = 128.0, -10.0, 1.15
        c = free
    elif cam == "slow":
        free.lookat[:] = [0.6 * x + 0.12, 0.0, 0.47]
        free.azimuth, free.elevation, free.distance = 142.0 + 10 * x, -5.0, 1.35
        c = free
    elif cam == "end":
        free.lookat[:] = [x, 0.05, q[2] + 0.02]
        free.azimuth, free.elevation, free.distance = 152.0, -9.0, 1.25
        c = free
    else:
        c = cam
    ren.update_scene(d, c)
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
    return A.glow(ren.render())


t_of = lambda x: dt * float(np.argmax(X > x)) if (X > x).any() else dt * (len(Q) - 1)
if a.stills is not None:
    from PIL import Image
    for x in a.stills:
        cam = "chase" if x < -0.2 else ("slow" if x < 0.7 else "end")
        Image.fromarray(frame(t_of(x), 1.0 + t_of(x), cam)).save(f"{os.path.splitext(a.out)[0]}_x{x:+.2f}.png")
    sys.exit()

import imageio.v2 as iio  # noqa: E402

from stunt_sound import edit_plan  # noqa: E402

step = 1.0 / a.fps
plan = edit_plan(X, dt, a.fps, a.slow)      # (Laufzeit, Kamera) je Bild
with iio.get_writer(a.out, fps=a.fps, quality=8, macro_block_size=8) as w:
    for i, (t, c) in enumerate(plan):
        w.append_data(frame(t, 0.5 + i * step, c))
print("saved", a.out, len(plan), "frames")

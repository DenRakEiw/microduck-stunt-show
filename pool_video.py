"""Video vom Pool-Lauf, mit synthetischem Ton (keine Samples).

    python pool_video.py assets/stunt/pool_run.npz --seconds 3.04 --zoom --stills
    python pool_video.py ... --stills          # nur Kontrollbilder
"""
import argparse
import math
import os
import subprocess
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pool_arena as A  # noqa: E402
import pool_reflex as R  # noqa: E402
import pool_track as PT  # noqa: E402
import stunt_sound as SS  # noqa: E402
from stunt_arena import CrowdAnimator  # noqa: E402

SR, TAU = SS.SR, 2 * np.pi


def record(npz, case, seconds):
    f = np.load(npz)
    z = float(f["z"]) if "z" in f else None
    R.setup(True, z)
    if "w" in f:                                  # zweite Stufe (pool_wall.py)
        import pool_wall
        r = pool_wall.full(f["p"], f["w"], float(f["v0"]), seconds)
    else:
        r = R.rollout(f["p"], *R.CASES[case], seconds=seconds, record=True)
    Q = r.pop("Q")
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    return Q, R.CTRL_DT, z


def edit_plan(Q, dt, fps, slow, zoom=False):
    """(Laufzeit, Kamera) je Bild. top = hoechster Punkt an der Wand."""
    X, T = Q[:, 0], dt * (len(Q) - 1)
    t_of = lambda c: dt * int(np.argmax(c))
    t_drop, t_wall = t_of(X > -1.75), t_of(X > 1.15)
    t_top = dt * int(np.argmax(np.where(X > 1.2, Q[:, 2], -9)))
    t_back = min(T, t_top + 0.40)
    s = 1.0 / fps
    A_ = lambda a, b, st, c: [(t, c) for t in np.arange(a, b, st)]
    plan = [(0.0, "wide")] * int(1.2 * fps) + [(0.0, "board")] * int(0.8 * fps)
    plan += A_(0, t_drop, s, "board") + A_(t_drop, t_wall, s * 0.75, "side")
    plan += A_(t_wall, t_back, s * slow, "wall") + A_(t_back, T, s * 0.6, "side")
    plan += [(T, "caretaker")] * int(1.3 * fps)
    n1 = len(plan)
    if zoom:                                     # Wiederholungen: tief am Rand, vom Beckenrand, von oben
        a, b = t_wall + 0.12, min(T, t_top + 0.34)
        for c in ("low", "rim", "high"):
            plan += A_(a, b, s * slow, c)
    plan += A_(0, T, s, "wide") + [(T, "wide")] * int(0.5 * fps)
    plan = [(t, "start" if zoom and c == "board" else c) for t, c in plan]
    return plan, dict(drop=t_drop, wall=t_wall, top=t_top, back=t_back, T=T, replay=n1 / fps)


def pose(Q, dt, t):
    s = float(np.clip(t / dt, 0, len(Q) - 1.001)); i, w = int(s), s - int(s)
    q = (1 - w) * Q[i] + w * Q[i + 1]
    b = Q[i + 1][3:7] * np.sign(np.dot(Q[i][3:7], Q[i + 1][3:7]) or 1)
    q[3:7] = (1 - w) * Q[i][3:7] + w * b; q[3:7] /= np.linalg.norm(q[3:7])
    return q


def soundtrack(Q, dt, plan, ev, fps, seed=5):
    rng = np.random.default_rng(seed)
    dur = len(plan) / fps; n = int(dur * SR)
    ts, tf = np.arange(n) / SR, np.arange(len(plan)) / fps
    run, cam = np.array([p[0] for p in plan]), [p[1] for p in plan]
    tq = np.arange(len(Q)) * dt
    speed = np.linalg.norm(np.gradient(Q[:, [0, 2]], dt, axis=0), axis=1)
    r = np.interp(ts, tf, run)
    rate = np.interp(ts, tf, np.append(np.clip(np.diff(run), 0, None), 0) * fps)
    v = SS.smooth(np.interp(r, tq, speed) * np.clip(rate, 0, 1), 0.03)
    near = dict(wide=0.45, board=0.9, side=1.0, wall=1.0, caretaker=0.0, start=0.9, low=1.0, rim=1.0, high=0.8)
    lev = SS.smooth(np.interp(ts, tf, [near[c] for c in cam]), 0.03)
    shows = lambda t: [float(tf[k]) for k in np.where((run[:-1] < t) & (run[1:] >= t))[0]]
    fx, ducks, music = SS.Track(n), SS.Track(n), SS.Track(n)
    wn = rng.standard_normal(n)
    fx.add(0, lev * (0.6 * SS.filt(wn, "bandpass", [120, 800]) * np.minimum(v, 3) + 0.18 * SS.filt(wn, "bandpass", [900, 4200]) * v ** 1.3), 0.5)
    for x in np.arange(Q[0, 0] + 0.2, 1.4, 0.2):                       # Fugen
        for s in shows(float(tq[np.argmax(Q[:, 0] > x)])):
            t = SS.ax(0.05)
            fx.add(s, np.sin(TAU * 420 * t) * np.exp(-t * 110), 0.14 * float(np.interp(s, ts, lev)))
    star = SS.Personality(SS.ROBOT_SEED); q = SS.quack
    go = 2.0
    ducks.add(go - 0.6, q(star, 0.16, [(0, 260), (0.04, 340), (0.16, 250)], peak_dbfs=-3), 0.42)
    for a, b in zip(shows(ev["drop"]), shows(ev["wall"])):
        d = min(b - a, 1.2)
        ducks.add(a, q(star, d, [(0, 300), (0.5 * d, 640), (d, 560)], ("bell", 0.05, 0.12),
                       mods=dict(vibrato_rate_hz=7.0, vibrato_depth=0.8), am_scale=0.4, peak_dbfs=-3), 0.40)
    for s in shows(ev["top"]):
        ducks.add(s, q(star, 0.34, [(0, 420), (0.10, 690), (0.34, 500)], peak_dbfs=-3), 0.45)
    wt = [i for i, c in enumerate(cam) if c == "wall"]
    s0, s1 = wt[0] / fps, wt[-1] / fps
    slow = ((ts > s0) & (ts < s1)).astype(float); hot = shows(ev["top"])[0]
    for k in range(18):                                                # Publikum
        p = SS.Personality(1000 + 37 * k); calls = [SS.cheer(p, j, rng) for j in (0, 1, 2)]
        t = rng.uniform(0, 1.2)
        while t < dur:
            j = 1.0 if t > hot else 0.35
            i = min(int(t * SR), n - 1)
            ducks.add(t, calls[rng.choice(3)], 0.15 * j * (0.4 if slow[i] and t < hot else 1), -0.8 + 1.6 * k / 17)
            t += rng.uniform(0.6, 1.7) / (0.3 + 1.2 * j)
    ct = cam.index("caretaker") / fps                                  # Hausmeister schimpft tief
    grump = SS.Personality(4242)
    for k in range(4):
        ducks.add(ct + 0.12 + 0.27 * k, q(grump, 0.20, [(0, 170), (0.05, 215), (0.20, 130)], peak_dbfs=-3), 0.55, 0.3)
    beat = 60 / 150
    SS.groove(music, 0.0, s0, s0 - 8 * beat, beat, rng, lead=False, gain=0.8)
    for t in np.arange(s0 + 0.1, hot - 0.15, 0.45):
        music.add(t, SS.kick(), 0.42)
    SS.groove(music, hot, dur, hot, beat, rng, lead=True)
    mix = SS.reverb(ducks.x, rng, 1.0, 0.30) + SS.reverb(fx.x, rng, 0.9, 0.22) + 0.45 * music.x
    mix = np.stack([SS.filt(mix[:, c], "highpass", 32) for c in (0, 1)], 1)
    mix = np.tanh(0.9 * mix / np.percentile(np.abs(mix), 99.7))
    mix *= np.minimum(1, ts / 0.02)[:, None] * np.clip((dur - ts) / 0.4, 0, 1)[:, None]
    return 0.56 * mix / np.abs(mix).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--out", default="renders/pool/pool_run.mp4")
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
    ap.add_argument("--fps", type=int, default=50); ap.add_argument("--slow", type=float, default=0.3)
    ap.add_argument("--stills", action="store_true"); ap.add_argument("--zoom", action="store_true", help="mehr Kameras")
    ap.add_argument("--part", type=int, nargs=2, default=None, help="Teil i von n rendern")
    a = ap.parse_args()
    Q, dt, z = record(a.npz, a.case, a.seconds)
    plan, ev = edit_plan(Q, dt, a.fps, a.slow, a.zoom)
    print({k: round(v, 2) for k, v in ev.items()}, len(plan), "Bilder")
    base = os.path.splitext(a.out)[0]; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.part is None and not a.stills:                                # Ton und Zusammenbau der fertigen Teile
        import glob
        import imageio_ffmpeg
        from scipy.io import wavfile
        wavfile.write(base + ".wav", SR, (soundtrack(Q, dt, plan, ev, a.fps) * 32767).astype(np.int16))
        parts = sorted(glob.glob(base + "_part*.mp4"))
        with open(base + ".txt", "w") as f:
            f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", base + ".txt", "-i",
                        base + ".wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.out], check=True)
        print("saved", a.out, len(parts), "Teile"); return
    spec, pool = A.build_spec(PT.Pool(board_z=z) if z else None)
    m = spec.compile(); d = A.make_data(m, pool); nq = Q.shape[1]
    crowd = CrowdAnimator(m); W, H = a.size
    ren = mujoco.Renderer(m, H, W, max_geom=20000)
    free = mujoco.MjvCamera(); free.type = mujoco.mjtCamera.mjCAMERA_FREE

    def frame(t, show, c):
        q = pose(Q, dt, t); x, zz = q[0], q[2]
        crowd.apply(d, show, 1.0 if t >= ev["top"] else 0.45, look_at=q[:3].copy())
        d.qpos[:nq] = q; mujoco.mj_forward(m, d)
        if c == "side":
            free.lookat[:] = [x + 0.05, q[1], zz + 0.02]; free.azimuth, free.elevation, free.distance = 102.0, -30.0, 0.92; c = free
        elif c == "wall":
            free.lookat[:] = [x - 0.03, q[1], zz + 0.02]; free.azimuth, free.elevation, free.distance = 66.0, -20.0, 0.88; c = free
        elif c == "start":
            free.lookat[:] = [x + .10, q[1], zz - .05]; free.azimuth, free.elevation, free.distance = 118.0, -12.0, 1.05; c = free
        elif c in ("low", "rim", "high"):
            u = float(np.clip((t - ev["wall"] - .12) / (ev["top"] + .22 - ev["wall"]), 0, 1)); e = u * u * (3 - 2 * u)
            look, az, el, di = dict(low=([x - .02, q[1], max(zz, .02) + .05], 96 - 16 * e, -5, .95 - .22 * e),
                                    rim=([x - .05, q[1], max(zz, .0)], 178 - 25 * e, -12, 1.1 - .35 * e),
                                    high=([1.45, q[1], .5 * zz], 90, -62, 1.25 - .2 * e))[c]
            free.lookat[:] = look; free.azimuth, free.elevation, free.distance = az, el, di; c = free
        return A.render(ren, d, c)

    if a.stills:
        from PIL import Image
        idx = np.linspace(0, len(plan) * 0.92, 24).astype(int)
        o = Image.new("RGB", (4 * 480, 6 * 270))
        for k, i in enumerate(idx):
            o.paste(Image.fromarray(frame(plan[i][0], i / a.fps, plan[i][1])).resize((480, 270)), (480 * (k % 4), 270 * (k // 4)))
        o.save(base + "_stills.png"); print("saved", base + "_stills.png"); return
    import imageio.v2 as iio
    i, n = a.part; e = np.linspace(0, len(plan), n + 1).astype(int)
    with iio.get_writer(f"{base}_part{i}.mp4", fps=a.fps, quality=8, macro_block_size=8) as w:
        for k in range(e[i], e[i + 1]):
            w.append_data(frame(plan[k][0], k / a.fps, plan[k][1]))
    print("Teil", i, e[i + 1] - e[i], "Bilder")


if __name__ == "__main__":
    main()

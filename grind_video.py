"""Video vom Rail-Grind in der Pool-Arena, mit synthetischem Ton.

    python grind_video.py assets/stunt/grind_run.npz --stills
    python grind_video.py assets/stunt/grind_run.npz --part 0 4      # Teile 0..3, danach ohne --part zusammenbauen
"""
import argparse
import glob
import os
import subprocess

import mujoco
import numpy as np

import grind_reflex as G
import pool_arena as A
import pool_track as PT
import stunt_sound as SS
from pool_video import pose
from stunt_arena import CrowdAnimator

SR, TAU, DT = SS.SR, 2 * np.pi, G.DT


def record(npz, end):
    f = dict(np.load(npz)); G.setup(True); r = G.full(f, seconds=3); Q = r.pop("Q"); print(G.fmt(r))
    nA = len(G.runA(f["pa"], record=True)["Q"]); q0 = G.fresh(.35).qpos.copy()
    Q = np.vstack([q0, Q])[:int(end / DT) + 1 if end else None]
    X = Q[:, 0]; lip = int(np.argmax(X > PT.LIP_X)); td = lip + int(np.argmax((Q[lip:, 2] < PT.RAIL_Z + .12) & (X[lip:] > PT.RAIL_X[0])))
    v = np.gradient(X, DT); stop = td + int(np.argmax(v[td:] < .2)) if (v[td:] < .2).any() else len(Q) - 1
    return Q, dict(lip=lip * DT, land=td * DT, stop=stop * DT, T=(len(Q) - 1) * DT, run=nA * DT)


def edit_plan(ev, fps, slow):
    """(Laufzeit, Kamera, Fortschritt der Einstellung 0..1) je Bild."""
    s, P = 1.0 / fps, []

    def shot(cam, a, b, speed=1.0, hold=0.0):
        T = list(np.arange(a, b, s * speed)) + [b] * int(hold * fps)
        P.extend((t, cam, i / max(1, len(T) - 1)) for i, t in enumerate(T))
    L, A_, S, T = ev["lip"], ev["land"], ev["stop"], ev["T"]
    shot("zoomin", 0, 0, hold=1.6)                       # Totale, Zoom auf die Ente
    shot("start", 0, L - .55)
    shot("side", L - .55, L - .06, .8)
    shot("slow", L - .06, T, slow)                       # Kamerafahrt in Zeitlupe
    shot("caretaker", T, T, hold=1.0)
    ev["replay"] = len(P) / fps
    shot("skates", A_ - .10, S, slow)                    # Nahaufnahme der Skates
    shot("front", L - .10, S, slow * 1.3)                # sie kommt auf die Kamera zu
    shot("top", L - .10, S, slow * 1.5)
    shot("zoomout", 0, T, hold=.9)                       # alles in Echtzeit, Kamera zieht auf
    return P


def soundtrack(Q, plan, ev, fps, seed=9):
    rng = np.random.default_rng(seed); dur = len(plan) / fps; n = int(dur * SR); ts, tf = np.arange(n) / SR, np.arange(len(plan)) / fps
    run, cam = np.array([p[0] for p in plan]), [p[1] for p in plan]; tq = np.arange(len(Q)) * DT
    r = np.interp(ts, tf, run); rate = np.interp(ts, tf, np.append(np.clip(np.diff(run), 0, None), 0) * fps)
    v = SS.smooth(np.interp(r, tq, np.linalg.norm(np.gradient(Q[:, [0, 2]], DT, axis=0), axis=1)) * np.clip(rate * 1.6, 0, 1), .03)
    near = dict(zoomin=.4, start=.9, side=1, slow=1, caretaker=0, skates=1.3, front=1, top=.8, zoomout=.7); lev = SS.smooth(np.interp(ts, tf, [near[c] for c in cam]), .03)
    shows = lambda t: [float(tf[k]) for k in np.where((run[:-1] < t) & (run[1:] >= t))[0]]
    fx, ducks, music = SS.Track(n), SS.Track(n), SS.Track(n); wn = rng.standard_normal(n)
    roll, grind = SS.smooth((r < ev["lip"]).astype(float), .01), SS.smooth(((r > ev["land"]) & (r < ev["stop"] + .1)).astype(float), .01)
    fx.add(0, roll * lev * (.6 * SS.filt(wn, "bandpass", [120, 800]) * np.minimum(v, 3) + .18 * SS.filt(wn, "bandpass", [900, 4200]) * v ** 1.3), .5)
    wob = 1 + .5 * SS.smooth(rng.standard_normal(n), .004) * 8                       # Metall auf Metall
    ring = sum(SS.filt(wn, "bandpass", [f * .985, f * 1.015]) * g for f, g in ((1180, 5), (2230, 4), (3470, 3), (5120, 2)))
    fx.add(0, grind * lev * (ring + .35 * SS.filt(wn, "highpass", 2500)) * np.clip(wob, .2, 2) * np.minimum(v, 2), .22)
    for s in shows(ev["land"]):
        t = SS.ax(.9); fx.add(s, sum(np.sin(TAU * f * t) * np.exp(-t * d) for f, d in ((620, 6), (1180, 7), (2230, 10), (3470, 14))) * .3 + np.sin(TAU * 90 * t) * np.exp(-t * 18), .6)
    star, q = SS.Personality(SS.ROBOT_SEED), SS.quack
    ducks.add(1.0, q(star, .16, [(0, 260), (.04, 340), (.16, 250)], peak_dbfs=-3), .42)
    for a, b in zip(shows(ev["lip"]), shows(ev["land"])):
        d = b - a; ducks.add(a, q(star, d, [(0, 300), (.45 * d, 720), (.8 * d, 690), (d, 480)], ("bell", .05, .12), mods=dict(vibrato_rate_hz=7., vibrato_depth=.8), am_scale=.4, peak_dbfs=-3), .42)
    for s in shows(ev["stop"]):
        ducks.add(s + .05, q(star, .4, [(0, 420), (.12, 720), (.4, 520)], peak_dbfs=-3), .48)
    hot, s0 = shows(ev["land"])[0], shows(ev["lip"])[0]
    for k in range(18):
        p = SS.Personality(1000 + 37 * k); calls = [SS.cheer(p, j, rng) for j in (0, 1, 2)]; t = rng.uniform(0, 1.2)
        while t < dur:
            j = 1. if t > hot else .3; ducks.add(t, calls[rng.choice(3)], .15 * j, -.8 + 1.6 * k / 17); t += rng.uniform(.6, 1.7) / (.3 + 1.2 * j)
    ct = cam.index("caretaker") / fps; grump = SS.Personality(4242)
    for k in range(4):
        ducks.add(ct + .1 + .26 * k, q(grump, .20, [(0, 170), (.05, 215), (.20, 130)], peak_dbfs=-3), .55, .3)
    beat = 60 / 155
    SS.groove(music, 0., s0, s0 - 8 * beat, beat, rng, lead=False, gain=.8); SS.groove(music, hot, dur, hot, beat, rng, lead=True)
    mix = SS.reverb(ducks.x, rng, 1., .3) + SS.reverb(fx.x, rng, .8, .15) + .42 * music.x
    mix = np.stack([SS.filt(mix[:, c], "highpass", 32) for c in (0, 1)], 1); mix = np.tanh(.9 * mix / np.percentile(np.abs(mix), 99.7))
    mix *= np.minimum(1, ts / .02)[:, None] * np.clip((dur - ts) / .4, 0, 1)[:, None]
    return .56 * mix / np.abs(mix).max()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("--end", type=float, default=2.56, help="Ende der Fahrt in s")
    ap.add_argument("--out", default="renders/pool/grind_run.mp4"); ap.add_argument("--fps", type=int, default=50); ap.add_argument("--slow", type=float, default=.28)
    ap.add_argument("--stills", action="store_true"); ap.add_argument("--part", type=int, nargs=2); a = ap.parse_args()
    Q, ev = record(a.npz, a.end); plan = edit_plan(ev, a.fps, a.slow); base = os.path.splitext(a.out)[0]; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    print({k: round(v, 2) for k, v in ev.items()}, len(plan), "Bilder")
    if a.part is None and not a.stills:
        import imageio_ffmpeg
        from scipy.io import wavfile
        wavfile.write(base + ".wav", SR, (soundtrack(Q, plan, ev, a.fps) * 32767).astype(np.int16)); parts = sorted(glob.glob(base + "_part*.mp4"))
        with open(base + ".txt", "w") as f:
            f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", base + ".txt", "-i", base + ".wav",
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.out], check=True)
        print("saved", a.out, len(parts), "Teile"); return
    spec, pool = A.build_spec(); m = spec.compile(); d = A.make_data(m, pool); nq = Q.shape[1]; crowd = CrowdAnimator(m)
    ren = mujoco.Renderer(m, 720, 1280, max_geom=20000); free = mujoco.MjvCamera(); free.type = mujoco.mjtCamera.mjCAMERA_FREE

    def frame(t, show, c, u):
        q = pose(Q, DT, t); x, y, z = q[:3]
        crowd.apply(d, show, 1. if t >= ev["land"] else .4, look_at=q[:3].copy()); d.qpos[:nq] = q; mujoco.mj_forward(m, d)
        e = u * u * (3 - 2 * u); mix = lambda p, q: np.array(p, float) + (np.array(q, float) - np.array(p, float)) * e
        L = lambda *k: np.array(k, float)
        if c == "zoomin":
            cam = mix([-.6, .5, .15, 80, -20, 3.0], [x + .08, y, z - .02, 100, -6, .72])
        elif c == "zoomout":
            cam = mix([x + .1, y, z - .05, 100, -10, 1.0], [-.7, .95, .28, 78, -14, 2.35])
        elif c == "slow":
            cam = L(x + .03, y, z - .02, 60 + 50 * e, -9, .95 - .33 * np.sin(np.pi * min(1, u * 1.1)))
        else:
            cam = dict(start=L(x + .08, y, z - .02, 100 - 12 * e, -6, .72 + .1 * e), side=L(x + .1, y, z - .05, 72, -14, 1.05 - .15 * e),
                       skates=L(x + .01, PT.RAIL_Y + PT.RAIL_DY, PT.RAIL_Z + .03, 48 + 40 * e, -4, .36 - .06 * e),
                       front=L(x - .02, y, z - .01, 172, -6, .95 - .35 * e), top=L(x + .02, y, z - .05, 90, -72, .95 - .25 * e)).get(c)
        if cam is not None:
            free.lookat[:], free.azimuth, free.elevation, free.distance = cam[:3], cam[3], cam[4], cam[5]; c = free
        return A.render(ren, d, c)
    if a.stills:
        from PIL import Image
        o = Image.new("RGB", (1920, 1620))
        for k, i in enumerate(np.linspace(0, len(plan) - 1, 24).astype(int)):
            o.paste(Image.fromarray(frame(plan[i][0], i / a.fps, *plan[i][1:])).resize((480, 270)), (480 * (k % 4), 270 * (k // 4)))
        o.save(base + "_stills.png"); return
    import imageio.v2 as iio
    i, n = a.part; e = np.linspace(0, len(plan), n + 1).astype(int)
    with iio.get_writer(f"{base}_part{i}.mp4", fps=a.fps, quality=8, macro_block_size=8) as w:
        for k in range(e[i], e[i + 1]):
            w.append_data(frame(plan[k][0], k / a.fps, *plan[k][1:]))
    print("Teil", i, e[i + 1] - e[i])


if __name__ == "__main__":
    main()

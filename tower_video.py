"""Video vom Hochhaus-Sprung mit mehreren Kameras und synthetischem Ton.

    python tower_video.py assets/stunt/tower_run.npz --stills
    python tower_video.py assets/stunt/tower_run.npz --part 0 4      # Teile 0..3, danach ohne --part zusammenbauen
"""
import argparse
import glob
import os
import subprocess

import mujoco
import numpy as np

import stunt_sound as SS
import tower_arena as A
import tower_jump as J
from pool_video import pose
from stunt_arena import CrowdAnimator

SR, TAU, DT = SS.SR, 2 * np.pi, J.DT


def record(npz, end):
    f = dict(np.load(npz)); J.setup(); r = J.full(f, seconds=2.6, j=int(f.get("j", 0))); Q = r["Q"]; print(J.fmt(r))
    Q = np.vstack([Q[:1], Q])[:int(end / DT) + 1 if end else None]; X = Q[:, 0]; at = lambda x: DT * int(np.argmax(X > x))
    lip = at(0.0); land = DT * (int(np.argmax(X > -J.PRE)) + r["td"]["k"] + 1); T = (len(Q) - 1) * DT
    return Q, dict(drop=at(A.tower_track().inrun_profile()[1][0]), lip=lip, land=land, pit=at(A.PIT[0]), T=T)


def edit_plan(ev, fps, slow):
    """(Laufzeit, Kamera, Fortschritt der Einstellung 0..1) je Bild."""
    s, P = 1.0 / fps, []

    def shot(cam, a, b, speed=1.0, hold=0.0):
        a, b = max(0, a), min(ev["T"], b); T = list(np.arange(a, b, s * speed)) + [b] * int(hold * fps)
        P.extend((t, cam, i / max(1, len(T) - 1)) for i, t in enumerate(T))
    L, D, G, T = ev["lip"], ev["land"], ev["pit"], ev["T"]
    shot("zoomin", 0, 0, hold=1.8)                       # Stadt, Zoom auf die Ente am Start
    shot("start", 0, L - .80, .9)
    shot("side", L - .80, L - .05, .8)
    shot("slow", L - .05, D + .10, slow)                 # Flug in Zeitlupe
    shot("roll", D + .10, min(T, G + .8), .55)            # Ausrollen in die Schaumstoffgrube
    shot("jury", T, T, hold=1.2)
    ev["replay"] = len(P) / fps
    shot("down", L - .08, D, slow)                       # Blick in die Schlucht
    shot("street", L - .10, D + .05, slow * 1.4)         # von unten aus der Strasse
    shot("skates", D - .14, D + .22, slow * .8)          # Nahaufnahme der Landung
    shot("front", L - .15, D + .15, slow * 1.2)
    shot("wide", .3, T)                                  # alles in Echtzeit, Kamera faehrt mit
    shot("end", T, T, hold=1.3)
    return P


def soundtrack(Q, plan, ev, fps, seed=12):
    rng = np.random.default_rng(seed); dur = len(plan) / fps; n = int(dur * SR); ts, tf = np.arange(n) / SR, np.arange(len(plan)) / fps
    run, cam = np.array([p[0] for p in plan]), [p[1] for p in plan]; tq = np.arange(len(Q)) * DT; wn = rng.standard_normal(n)
    r = np.interp(ts, tf, run); rate = np.interp(ts, tf, np.append(np.clip(np.diff(run), 0, None), 0) * fps)
    v = SS.smooth(np.interp(r, tq, np.linalg.norm(np.gradient(Q[:, [0, 2]], DT, axis=0), axis=1)) * np.clip(rate * 1.6, 0, 1), .03)
    lev = SS.smooth(np.interp(ts, tf, [dict(zoomin=.3, jury=.1, street=.5, wide=.6, skates=1.3).get(c, 1) for c in cam]), .03)
    shows = lambda t: [float(tf[k]) for k in np.where((run[:-1] < t) & (run[1:] >= t))[0]]
    fx, ducks, music = SS.Track(n), SS.Track(n), SS.Track(n)
    ground = SS.smooth(((r < ev["lip"]) | ((r > ev["land"]) & (r < ev["pit"]))).astype(float), .01); air = SS.smooth(((r > ev["lip"]) & (r < ev["land"])).astype(float), .05)
    fx.add(0, ground * lev * (.6 * SS.filt(wn, "bandpass", [120, 800]) * np.minimum(v, 3.5) + .18 * SS.filt(wn, "bandpass", [900, 4200]) * np.minimum(v, 4) ** 1.3), .42)
    fx.add(0, air * (SS.filt(wn, "bandpass", [250, 900]) + .3 * SS.filt(wn, "bandpass", [900, 2600])) * (1 + .5 * np.sin(TAU * 1.7 * ts)), .8)      # Wind in der Schlucht
    fx.add(0, SS.filt(rng.standard_normal(n), "bandpass", [60, 240]) * .5, .25)                                     # fernes Stadtrauschen
    for s in shows(ev["land"]):
        t = SS.ax(.5); fx.add(s, np.sin(TAU * (95 - 60 * t) * t) * np.exp(-t * 14) + .5 * SS.filt(rng.standard_normal(len(t)), "bandpass", [300, 2500]) * np.exp(-t * 30), .9)
    for s in shows(ev["pit"] + .05):
        t = SS.ax(.7); fx.add(s, SS.filt(rng.standard_normal(len(t)), "lowpass", 500) * np.exp(-t * 7) * 2.5 + np.sin(TAU * 55 * t) * np.exp(-t * 9), .7)
    star, q = SS.Personality(SS.ROBOT_SEED), SS.quack
    ducks.add(1.1, q(star, .16, [(0, 260), (.04, 340), (.16, 250)], peak_dbfs=-3), .42)
    for a, b in zip(shows(ev["lip"]), shows(ev["land"])):
        d = b - a; ducks.add(a, q(star, d, [(0, 300), (.45 * d, 760), (.8 * d, 700), (d, 460)], ("bell", .05, .12), mods=dict(vibrato_rate_hz=7., vibrato_depth=.8), am_scale=.4, peak_dbfs=-3), .40)
    for s in shows(ev["pit"] + .1):
        ducks.add(s + .1, q(star, .4, [(0, 420), (.12, 740), (.4, 540)], peak_dbfs=-3), .48)
    hot, s0 = shows(ev["land"])[0], shows(ev["lip"])[0]
    for k in range(20):
        p = SS.Personality(1000 + 37 * k); calls = [SS.cheer(p, j, rng) for j in (0, 1, 2)]; t = rng.uniform(0, 1.2)
        while t < dur:
            j = 1. if t > hot else .3; ducks.add(t, calls[rng.choice(3)], .14 * j, -.8 + 1.6 * k / 19); t += rng.uniform(.6, 1.7) / (.3 + 1.2 * j)
    beat = 60 / 155
    SS.groove(music, 0., s0, s0 - 8 * beat, beat, rng, lead=False, gain=.8); SS.groove(music, hot, dur, hot, beat, rng, lead=True)
    mix = SS.reverb(ducks.x, rng, 1., .3) + SS.reverb(fx.x, rng, .8, .15) + .42 * music.x
    mix = np.stack([SS.filt(mix[:, c], "highpass", 32) for c in (0, 1)], 1); mix = np.tanh(.9 * mix / np.percentile(np.abs(mix), 99.7))
    mix *= np.minimum(1, ts / .02)[:, None] * np.clip((dur - ts) / .4, 0, 1)[:, None]
    return .56 * mix / np.abs(mix).max()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("--end", type=float, default=None, help="Ende der Fahrt in s")
    ap.add_argument("--out", default="renders/tower/tower_jump.mp4"); ap.add_argument("--fps", type=int, default=50); ap.add_argument("--slow", type=float, default=.26)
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
    spec, tr = A.build_spec(); m = spec.compile(); d = A.make_data(m, tr); nq = Q.shape[1]; crowd = CrowdAnimator(m)
    ren = mujoco.Renderer(m, 720, 1280, max_geom=20000); free = mujoco.MjvCamera(); free.type = mujoco.mjtCamera.mjCAMERA_FREE

    def frame(t, show, c, u):
        q = pose(Q, DT, t); x, y, z = q[:3]; e = u * u * (3 - 2 * u); L = lambda *k: np.array(k, float)
        crowd.apply(d, show, 1. if t >= ev["land"] else .4, look_at=q[:3].copy()); d.qpos[:nq] = q; mujoco.mj_forward(m, d)
        eye = dict(down=(L(x - .10, -.95, z + 1.05), L(x + .16, .18, z - .35)),                        # Auge, Ziel
                   street=(L(.62, -1.15, -.95), L(x * .75 + .16, .05, z - .02)),
                   skates=(L(x + .22, -.62, z + .02), L(x + .02, 0, z - .07)),
                   front=(L(x + 1.15 - .45 * e, -.30, z + .10), L(x, 0, z)), jury=(L(3.75, -.35, .62), L(5.12, .95, .22))).get(c)
        if eye is not None:
            v = eye[1] - eye[0]; D = np.linalg.norm(v); cam = L(*eye[1], np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2] / D)), D)
        else:
            Z = L(x + .08, y, z - .02, 78, -6, .85); W = L(.95, .4, .75, 90, -13, 6.6)
            cam = dict(zoomin=W + (Z - W) * e, start=L(x + .10, y, z - .02, 78 - 14 * e, -7, .85 + .25 * e), side=L(x + .12, y, z - .03, 84, -9, 1.15),
                       slow=L(x + .05, y, z - .05, 62 + 56 * e, -12 + 4 * e, 1.25 - .35 * np.sin(np.pi * u)), roll=L(x + .1 - .1 * e, y, z - .02 + .04 * e, 118 + 32 * e, -14 - 14 * e, 1.05 + .15 * e), wide=L(x + .25, .15, z - .15, 88 + 12 * e, -12 - 14 * e, 2.2), end=L(1.5, .4, .8, 90, -13, 7.4))[c]
        free.lookat[:], free.azimuth, free.elevation, free.distance = cam[:3], cam[3], cam[4], cam[5]
        return A.render(ren, d, free)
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

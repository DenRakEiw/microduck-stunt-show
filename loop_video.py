"""Video vom brennenden Looping mit mehreren Kameras und synthetischem Ton.

    python loop_video.py assets/stunt/loop_run.npz --stills
    python loop_video.py assets/stunt/loop_run.npz --part 0 4      # Teile 0..3, danach ohne --part zusammenbauen
"""
import argparse
import glob
import os
import subprocess

import mujoco
import numpy as np

import loop_arena as A
import loop_ride as R
import stunt_sound as SS
from pool_video import pose
from stunt_arena import CrowdAnimator

SR, TAU, DT = SS.SR, 2 * np.pi, R.DT


def record(npz):
    f = dict(np.load(npz)); lp = R.shape(f); R.setup(lp); r = R.full(f); Q, s = r["Q"], np.array([q[0] for q in r["LOG"]]); print(R.fmt(r))
    Q, s = Q[:len(s)], s[:len(Q)]; sl = R._W["sl"]; at = lambda x: DT * int(np.argmax(s > x)); lp = R._W["lp"]
    return Q, s, lp, dict(drop=at(-2.62), loop=at(.05), top=at(sl / 2), out=at(sl), pit=at(sl + R.PIT), T=(len(Q) - 1) * DT)


def edit_plan(ev, fps, slow):
    """(Laufzeit, Kamera, Fortschritt der Einstellung 0..1) je Bild."""
    s, P = 1. / fps, []

    def shot(cam, a, b, speed=1., hold=0.):
        a, b = max(0, a), min(ev["T"], b); T = list(np.arange(a, b, s * speed)) + [b] * int(hold * fps)
        P.extend((t, cam, i / max(1, len(T) - 1)) for i, t in enumerate(T))
    D, L, M, O, G, T = (ev[k] for k in ("drop", "loop", "top", "out", "pit", "T")); T = min(T, G + 1.1)
    shot("zoomin", 0, 0, hold=1.9)
    shot("start", max(0, D - .75), L - .55, .9)
    shot("side", L - .55, L - .04, .75)
    shot("loop", L - .04, M, slow); shot("freeze", M, M, hold=1.7); shot("loop2", M, O + .05, slow)     # am Scheitel einfrieren und herumfahren
    shot("roll", O + .05, G + .8, .7)
    shot("jury", T, T, hold=1.1)
    ev["replay"] = len(P) / fps
    shot("chase", L - .45, O + .30, slow * 1.25)                                                    # Kamera faehrt mit durch den Looping
    shot("front", L - .20, O + .12, slow * 1.7)
    shot("skates", M - .16, M + .20, slow * .85)
    shot("wide", max(0, D - .25), T)                                                                 # alles in Echtzeit
    shot("end", T, T, hold=1.4)
    return P


def soundtrack(Q, plan, ev, fps, seed=21):
    rng = np.random.default_rng(seed); dur = len(plan) / fps; n = int(dur * SR); ts, tf = np.arange(n) / SR, np.arange(len(plan)) / fps
    run, cam = np.array([p[0] for p in plan]), [p[1] for p in plan]; tq = np.arange(len(Q)) * DT; wn = rng.standard_normal(n)
    r = np.interp(ts, tf, run); rate = np.interp(ts, tf, np.append(np.clip(np.diff(run), 0, None), 0) * fps)
    v = SS.smooth(np.interp(r, tq, np.linalg.norm(np.gradient(Q[:, :3], DT, axis=0), axis=1)) * np.clip(rate * 1.6, 0, 1), .03)
    lev = SS.smooth(np.interp(ts, tf, [dict(zoomin=.3, jury=.1, wide=.6, end=.2, skates=1.3, chase=1.2).get(c, 1) for c in cam]), .03)
    fire = SS.smooth(np.interp(ts, tf, [dict(zoomin=.4, start=.25, side=.5, jury=.4, roll=.5, wide=.6, end=.5, freeze=1.).get(c, 1) for c in cam]), .08)
    shows = lambda t: [float(tf[k]) for k in np.where((run[:-1] < t) & (run[1:] >= t))[0]]
    fx, ducks, music = SS.Track(n), SS.Track(n), SS.Track(n)
    fx.add(0, (r < ev["pit"]) * lev * (.6 * SS.filt(wn, "bandpass", [120, 800]) * np.minimum(v, 4) + .18 * SS.filt(wn, "bandpass", [900, 4200]) * np.minimum(v, 4) ** 1.3), .34)
    fl = SS.filt(rng.standard_normal(n), "bandpass", [70, 420]) * (1 + .5 * SS.smooth(rng.standard_normal(n), .05) * 20)
    cr = np.zeros(n); k = rng.integers(0, n, int(dur * 26)); cr[k] = rng.uniform(.3, 1, len(k)); cr = SS.filt(cr, "bandpass", [1200, 6000]) * 6
    fx.add(0, fire * (fl * .8 + cr), .34)                                                             # Feuer: Rauschen und Knistern
    for s in shows(ev["pit"] + .04):                                                                  # Popcorn: Plumps und Geprassel
        t = SS.ax(.8); fx.add(s, np.sin(TAU * 60 * t) * np.exp(-t * 10) + SS.filt(rng.standard_normal(len(t)), "lowpass", 700) * np.exp(-t * 7) * 1.6, .6)
        for _ in range(38):
            u = SS.ax(.035); f0 = rng.uniform(700, 2200); fx.add(s + rng.exponential(.22), np.sin(TAU * f0 * u) * np.exp(-u * 130), rng.uniform(.10, .30), rng.uniform(-.7, .7))
    star, q = SS.Personality(SS.ROBOT_SEED), SS.quack; ducks.add(1.1, q(star, .16, [(0, 260), (.04, 340), (.16, 250)], peak_dbfs=-3), .42)
    for a, b in zip(shows(ev["loop"]), shows(ev["out"])):                                              # ein langes Quaaak rauf und runter
        d = min(b - a, 4.5); ducks.add(a, q(star, d, [(0, 280), (.48 * d, 800), (.62 * d, 760), (d, 420)], ("bell", .05, .12), mods=dict(vibrato_rate_hz=7., vibrato_depth=.8), am_scale=.4, peak_dbfs=-3), .36)
    for s in shows(ev["pit"] + .1):
        ducks.add(s + .15, q(star, .4, [(0, 420), (.12, 760), (.4, 560)], peak_dbfs=-3), .48)
    hot, s0 = shows(ev["out"])[0], shows(ev["loop"])[0]
    for k in range(22):
        p = SS.Personality(1000 + 37 * k); calls = [SS.cheer(p, j, rng) for j in (0, 1, 2)]; t = rng.uniform(0, 1.2)
        while t < dur:
            j = 1. if t > hot else .3; ducks.add(t, calls[rng.choice(3)], .14 * j, -.8 + 1.6 * k / 21); t += rng.uniform(.6, 1.7) / (.3 + 1.2 * j)
    beat = 60 / 160
    SS.groove(music, 0., s0, s0 - 8 * beat, beat, rng, lead=False, gain=.8); SS.groove(music, hot, dur, hot, beat, rng, lead=True)
    mix = SS.reverb(ducks.x, rng, 1., .28) + SS.reverb(fx.x, rng, .7, .12) + .42 * music.x
    mix = np.stack([SS.filt(mix[:, c], "highpass", 32) for c in (0, 1)], 1); mix = np.tanh(.9 * mix / np.percentile(np.abs(mix), 99.7))
    mix *= np.minimum(1, ts / .02)[:, None] * np.clip((dur - ts) / .4, 0, 1)[:, None]
    return .56 * mix / np.abs(mix).max()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("--out", default="renders/loop/loop_ride.mp4"); ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--slow", type=float, default=.30); ap.add_argument("--stills", action="store_true"); ap.add_argument("--part", type=int, nargs=2); a = ap.parse_args()
    Q, S_, lp, ev = record(a.npz); plan = edit_plan(ev, a.fps, a.slow); base = os.path.splitext(a.out)[0]; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    print({k: round(v, 2) for k, v in ev.items()}, len(plan), "Bilder", round(len(plan) / a.fps, 1), "s")
    if a.part is None and not a.stills:
        import imageio_ffmpeg
        from scipy.io import wavfile
        wavfile.write(base + ".wav", SR, (soundtrack(Q, plan, ev, a.fps) * 32767).astype(np.int16)); parts = sorted(glob.glob(base + "_part*.mp4"))
        with open(base + ".txt", "w") as f:
            f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", base + ".txt", "-i", base + ".wav",
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.out], check=True)
        print("saved", a.out, len(parts), "Teile"); return
    spec, lp = A.build_spec(lp); m = spec.compile(); d = mujoco.MjData(m); nq = Q.shape[1]; crowd = CrowdAnimator(m); wheel = A.Ferris(m, crowd); lay = A.layout(lp); fire = A.LoopFire(m, lp, lay)
    d.ctrl[:] = R._W["u0"]; ren = mujoco.Renderer(m, 720, 1280, max_geom=20000); free = mujoco.MjvCamera(); free.type = mujoco.mjtCamera.mjCAMERA_FREE; p = lay["p"]; tq = np.arange(len(S_)) * DT
    mid, ex = lay["mid"], lay["exit"]; x1 = lay["pit"][1]; V = lambda *k: np.array(k, float)

    def frame(t, show, c, u):
        q = pose(Q, DT, t); x, y, z = q[:3]; e = u * u * (3 - 2 * u); wheel.apply(d, show)
        crowd.apply(d, show, 1. if t >= ev["top"] else .45, look_at=q[:3].copy()); d.qpos[:nq] = q
        fire.apply(show, jets=float(np.clip((t - ev["loop"]) / .15, 0, 1)) if c not in ("zoomin",) else 0.); mujoco.mj_forward(m, d)
        up = V(0, 0, 1); O = V(mid[0], mid[1], .55)
        if c == "chase":
            s = float(np.interp(t, tq, S_)); g = lambda A_, s_: np.array([np.interp(s_, p["s"], A_[:, k]) for k in range(3)])
            w = [np.mean([g(p[K], s - o + b) for b in (-.06, 0, .06)], 0) for K, o in (("P", .34), ("N", .34), ("N", .10))]; up = w[1] + w[2]; eye = w[0] + (.25 - .15 * float(np.clip((np.interp(s, p["s"], p["k"]) - 1.5) / 2.5, 0, 1))) * w[1]; aim = g(p["P"], s + .10) + .13 * g(p["N"], s + .10)
        else:
            W0, W1 = V(mid[0], -4.4, 1.35), V(mid[0] + .05, .5, .72); D1, D2 = V(x + .30, y - .80, z + .10), V(x + .06, y, z - .02)
            eye, aim = dict(zoomin=(W0 + (D1 - W0) * e, W1 + (D2 - W1) * e), start=(V(x + .30 - .75 * e, y - .80, z + .10 + .18 * e), V(x + .08, y, z - .02)), side=(V(x + .05, y - 1.15, z + .16), V(x + .12, y, z - .02)),
                            loop=(O + V(.10 - .25 * e, -1.45, .06), O + (V(x, y, z) - O) * .30), loop2=(O + V(-.15 + .45 * e, -1.45, .06), O + (V(x, y, z) - O) * .30),
                            freeze=(V(x, y, z) + .74 * V(np.sin(-.85 + 1.10 * e), -np.cos(-.85 + 1.10 * e), -.30 + .25 * e), V(x, y, z - .02)),
                            roll=(V(x + .45 - .25 * e, y - .95, z + .22 + .25 * e), V(x, y, z - .03)), jury=(V(x1 - .35, -1.0, .62), V(x1 + .5, .5, .16)),
                            front=(V(ex[0] + 1.0 - .35 * e, ex[1] - .62, .36), V(.55 * x + .45 * mid[0], .5 * y + .1, .5 * z + .22)), skates=(V(x - .05, y - .42, z - .10), V(x, y, z + .06)),
                            wide=(V(.65 * x + .35 * mid[0] - .1, -2.7, .95), V(.75 * x + .25 * mid[0], .3, .50)), end=(V(mid[0] + .7, -4.6 - .3 * e, 1.5), V(mid[0] + .35, .6, .75)))[c]
        v = aim - eye; D = np.linalg.norm(v); free.lookat[:], free.azimuth, free.elevation, free.distance = aim, np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2] / D)), D
        ren.update_scene(d, free)
        if c == "chase":                                                                              # Horizont rollt mit
            f = v / D; up = up - (up @ f) * f; up /= np.linalg.norm(up)
            for gl in ren.scene.camera:
                gl.pos[:], gl.forward[:], gl.up[:] = eye, f, up
        return A.glow(ren.render(), .45, 190)
    if a.stills:
        from PIL import Image
        o = Image.new("RGB", (1920, 1890))
        for k, i in enumerate(np.linspace(0, len(plan) - 1, 28).astype(int)):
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

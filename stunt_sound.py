"""Tonspur fuer das Stunt-Video, komplett synthetisch (keine Samples).

    python stunt_sound.py renders/stunt/preview_run.npz --video renders/stunt/stunt_preview.mp4 \
        --out renders/stunt/stunt_preview_sound.mp4

Enten: die Stimme des Roboters (quack.py), jede Ente im Publikum hat eine eigene Persoenlichkeit.
Rollen, Absprung und Landung folgen der aufgezeichneten Fahrt, auch in der Zeitlupe.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quack import ROBOT_SEED, SR, Personality, normalise, note, quack  # noqa: E402

TAU = 2 * np.pi


def edit_plan(X, dt, fps=50, slow=0.3):
    """Schnittliste [(Laufzeit, Kamera)], je Bild ein Eintrag; auch von render_stunt_video.py benutzt."""
    t_of = lambda x: dt * float(np.argmax(X > x)) if (X > x).any() else dt * (len(X) - 1)
    T = dt * (len(X) - 1)
    t0, t1, t2 = t_of(-0.35), t_of(-0.12), t_of(0.75)
    step = 1.0 / fps
    plan = [(0.0, "wide")] * int(1.0 * fps) + [(0.0, "start")] * int(0.8 * fps)
    plan += [(t, "start") for t in np.arange(0, t0 * 0.45, step)]
    plan += [(t, "chase") for t in np.arange(t0 * 0.45, t1, step)]
    plan += [(t, "slow") for t in np.arange(t1, t2, step * slow)]
    plan += [(t, "end") for t in np.arange(t2, T, step)]
    plan += [(T, "refs")] * int(1.3 * fps) + [(T, "crowd")] * int(1.3 * fps)
    # noch einmal komplett in Echtzeit aus der Totalen
    plan += [(t, "wide") for t in np.arange(0, T, step)]
    return plan


# ---------------------------------------------------------------- Werkzeuge
def filt(x, kind, hz, order=2):
    return sosfilt(butter(order, hz, kind, fs=SR, output="sos"), x)


def ax(dur):
    return np.arange(int(dur * SR)) / SR


def smooth(x, sec):
    k = max(1, int(sec * SR))
    return np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


class Track:
    def __init__(self, n):
        self.x = np.zeros((n, 2))

    def add(self, t, sig, gain=1.0, pan=0.0):
        i = int(round(t * SR))
        if i < 0:
            sig, i = sig[-i:], 0
        k = min(len(sig), len(self.x) - i)
        if k > 0:
            a = (pan + 1) * np.pi / 4
            self.x[i:i + k] += gain * sig[:k, None] * np.array([np.cos(a), np.sin(a)])


def reverb(x, rng, sec=1.1, wet=0.2):
    t = ax(sec)
    ir = rng.standard_normal((len(t), 2)) * np.exp(-6.0 * t / sec)[:, None]
    ir = np.stack([filt(ir[:, c], "bandpass", [250, 5000]) for c in (0, 1)], 1)
    ir /= np.sqrt((ir ** 2).sum(0))
    return x + wet * np.stack([fftconvolve(x[:, c], ir[:, c])[:len(x)] for c in (0, 1)], 1)


# ---------------------------------------------------------------- Enten
def cheer(p, kind, rng):
    """Ein Jubelruf im Tonumfang dieser Ente."""
    f = p.pitch_center_hz * rng.uniform(0.95, 1.1)
    if kind == 0:                                               # "Wak!"
        return quack(p, 0.20, [(0, f * 1.1), (0.03, f * 1.5), (0.20, f * 0.85)], peak_dbfs=-3)
    if kind == 1:                                               # "Wak-wak!"
        q = quack(p, 0.15, [(0, f * 1.2), (0.03, f * 1.6), (0.15, f)], peak_dbfs=-3)
        return np.concatenate([q, np.zeros(int(0.03 * SR)), q * 0.9])
    d = rng.uniform(0.5, 0.9)                                   # "Wuuuh!"
    return quack(p, d, [(0, f), (0.35 * d, f * 1.9), (0.7 * d, f * 1.8), (d, f * 1.2)],
                 ("bell", 0.05, 0.25), am_scale=0.5, peak_dbfs=-3)


# ---------------------------------------------------------------- Musik (eigenes Stueck, a-Moll)
def kick():
    t = ax(0.28)
    return np.sin(TAU * np.cumsum(45 + 130 * np.exp(-t * 38)) / SR) * np.exp(-t * 13)


def snare(rng):
    t = ax(0.2)
    return 0.7 * filt(rng.standard_normal(len(t)), "highpass", 1400) * np.exp(-t * 24) \
        + 0.6 * np.sin(TAU * 190 * t) * np.exp(-t * 32)


def hat(rng):
    t = ax(0.05)
    return filt(rng.standard_normal(len(t)), "highpass", 7500) * np.exp(-t * 85)


def bass(hz, dur):
    t = ax(dur)
    s = sum(np.sin(TAU * hz * k * t) / k for k in range(1, 13)) + 0.5 * np.sin(TAU * hz * 1.5 * t)
    return filt(np.tanh(2.2 * s), "lowpass", 1700) * np.minimum(1, t / 0.004) * np.clip((dur - t) / 0.02, 0, 1)


ROOTS = ["A1", "A1", "F1", "G1"]
RIFF = ["A4", None, "C5", "A4", "E5", None, "D5", "C5", "F4", "A4", "C5", None, "D5", "B4", "G4", "B4"]


def groove(out, a, b, anchor, beat, rng, lead, gain=1.0):
    """Schlagzeug, Bass und Entenmelodie von a bis b; `anchor` liegt auf der Eins."""
    star = Personality(ROBOT_SEED)
    e = beat / 2
    for i in range(int(np.ceil((a - anchor) / e - 1e-6)), int((b - anchor) / e) + 1):
        t = anchor + i * e
        if t >= b - 0.03:
            break
        if i % 4 == 0 or i % 8 == 3:
            out.add(t, kick(), 0.85 * gain)
        if i % 4 == 2:
            out.add(t, snare(rng), 0.5 * gain)
        out.add(t, hat(rng), 0.22 * gain, 0.3)
        root = note(ROOTS[(i // 4) % 4])
        out.add(t, bass(root * (2 if i % 4 == 3 else 1), min(e * 0.92, b - t)), 0.20 * gain)
        nn = RIFF[i % 16]
        if lead and nn:
            q = quack(star, e * 0.95, [(0, note(nn) * 0.94), (0.03, note(nn)), (e, note(nn))], ("bell", 0.008, 0.05),
                      mods=dict(vibrato_depth=0.1, jitter_depth=0.02, breath=0.02), am_scale=0.35, peak_dbfs=-3)
            out.add(t, q, 0.17 * gain, -0.25)


# ---------------------------------------------------------------- Tonspur
def soundtrack(Q, dt, fps=50, slow=0.3, seed=7):
    rng = np.random.default_rng(seed)
    X, Z = Q[:, 0], Q[:, 2]
    plan = edit_plan(X, dt, fps, slow)
    dur = len(plan) / fps
    n = int(dur * SR)
    ts = np.arange(n) / SR
    tf = np.arange(len(plan)) / fps
    run, cam = np.array([p[0] for p in plan]), [p[1] for p in plan]
    tq = np.arange(len(Q)) * dt
    speed = np.hypot(np.gradient(X, dt), np.gradient(Z, dt))

    # Ereignisse in der Fahrt: Raeder verlassen die Kante, erster harter Ruck nach oben = Aufsetzen
    t_lip = float(np.interp(0.0, X, tq))
    az = np.gradient(np.gradient(Z, dt), dt)
    cand = np.where((X > 0.35) & (X < 1.0))[0]
    land = cand[np.argmax(az[cand] > 0)] if (az[cand] > 0).any() else cand[-1]
    t_land = float(tq[land])

    def shows(t_ev):
        """Alle Stellen im Video, an denen die Laufzeit t_ev ueberschritten wird."""
        i = np.where((run[:-1] < t_ev) & (run[1:] >= t_ev))[0]
        return [float(tf[k] + (t_ev - run[k]) / (run[k + 1] - run[k]) / fps) for k in i]

    lips, lands = shows(t_lip), shows(t_land)
    first = lambda c: cam.index(c) / fps
    s0, refs, crowd_t = first("slow"), first("refs"), first("crowd")
    again = refs + 2.6
    go = float(tf[np.argmax(run > 0)])

    near = dict(wide=0.45, start=0.75, chase=1.0, slow=1.0, end=1.0, refs=0.0, crowd=0.0)
    lev = smooth(np.interp(ts, tf, [near[c] for c in cam]), 0.03)
    rate = np.interp(ts, tf, np.append(np.clip(np.diff(run), 0, None), 0) * fps)
    is_slow = smooth(np.interp(ts, tf, [float(c == "slow") for c in cam]), 0.06)
    r = np.interp(ts, tf, run)
    v = np.interp(r, tq, speed) * np.clip(rate, 0, 1)            # sichtbare Geschwindigkeit
    ground = smooth(((r < t_lip) | (r > t_land)).astype(float), 0.01)

    fx, ducks, music = Track(n), Track(n), Track(n)

    # Rollen: Rauschen und Radton, beide mit der Geschwindigkeit; Klacken an den Plattenfugen
    wn = rng.standard_normal(n)
    low, high = filt(wn, "bandpass", [120, 700]), filt(wn, "bandpass", [900, 4200])
    vv = smooth(v, 0.02)
    hum = np.sin(np.cumsum(TAU * (70 + 150 * vv) / SR)) * (0.7 + 0.3 * np.sin(np.cumsum(TAU * 21 * vv / SR)))
    fx.add(0, ground * lev * (0.55 * low * np.minimum(vv, 3) + 0.16 * high * vv ** 1.3 + 0.05 * hum * np.minimum(vv, 2)), 0.5)
    for t_ev in np.interp(np.arange(X[0] + 0.2, X[-1], 0.2), X, tq):
        if t_lip - 0.02 < t_ev < t_land + 0.05:
            continue
        for s in shows(t_ev):
            t = ax(0.05)
            fx.add(s, np.sin(TAU * 420 * t) * np.exp(-t * 110) + 0.4 * rng.standard_normal(len(t)) * np.exp(-t * 300),
                   0.16 * float(np.interp(s, ts, lev)))

    # Feuer: Grollen und Knistern, dazu die beiden Flammensaeulen beim Sprung
    fl = dict(wide=0.35, start=0.25, chase=0.5, slow=1.0, end=0.4, refs=0.12, crowd=0.12)
    flame = smooth(np.interp(ts, tf, [fl[c] for c in cam]), 0.06)
    x_now = np.interp(r, tq, X)
    jets = np.interp(x_now, [-0.35, 0.05, 0.6, 1.0], [0, 1, 1, 0]) * (lev > 0.05)
    jets = smooth(jets, 0.05)
    for pan in (-0.6, 0.6):
        w = rng.standard_normal(n)
        flick = 0.7 + 0.3 * normalise(smooth(rng.standard_normal(n), 0.03), 0)
        fx.add(0, flame * flick * filt(w, "bandpass", [60, 420]), 0.17, pan)
        fx.add(0, jets * (0.5 + 0.5 * flame) * filt(w, "bandpass", [180, 2600]) * (1 - 0.45 * is_slow), 0.13, pan)
        pops = (rng.random(n) < 22.0 / SR) * rng.uniform(0.2, 1, n)
        t = ax(0.012)
        fx.add(0, flame * fftconvolve(pops, np.exp(-t * 700) * rng.standard_normal(len(t)))[:n], 0.28, pan)

    # Startampel: drei Toene, dann hoch
    for k in range(4):
        t = ax(0.10 if k < 3 else 0.32)
        s = np.sign(np.sin(TAU * (523 if k < 3 else 1046) * t)) * np.exp(-t * (18 if k < 3 else 8))
        fx.add(go - (3 - k) * 0.4, filt(s, "lowpass", 4000), 0.13)

    # Absprung (Zischen), Landung (Bums und Raederklackern)
    for s in lips:
        sl = float(np.interp(s, ts, is_slow)) > 0.5
        d = (t_land - t_lip) / (slow if sl else 1.0)
        t = ax(d)
        sw = filt(rng.standard_normal(len(t)), "bandpass", [300, 1500 if sl else 3000]) * np.sin(np.pi * t / d) ** 2
        fx.add(s, sw, 0.26 if sl else 0.20)
    for s in lands:
        t = ax(0.45)
        fx.add(s, np.sin(TAU * np.cumsum(48 + 90 * np.exp(-t * 22)) / SR) * np.exp(-t * 9)
               + 0.5 * filt(rng.standard_normal(len(t)), "lowpass", 1800) * np.exp(-t * 38), 0.8 if s == lands[0] else 0.5)
        for k in range(4):
            c = ax(0.04)
            fx.add(s + 0.02 + 0.035 * k, np.sin(TAU * (900 + 170 * k) * c) * np.exp(-c * 130), 0.16, 0.2)

    # Der Star: Startruf, langes "Wiiiiih" im Flug, stolzer Ruf nach der Landung
    star = Personality(ROBOT_SEED)
    ducks.add(go - 0.62, quack(star, 0.16, [(0, 260), (0.04, 340), (0.16, 250)], peak_dbfs=-3), 0.40)
    ducks.add(go + 0.02, quack(star, 0.34, [(0, 280), (0.10, 470), (0.34, 390)], peak_dbfs=-3), 0.48)
    for s, e in zip(lips, lands):
        d = e - s
        ducks.add(s, quack(star, d, [(0, 300), (0.45 * d, 720), (0.75 * d, 700), (d, 430)], ("bell", 0.05, 0.12),
                           mods=dict(vibrato_rate_hz=7.0, vibrato_depth=0.8), am_scale=0.4, peak_dbfs=-3), 0.42)
        ducks.add(e + 0.22, quack(star, 0.17, [(0, 380), (0.04, 540), (0.17, 400)], peak_dbfs=-3), 0.45)
        ducks.add(e + 0.42, quack(star, 0.32, [(0, 420), (0.10, 680), (0.32, 520)], peak_dbfs=-3), 0.45)

    # Publikum: 44 eigene Stimmen; je naeher am Sprung, desto lauter und dichter
    joy = np.interp(x_now, [X[0], -0.6, 0.0, 0.5], [0.12, 0.35, 0.55, 1.0])
    hush = 1 - 0.75 * is_slow
    for s in lands[:1]:
        hush[(ts > s)] = 1.0                                    # ab dem Aufsetzen bricht der Jubel los
    lvl = dict(wide=0.8, start=0.7, chase=0.7, slow=0.7, end=0.9, refs=0.75, crowd=1.5)
    cl = smooth(np.interp(ts, tf, [lvl[c] for c in cam]), 0.05)
    for k in range(44):
        p = Personality(1000 + 37 * k)
        calls = [cheer(p, kind, rng) for kind in (0, 1, 2)]
        pan, t = -0.85 + 1.7 * (k % 15) / 14, rng.uniform(0, 1.2)
        while t < dur:
            i = min(int(t * SR), n - 1)
            j = joy[i] * hush[i]
            kind = rng.choice(3, p=[0.55, 0.3, 0.15] if j < 0.5 else [0.3, 0.3, 0.4])
            ducks.add(t, calls[kind], 0.135 * (0.35 + 0.65 * j) * hush[i] * cl[i] * rng.uniform(0.6, 1), pan)
            t += rng.uniform(0.5, 1.5) / (0.3 + 1.4 * j)

    # Jury: drei Tafeln, drei Glockentoene
    for k, nn in enumerate(("E5", "G#5", "B5")):
        t = ax(0.7)
        f = note(nn)
        fx.add(refs + 0.12 + 0.24 * k, sum(np.sin(TAU * f * h * t) * np.exp(-t * (5 + 3 * h)) / h for h in (1, 2, 3)),
               0.20, -0.4 + 0.4 * k)

    # Musik: bis zur Zeitlupe, dann Stille mit Herzschlag, Einsatz genau auf der Landung
    beat = 60 / 160
    groove(music, 0.0, s0, s0 - 8 * beat, beat, rng, lead=False, gain=0.75)
    for k in range(3):
        for o in (0, 0.13):
            s = s0 + 0.12 + 0.45 * k + o
            if s < lands[0] - 0.15:
                music.add(s, kick(), 0.42)
    groove(music, lands[0], dur, lands[0], beat, rng, lead=True)

    wet = reverb(ducks.x, rng, 1.0, 0.30) + reverb(fx.x, rng, 0.7, 0.10)
    duck_env = 1 - 0.35 * is_slow[:, None]
    mix = wet + 0.48 * music.x * duck_env
    mix = np.stack([filt(mix[:, c], "highpass", 32) for c in (0, 1)], 1)
    mix = np.tanh(0.9 * mix / np.percentile(np.abs(mix), 99.7))
    mix *= np.minimum(1, ts / 0.02)[:, None] * np.clip((dur - ts) / 0.30, 0, 1)[:, None]
    info = dict(dur=dur, go=go, slow=s0, lips=lips, lands=lands, refs=refs, crowd=crowd_t, replay=again)
    stems = dict(enten=ducks.x, effekte=fx.x, musik=0.48 * music.x * duck_env)
    rms = lambda y, a, b: round(float(20 * np.log10(np.sqrt((y[int(a * SR):int(b * SR)] ** 2).mean()) + 1e-9)), 1)
    parts = dict(start=(0, go), fahrt=(go, s0), zeitlupe=(s0 + 0.1, lands[0] - 0.05), landung=(lands[0], refs), jury=(refs, again))
    for k, y in dict(stems, mix=mix).items():
        print(f"{k:8s}", {q: rms(y, *ab) for q, ab in parts.items()})
    return 0.56 * mix / np.abs(mix).max(), info


if __name__ == "__main__":
    import imageio_ffmpeg
    from scipy.io import wavfile
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--slow", type=float, default=0.3)
    a = ap.parse_args()
    z = np.load(a.npz)
    Q = np.vstack([z["Q"][:1], z["Q"]])                          # wie im Renderer: Startpose davor
    x, info = soundtrack(Q, float(z["dt"]), a.fps, a.slow)
    print({k: np.round(v, 2).tolist() for k, v in info.items()})
    wav = os.path.splitext(a.out)[0] + ".wav"
    wavfile.write(wav, SR, (x * 32767).astype(np.int16))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", a.video, "-i", wav, "-map", "0:v",
                    "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.out], check=True)
    print("saved", a.out)

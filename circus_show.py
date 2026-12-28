"""Die drei Nummern des Piraten-Zirkus, je als ein gemeinsames Modell mit zwei Enten und vier Schaukeln.

solo     Ente a fliegt, Ente b wartet im gebremsten Korb
duo      beide fliegen gleichzeitig aneinander vorbei (Bahnen GY auseinander)
outtake  "Probe, Tag 1": beide auf derselben Bahn, noch ohne Fangkoerbe -> BONK -> Wasser
    python circus_show.py solo|duo|outtake      # rechnen, Verlauf ausgeben (ohne Angabe: duo)
"""
import math
import os
import sys

import mujoco
import numpy as np

import basket_check as B
import circus_run as C

RUN, GY, WZ, DT = "assets/stunt/circus_run.npz", .50, -2.50, C.DT
RZ = np.diag([-1., -1., 1.])


def bare(mode, h):
    y = 0. if mode == "outtake" else GY; root = mujoco.MjSpec(); root.option.timestep = .002; wb = root.worldbody
    root.attach(B.build(C.LIP), prefix="a_", frame=wb.add_frame()); root.attach(B.build(C.LIP), prefix="b_", frame=wb.add_frame(pos=[h["D"], y, 0], quat=[0, 0, 0, 1])); m = root.compile(); m.actuator_forcerange[:] = [-.6, .6]
    m.body_pos[m.body("a_barB").id] = [h["D"], 0, h["dz"]]; m.body_pos[m.body("b_barB").id] = [0, y, h["dz"]]
    if mode == "outtake":                                                                  # Fangkoerbe sind noch nicht geliefert
        m.body_pos[m.body("a_barB").id, 1] = m.body_pos[m.body("b_barB").id, 1] = 60.
    return m, y


def water(m, d, ducks, rho=1.35, drag=(5., .02)):
    for b in ducks:
        s = float(np.clip((WZ + .03 - d.xipos[b][2]) / .06, 0, 1)); d.xfrc_applied[b] = 0
        if s > 0:
            v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, b, v, 0); M = m.body_mass[b]; d.xfrc_applied[b, :3] = -s * M * drag[0] * v[3:] * (1 + .8 * np.linalg.norm(v[3:])); d.xfrc_applied[b, 2] += s * M * 9.81 * rho; d.xfrc_applied[b, 3:] = -s * drag[1] * M * v[:3]


def play(mode, noise=None, T=None, late=0.):
    """late: Ente b ist so viel spaeter dran (nur outtake)."""
    if "st" not in C.W:
        C.setup()
    W = C.W; h, P = C.split(np.load(RUN)["p"]); m, gy = bare(mode, h); d = mujoco.MjData(m); n1, v1, u1 = m.nq // 2, m.nv // 2, m.nu // 2; a, v = W["a"], W["v"]; t0 = W["t0"]; ln = []; g = np.zeros((2, 3)) if noise is None else np.random.default_rng(noise).uniform(-1, 1, (2, 3))
    for i, k in enumerate("ab"):
        j, jb = m.joint(k + "_barA"), m.joint(k + "_barB"); d.qpos[i * n1:(i + 1) * n1] = W["q"]; m.jnt_range[j.id] = [-2.2, 2.2]; aB = 0. if mode == "outtake" else h["aB"] + math.radians(.5) * g[i, 2]; d.qpos[jb.qposadr[0]] = aB
        ln.append(dict(k=k, qA=j.qposadr[0], vA=j.dofadr[0], jA=j.id, qB=jb.qposadr[0], vB=jb.dofadr[0], aB=aB, tB=1e9 if mode == "outtake" else h["tB"] + .003 * g[i, 1], tau=h["tau"] * (1 + .01 * g[i, 0]), t0=None, old=0., ts=None, tout=None, tin=None, wait=(mode == "solo" and k == "b"), tb=m.body(k + "_F_trunk_base").id, bA=m.body(k + "_barA").id, bB=m.body(k + "_barB").id))
        ln[i]["duck"] = [b for b in range(1, m.nbody) if m.body_rootid[b] == m.body_rootid[ln[i]["tb"]]]
        if i:
            o = np.zeros(4); mujoco.mju_mulQuat(o, np.array([0., 0, 0, 1]), W["q"][a + 3:a + 7]); d.qpos[n1 + a:n1 + a + 3] = [h["D"], gy, 0] + RZ @ W["q"][a:a + 3]; d.qpos[n1 + a + 3:n1 + a + 7] = o
    ev = dict(cross=None, bonk=None, splash=[None, None], h=h, vrel=0.); near = 9.; touch = 0; Q = []; owner = {b: i for i, l in enumerate(ln) for b in l["duck"]}; T = T or t0 + (4.2 if mode != "outtake" else 5.4); swing = {l["bA"]: i for i, l in enumerate(ln)} | {l["bB"]: i for i, l in enumerate(ln)}; mujoco.mj_forward(m, d)
    for _ in range(int(T / DT)):
        Q.append(d.qpos.copy()); t = d.time; w0 = [l["vA"] for l in ln]
        for i, l in enumerate(ln):
            s = -1. if l["t0"] is None else t - l["t0"]; u = C.pose_at(P, max(0, s)); act = W["act"]; j = l["tin"]; b = ev["bonk"]
            if l["wait"]:
                u = B.ctrl(B.CROUCH); u[act["head_yaw"]] = .5 * math.sin(1.3 * t)
            elif b is not None and t > b + .04:                                             # nach dem Zusammenstoss zappeln, im Wasser matt
                sp = ev["splash"][i]; w = 1. if sp is None else .5 * math.exp(-.5 * (t - sp)) + .12; u = B.ctrl(np.zeros(5))
                for c, n in enumerate(("hip_pitch", "knee")):
                    u[act["left_" + n]] += w * .9 * math.sin(17 * t + c + i); u[act["right_" + n]] += w * .9 * math.sin(17 * t + 1.3 * c + .4 + i)
            elif j is not None and t > j + .9:                                              # im Korb umschauen und strampeln
                w = min(1, (t - j - .9) / .3); u = B.ctrl(np.array([.35 * math.sin(9 * t + i), .7, .7 + .3 * math.sin(9 * t + 1), -.5, -.2]) * w + B.CROUCH * (1 - w)); u[act["head_yaw"]] = .5 * w * math.sin(5 * t + i)
            d.ctrl[i * u1:(i + 1) * u1] = u
        for _ in range(10):
            t = d.time
            for i, l in enumerate(ln):
                q, w = d.qpos[l["qA"]], d.qvel[l["vA"]]
                if l["wait"] or (i and t < late):
                    d.qpos[l["qA"]] = d.qvel[l["vA"]] = 0
                elif l["t0"] is None:
                    d.qfrc_applied[l["vA"]] = C.pump(q, w)
                else:
                    if l["ts"] is None and q <= -h["stop"] + .02:
                        l["ts"] = t
                    d.qfrc_applied[l["vA"]] = -l["tau"] if l["ts"] is None else 0.
                if l["t0"] is None or t < l["t0"] + l["tB"]:
                    d.qpos[l["qB"]], d.qvel[l["vB"]] = l["aB"], 0
            if mode == "outtake":
                water(m, d, ln[0]["duck"] + ln[1]["duck"])
            pre = [d.cvel[l["tb"]][3:].copy() for l in ln]; mujoco.mj_step(m, d)
            for k in range(d.ncon):
                x, y = (int(m.geom_bodyid[e]) for e in d.contact[k].geom)
                if x in owner and y in owner and owner[x] != owner[y] and ev["bonk"] is None:
                    ev["bonk"], ev["at"], ev["vrel"] = d.time, d.contact[k].pos.copy(), float(np.linalg.norm(pre[0] - pre[1]))
                sx, sy = swing.get(x, owner.get(x)), swing.get(y, owner.get(y)); touch += sx is not None and sy is not None and sx != sy
        for i, l in enumerate(ln):
            if l["t0"] is None and not l["wait"] and l["old"] > 0 >= d.qvel[l["vA"]] and d.qpos[l["qA"]] > C.BACK - math.radians(3):
                l["t0"] = d.time; m.jnt_range[l["jA"]] = [-h["stop"], 2.2]                      # Anschlag einrasten
            l["old"] = d.qvel[l["vA"]]; c = d.subtree_com[l["tb"]]; o = d.xpos[l["bA"]]; e = d.xmat[l["bA"]].reshape(3, 3).T @ (c - o)
            if l["tout"] is None and (e[2] > -C.L + B.A_IN[2] + .05 or e[0] > B.A_IN[0] + .03):
                l["tout"] = d.time
            f = d.xmat[l["bB"]].reshape(3, 3).T @ (c - d.xpos[l["bB"]]) + [0, 0, C.L]; l["in"] = bool(abs(f[0]) < B.B_IN[0] and abs(f[1]) < B.B_IN[1] and -.01 < f[2] < B.B_IN[2])
            if l["tin"] is None and l["tout"] is not None and l["in"]:
                l["tin"] = d.time
            if ev["splash"][i] is None and c[2] < WZ + .05:
                ev["splash"][i], ev[f"sp{i}"] = d.time, c.copy()
        e = float(np.linalg.norm(d.subtree_com[ln[0]["tb"]] - d.subtree_com[ln[1]["tb"]]))
        if e < near and ln[0]["tout"] is not None:
            near, ev["cross"] = e, d.time
        if not np.isfinite(d.qpos).all():
            break
    ev.update(near=near, touch=touch, t0=t0, T=(len(Q) - 1) * DT, gy=gy, lanes=[{k: l[k] for k in ("t0", "ts", "tout", "tin", "in")} for l in ln]); return np.array(Q), ev, m


def show(mode, ev):
    f = lambda x: "-" if x is None else "%.2f" % x; print(mode, "|", " | ".join(f"{k}: Anschlag {f(l['ts'])} raus {f(l['tout'])} rein {f(l['tin'])} im Korb {l['in']}" for k, l in zip("ab", ev["lanes"])), "| Naechster Abstand %.2f m bei %s, fremde Beruehrungen %d, BONK %s mit %.1f m/s, Platsch %s" % (ev["near"], f(ev["cross"]), ev["touch"], f(ev["bonk"]), ev["vrel"], [f(x) for x in ev["splash"]]), flush=True)


if __name__ == "__main__":
    os.makedirs("renders/circus", exist_ok=True); mode = sys.argv[1] if len(sys.argv) > 1 else "duo"; Q, ev, m = play(mode); show(mode, ev)
    if mode == "duo":
        print("duo mit Stoerung: beide im Korb", sum(all(l["in"] for l in play("duo", noise=i)[1]["lanes"]) for i in range(12)), "/ 12")
    if mode == "outtake":
        for late in (.02, .04):
            q, e, _ = play(mode, late=late); show(f"outtake +{late}", e)
    from PIL import Image
    if mode == "outtake":
        d = mujoco.MjData(m); r = mujoco.Renderer(m, 360, 480); c = mujoco.MjvCamera(); c.azimuth, c.elevation = 90, -8; ims = []
        for t in list(ev["bonk"] + np.array([-.12, -.04, 0, .04, .10, .2])) + [ev["splash"][0] - .1, ev["splash"][0] + 1, ev["T"]]:
            d.qpos[:] = Q[min(len(Q) - 1, int(t / DT))]; mujoco.mj_forward(m, d); p = [m.body(k + "_F_trunk_base").id for k in "ab"]; c.lookat[:] = (d.subtree_com[p[0]] + d.subtree_com[p[1]]) / 2; c.distance = 1.5; r.update_scene(d, c); ims.append(r.render().copy())
        Image.fromarray(np.vstack([np.hstack(ims[i:i + 3]) for i in (0, 3, 6)])).save("renders/circus/bonk.png")

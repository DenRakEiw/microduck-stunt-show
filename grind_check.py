"""Passt eine Grindstange zwischen die Raeder? Ausmessen und quer rutschen lassen.

    python grind_check.py
Die Ente steht quer auf der Stange (Stange laengs y, Skates laengs x) und rutscht
mit Anfangstempo in +y. Die Servos halten nur die Standpose, kein Balance-Regler.
Der Skaterahmen hat im Modell keine Kollision; hier bekommt er einen flachen Quader.
"""
import mujoco
import numpy as np

import stunt_track as S

ARENA = 1


def measure():
    m = S.roller_spec().compile()
    d = mujoco.MjData(m)
    d.qpos[:], _ = S.stand_pose()
    mujoco.mj_forward(m, d)
    b = m.body("ankle_l_v1").id
    tri = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_dataid[g] >= 0:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            tri.append(v[m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]])
    tri = np.concatenate(tri)
    w = [d.geom_xpos[g] for g in S.wheel_geoms(m) if d.geom_xpos[g][1] > 0]
    xs = sorted(float(p[0]) for p in w)
    r = 0.015
    ground = float(w[0][2]) - r
    mid = sum(xs) / 2

    def under(x):                       # tiefster Punkt des Rahmens ueber alle y bei diesem x
        z = 9.0
        for a, c in ((0, 1), (1, 2), (2, 0)):
            p, q = tri[:, a], tri[:, c]
            s = (x - p[:, 0]) / np.where(abs(q[:, 0] - p[:, 0]) < 1e-12, 1e-12, q[:, 0] - p[:, 0])
            ok = (s >= 0) & (s <= 1)
            if ok.any():
                z = min(z, float((p[:, 2] + s * (q[:, 2] - p[:, 2]))[ok].min()))
        return z - ground
    prof = [(dx, under(mid + dx)) for dx in np.arange(-0.016, 0.0161, 0.004)]
    return dict(mid=mid, ground=ground, gap=xs[1] - xs[0] - 2 * r, prof=prof, frame=float(dict((round(a, 3), b) for a, b in prof)[0.0]))


def slide(M, rail_r, v, mu, seconds=0.6, dx=0.0, lean=0.0):
    """Zeit bis zum Kippen (> 30 Grad) und Rutschweg."""
    spec = S.roller_spec()
    for side in ("l", "r"):
        a = spec.body(f"ankle_{side}_v1")
        m0 = spec.compile(); d0 = mujoco.MjData(m0); d0.qpos[:], ctrl = S.stand_pose(); mujoco.mj_forward(m0, d0)
        bid = m0.body(f"ankle_{side}_v1").id
        R, p = d0.xmat[bid].reshape(3, 3), d0.xpos[bid]
        y = 0.0405 if side == "l" else -0.0407
        c = R.T @ (np.array([M["mid"], y, M["ground"] + M["frame"] + 0.004]) - p)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, R.T.flatten())
        a.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.016, 0.007, 0.004], pos=c, quat=q, contype=1, conaffinity=1,
                   density=0, friction=[mu, 0.001, 0.0001], name=f"grind_{side}")
    top = 0.5
    spec.worldbody.add_geom(name="rail", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[M["mid"], -0.5, top - rail_r, M["mid"], 3, top - rail_r],
                            size=[rail_r, 0, 0], contype=1, conaffinity=1, friction=[mu, 0.001, 0.0001])
    m = spec.compile(); d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = S.stand_pose()
    d.qpos[2] += top - (M["ground"] + M["frame"]) + 0.0005
    d.qpos[0] += dx
    d.qvel[1] = v
    d.qvel[4] = lean
    y0, tip, hit = d.qpos[1], None, set()
    for i in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        for k in range(d.ncon):
            for g in d.contact[k].geom:
                hit.add(m.geom(g).name or m.body(m.geom_bodyid[g]).name)
        if np.degrees(np.arccos(np.clip(d.xmat[m.body("trunk_base").id][8], -1, 1))) > 30:
            tip = d.time
            break
    return tip, d.qpos[1] - y0, d.qvel[1], hit


if __name__ == "__main__":
    M = measure()
    print(f"Radluecke {M['gap'] * 1000:.1f} mm, Rahmen in der Mitte {M['frame'] * 1000:.1f} mm ueber dem Boden")
    print("Profil (mm ab Mitte: Hoehe):", [(round(a * 1000), round(b * 1000, 1)) for a, b in M["prof"]])
    for r in (0.006, 0.008, 0.010, 0.012):
        for mu in (0.15, 0.4):
            t, s, v, hit = slide(M, r, 2.0, mu)
            print(f"Stange {r * 2000:.0f} mm, Reibung {mu}: kippt nach {t if t else '>0.6'} s, Weg {s:.2f} m, Resttempo {v:.2f} m/s, Kontakte {sorted(hit)}")
    for dx in (-0.006, 0.006):
        t, s, v, _ = slide(M, 0.008, 2.0, 0.15, dx=dx)
        print(f"  {dx * 1000:+.0f} mm neben der Mitte: kippt nach {t if t else '>0.6'} s, Weg {s:.2f} m")

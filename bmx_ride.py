"""Microduck auf dem Mini-BMX: Physikmodell und Fahrversuche (CPU).

Die Fuesse stecken in Pedalriemen, der Kopf zwischen den Polstern der Schnabelgabel, der Rumpf liegt nur auf dem Sattel.
Gelenkt wird allein mit dem Kopf (head_yaw). Reifen, Sattel und Gabel sind echte Kontakte.
    python bmx_ride.py flat [v]       # Geradeausfahrt mit und ohne Lenkregler
    python bmx_ride.py export         # Fahrhaltung fuer Blender nach renders/bmx/duck
"""
import glob
import math
import os
import sys

import mujoco
import numpy as np

import arena
import bmx_fit as F

R, BB, HTA = F.R, F.BB, F.HTA; AX = np.array([-math.cos(HTA), 0, math.sin(HTA)]); T = mujoco.mjtGeom; LEVEL = 0.; SHOCK = dict(k=1000., d=1.5, travel=.028, pre=6.)       # Federgabel: N/m, Ns/m, Federweg, Vorspannung in N
RGBA = dict(paint=(1., .27, .06, 1), chrome=(.80, .82, .86, 1), black=(.06, .06, .07, 1), rubber=(.07, .07, .08, 1), gum=(.80, .55, .30, 1), yellow=(1., .78, .10, 1), teal=(.02, .72, .76, 1), steel=(.45, .46, .50, 1), white=(.95, .95, .93, 1))


def slider(k, H):
    """Tauchrohre der Federgabel mit dem Vorderrad."""
    P = (np.array([F.FRONT, 0, R]) - H).tolist()
    if not SHOCK["k"]:
        return k.add_body(name="bmx_front", pos=P)
    s = k.add_body(name="bmx_slider", pos=P); s.mass, s.ipos, s.inertia, s.explicitinertial = .012, [0, 0, .02], [3e-6, 3e-6, 3e-6], 1
    s.add_joint(name="bmx_slider", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=AX.tolist(), range=[0, SHOCK["travel"]], limited=1, stiffness=SHOCK["k"], springref=-SHOCK["pre"] / SHOCK["k"], damping=SHOCK["d"], solref_limit=[.006, 1]); return s.add_body(name="bmx_front")


def add_bike(spec, look=True):
    wb = spec.worldbody; f = wb.add_body(name="bmx", pos=[0, 0, 0]); f.add_freejoint(name="bmx"); mass = dict(frame=.085, fork=.040, front=.060, rear=.062, crank=.012, pedal=.004)
    H = np.array([F.steer_x(.13), 0, .13]); k = f.add_body(name="bmx_fork", pos=H.tolist()); k.add_joint(name="bmx_steer", type=mujoco.mjtJoint.mjJNT_HINGE, axis=AX.tolist(), range=[-.6, .6], limited=1, stiffness=.02, damping=1e-3, armature=1e-6)
    W = dict(rear=f.add_body(name="bmx_rear", pos=[F.REAR, 0, R]), front=slider(k, H)); c = f.add_body(name="bmx_crank", pos=[0, 0, BB]); c.add_joint(name="bmx_crank", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=2e-5, armature=1e-6); P = {}
    for s, y in (("left", 1), ("right", -1)):
        p = P[s] = c.add_body(name="bmx_ped_" + s, pos=[y * F.CRANK, y * F.PED_Y, 0]); p.add_joint(name="bmx_ped_" + s, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=2e-5, armature=1e-6)

    def inert(b, m, pos, I): b.mass, b.ipos, b.inertia, b.explicitinertial = m, pos, I, 1
    inert(f, mass["frame"], [.012, 0, .080], [4e-5, 1.4e-4, 1.2e-4]); inert(k, mass["fork"], (np.array([.105, 0, .165]) - H).tolist(), [8e-5, 6e-5, 4e-5]); inert(c, mass["crank"], [0, 0, 0], [6e-6, 4e-6, 6e-6])
    for n in ("front", "rear"):
        I = mass[n] * .041 ** 2; inert(W[n], mass[n], [0, 0, 0], [I / 2, I, I / 2]); W[n].add_joint(name="bmx_" + n, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=1e-6)
        W[n].add_geom(name="bmx_tire_" + n, type=T.mjGEOM_ELLIPSOID, size=[R, .0125, R], friction=[1.1, .002, .00005], condim=4, contype=8, conaffinity=0, group=4, density=0, solref=[.008, 1], priority=1)
    for s in P:
        inert(P[s], mass["pedal"], [0, 0, 0], [5e-7, 5e-7, 5e-7])
    soft = dict(group=4, density=0, contype=4, conaffinity=0, condim=4, solref=[.006, 1], priority=1)
    f.add_geom(name="bmx_seat", type=T.mjGEOM_BOX, size=[.026, .016, .004], pos=[-.0075, 0, .1046], quat=arena.qy(F.TILT), friction=[1., .01, .001], **soft)
    for y in (-1, 1):
        k.add_geom(name=f"bmx_pad_{y}", type=T.mjGEOM_BOX, size=[.013, .0025, .013], pos=(np.array([.112, y * .0479, .264]) - H).tolist(), friction=[.6, .005, .001], **soft)
    k.add_geom(name="bmx_chin", type=T.mjGEOM_CAPSULE, fromto=[*(np.array([.112, -.038, .2355]) - H), *(np.array([.112, .038, .2355]) - H)], size=[.0032, 0, 0], friction=[1., .01, .001], **soft)
    if look:
        B = dict(frame=[(f, np.zeros(3))], fork=[(k, -H)], slider=[(W["front"].parent, -np.array([F.FRONT, 0, R]))], front=[(W["front"], np.zeros(3))], rear=[(W["rear"], np.zeros(3))], crank=[(c, np.zeros(3))], pedal=[(P["left"], np.zeros(3)), (P["right"], np.zeros(3))])
        for n, q in RGBA.items():
            spec.add_material(name="bmx_" + n, rgba=list(q), specular=.9 if n in ("chrome", "steel", "paint", "teal") else .2, shininess=.8 if n in ("chrome", "paint", "teal") else .3, reflectance=0., emission=.12 if n in ("paint", "teal", "yellow", "white", "gum") else .05)
        for p in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "bmx", "*.obj"))):
            n = os.path.basename(p)[:-4]; part, mat = n.split("__"); spec.add_mesh(name="bmx_" + n, file=p, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            for b, o in B[part]:
                b.add_geom(type=T.mjGEOM_MESH, meshname="bmx_" + n, material="bmx_" + mat, pos=o.tolist(), contype=0, conaffinity=0, group=1, density=0)
    return f


def build(ground=True, look=False, decorate=None):
    spec = F.duck_spec(); spec.option.timestep = .002; spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; spec.option.impratio = 5; add_bike(spec, look); wb = spec.worldbody
    for b in ("trunk_base", "jaw_soft"):
        for g in spec.body(b).geoms:
            if g.contype or g.conaffinity:
                g.conaffinity |= 4
    if ground:
        wb.add_geom(name="floor", type=T.mjGEOM_PLANE, size=[0, 0, .05], conaffinity=9, contype=1, rgba=[.35, .38, .45, 1])
    if decorate:
        decorate(spec)
    for i, s in enumerate(("left", "right")):                                           # Pedalriemen: zwei Punkte halten die Sohle auf dem Pedal
        for x in (-.010, .010):
            e = spec.add_equality(name=f"strap_{s}_{x}", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="bmx_ped_" + s, name2="ankle_" + s, solref=[.006, 1]); e.data[:3] = [x, 0, .005]
    for x, y in ((-.028, 0.), (.010, .022), (.010, -.022)):                               # Sattelgurt: haelt die Huefte am Sattel
        e = spec.add_equality(name=f"gurt_{x}_{y}", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="bmx", name2="trunk_base", solref=[.008, 1]); e.data[:3] = [x, y, .108]
    return spec


class Sim:
    def __init__(self, look=False, decorate=None, ground=True):
        r = self.rider = F.Rider(); q, err = r.pose(LEVEL, top=.0038); q[r.adr["head_pitch"]] = -F.TILT; self.m = m = build(ground, look, decorate).compile(); d = self.d = mujoco.MjData(m); self.act = {m.actuator(i).name: i for i in range(m.nu)}
        self.q0 = np.zeros(m.nq); self.q0[:] = m.qpos0; j = m.joint("bmx").qposadr[0]; self.jb = j; self.vb = m.joint("bmx").dofadr[0]; self.trunk = [i for i in range(m.njnt) if m.jnt_type[i] == 0 and m.joint(i).name != "bmx"][0]; a = self.a = m.jnt_qposadr[self.trunk]
        self.q0[j:j + 7] = [0, 0, 0, 1, 0, 0, 0]; self.q0[a:a + 7] = q[:7]; self.u0 = np.zeros(m.nu)
        for n, k in r.adr.items():
            self.q0[m.joint(n).qposadr[0]] = q[k]; self.u0[self.act[n]] = q[k]
        d.qpos[:] = self.q0; mujoco.mj_kinematics(m, d)                                   # Riemenpunkte am Fuss aus der Haltung
        for i in range(m.neq):
            p, f = m.eq_obj1id[i], m.eq_obj2id[i]; w = d.xpos[p] + d.xmat[p].reshape(3, 3) @ m.eq_data[i, :3]; m.eq_data[i, 3:6] = d.xmat[f].reshape(3, 3).T @ (w - d.xpos[f])
        self.id = {n: m.body("bmx" + n).id for n in ("", "_fork", "_front", "_rear", "_crank")}; self.jw = [m.joint("bmx_" + n).dofadr[0] for n in ("front", "rear")]; self.js = m.joint("bmx_steer").qposadr[0]; self.jc = m.joint("bmx_crank").dofadr[0]

    def reset(self, v=0., x=0., z=0., pitch=0.):
        """Mit Tempo v auf die Bahn stellen (alles starr gedreht um den Boden unter x = 0 des Rads)."""
        m, d = self.m, self.d; mujoco.mj_resetData(m, d); d.qpos[:] = self.q0; Q = arena.qy(-pitch); Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, np.array(Q, float)); Rm = Rm.reshape(3, 3); fwd = Rm @ [1, 0, 0]
        for j in (self.jb, self.a):
            d.qpos[j:j + 3] = np.array([x, 0, z]) + Rm @ self.q0[j:j + 3]; o = np.zeros(4); mujoco.mju_mulQuat(o, np.array(Q, float), self.q0[j + 3:j + 7]); d.qpos[j + 3:j + 7] = o
        for k in (self.vb, m.jnt_dofadr[self.trunk]):
            d.qvel[k:k + 3] = fwd * v
        d.qvel[self.jw] = v / R; d.ctrl[:] = self.u0; mujoco.mj_forward(m, d)

    def state(self):
        X = self.d.xmat[self.id[""]].reshape(3, 3); w = X @ self.d.qvel[self.vb + 3:self.vb + 6]; f = np.array([X[0, 0], X[1, 0], 0]); f /= np.linalg.norm(f) + 1e-9
        return dict(roll=math.asin(np.clip(X[2, 1], -1, 1)), rate=float(w @ f), yaw=math.atan2(X[1, 0], X[0, 0]), pitch=math.asin(np.clip(X[2, 0], -1, 1)), pos=self.d.xpos[self.id[""]].copy(), v=float(self.d.qvel[self.vb:self.vb + 3] @ X[:, 0]), steer=float(self.d.qpos[self.js]), lift=float(self.d.xpos[self.id[""]][2]))


def steer(s, k):
    """Kopfwinkel gegen das Kippen: in die Fallrichtung lenken, dabei Richtung und Spur halten."""
    v = max(s["v"], .8); lean = np.clip(k[2] * -s["yaw"] + k[3] * -s["pos"][1], -.15, .15); return float(np.clip((k[0] * (-s["roll"] - lean) * -1 * -1 + k[1] * -s["rate"]) / v ** 2, -.7, .7))


if __name__ == "__main__":
    if sys.argv[1] == "export":
        S = Sim(); S.reset(); m, d = S.m, S.d; out = "renders/bmx/duck"; os.makedirs(out, exist_ok=True); G = {}
        for g in range(m.ngeom):
            if m.geom_group[g] == 2 and m.geom_type[g] == T.mjGEOM_MESH:
                k = m.geom_dataid[g]; c = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]; G.setdefault("%02x%02x%02x" % tuple(int(255 * x) for x in c[:3]), []).append((m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g], m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]))
        for c, L in G.items():
            n = 1
            with open(f"{out}/{c}.obj", "w") as f:
                for V, K in L:
                    f.writelines("v %.6f %.6f %.6f\n" % tuple(v) for v in V); f.writelines("f %d %d %d\n" % tuple(t + n) for t in K); n += len(V)
        print("exportiert", list(G)); sys.exit()
    S = Sim(); v = float(sys.argv[2]) if len(sys.argv) > 2 else 2.; print("Masse", S.m.body_mass.sum().round(3))
    S.reset(v); d = S.d                                                                # Sitzt sie ruhig? Kontaktkraefte nach 0.2 s
    for _ in range(100):
        mujoco.mj_step(S.m, d)
    F0 = {}
    for i in range(d.ncon):
        f = np.zeros(6); mujoco.mj_contactForce(S.m, d, i, f); n = [S.m.geom(g).name for g in d.contact[i].geom]; n = [x for x in n if x.startswith("bmx")] or ["?"]; F0[n[0]] = F0.get(n[0], 0) + f[0]
    print("Kraefte (N):", {k: round(float(v), 1) for k, v in F0.items()}, "v %.2f" % S.state()["v"], "Nick Rumpf %.0f" % math.degrees(math.asin(-d.xmat[S.m.body("trunk_base").id].reshape(3, 3)[2, 0])))
    for name, k in [("ohne", None)] + [(f"kp {a} kd {b}", (a, b, .3, .3)) for a in (4, 8, 16) for b in (0., .5, 1.5)]:
        S.reset(v); out = None
        for i in range(400):
            s = S.state()
            if abs(s["roll"]) > .8:
                out = i * .02; break
            S.d.ctrl[S.act["head_yaw"]] = 0 if k is None else S.u0[S.act["head_yaw"]] + steer(s, k); mujoco.mj_step(S.m, S.d, 10)
        s = S.state(); print(name, "gekippt nach %.2f s" % out if out else "faehrt 8 s", "x %.2f y %.2f v %.2f Neigung %.1f Grad Lenker %.1f Grad" % (s["pos"][0], s["pos"][1], s["v"], math.degrees(s["roll"]), math.degrees(s["steer"])))

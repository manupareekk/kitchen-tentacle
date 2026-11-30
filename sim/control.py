"""Closed-loop wrist IK + hand (curl / suckers) control for the gantry tentacle.

Virtual DoFs driven by IK: gantry x/y, winch drop, hub twist and the two
proximal tentacle sections (each a pair of cable tendons bending about local
x / y). The two distal sections form the "hand": they straight-line or curl
about the wrist's local x axis, the inner (+y) face carries the suckers.
"""
import numpy as np
import mujoco

from model import SECTIONS, SUCKER_LINKS

V = ['gx', 'gy', 'drop', 'twist', 's0x', 's0y', 's1x', 's1y']
WEIGHT = np.array([1.0, 1.0, 1.0, 0.6, 0.35, 0.35, 0.5, 0.5])
INTEG_LIM = np.array([0.1, 0.1, 0.2, 0.1, 0.6, 0.6, 0.6, 0.6])  # sag lives in the soft sections; a wound-up gantry whips the arm
EASE_STEP = np.array([0.008, 0.008, 0.008, 0.02, 0.03, 0.03, 0.03, 0.03])  # per tick while easing into the lead
LOCAL_MASK = np.array([0, 0, 0, 0, 1, 1, 1, 1.0])
POSTURE = np.array([0, 0, 0, 0, 0.06, 0.06, 0.03, 0.03])
CTRL_DT = 0.02
EXT = {'w': [0.5], 'post': [0.05], 'ilim': [0.08], 'ease': [0.006], 'mask': [1.0]}  # the per-arm extend axis (m)


def quat_from_mat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9)); return q


def mat_from_quat(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)


def slerp(q0, q1, s):
    d = q0 @ q1
    if d < 0: q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0); return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


def minjerk(s):
    s = min(max(s, 0.0), 1.0); return s * s * s * (10 - 15 * s + 6 * s * s)


def frame(x, z):
    """Rotation with columns x, y=z cross x, z (x, z orthonormalised)."""
    z = np.asarray(z, float); z = z / np.linalg.norm(z)
    x = np.asarray(x, float); x = x - z * (x @ z); x = x / np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


class Tentacle:
    def __init__(self, m, d, prefix='', base_prefix=None):
        """base_prefix: name prefix of the gantry joints (gx, gy, drop, twist) when several tentacles share one hub."""
        self.m, self.d, self.prefix = m, d, prefix
        bp = prefix if base_prefix is None else base_prefix
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, (bp if n in V[:4] else prefix) + n)
        aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, (bp if n[2:] in V[:4] else prefix) + n)
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, prefix + 'wrist')
        self.tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, prefix + 'tip')
        self.cols, self.qadr = [], []
        for v in V[:4]:
            j = jid(v); self.cols.append([m.jnt_dofadr[j]]); self.qadr.append([m.jnt_qposadr[j]])
        for k in range(2):
            a, b = SECTIONS[k]
            for ax in 'xy':
                js = [jid(f'j{ax}{i}') for i in range(a, b)]
                self.cols.append([m.jnt_dofadr[j] for j in js]); self.qadr.append([m.jnt_qposadr[j] for j in js])
        self.act = [aid('a_' + v) for v in V]
        ext = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + 'ext')
        if ext >= 0:  # hub arm with its own extend/retract spool: a 9th IK variable
            self.cols.append([m.jnt_dofadr[ext]]); self.qadr.append([m.jnt_qposadr[ext]]); self.act.append(aid('a_ext'))
        self.n = n = len(self.act); x = [EXT[k] for k in ('w', 'post', 'ilim', 'ease', 'mask')] if ext >= 0 else [()] * 5
        self.w0, self.post, self.ilim, self.estep, self.mask = (np.array([*a, *b], float) for a, b in
                                                                zip((WEIGHT, POSTURE, INTEG_LIM, EASE_STEP, LOCAL_MASK), x))
        assert min(self.act) >= 0, f'missing actuator for tentacle {prefix!r}'
        self.hand_act = [aid(f'a_s{k}{ax}') for k in (2, 3) for ax in 'xy']
        self.suck_act = [aid(f'suck{i}') for i in SUCKER_LINKS]
        self.lo = np.array([m.actuator_ctrlrange[a][0] for a in self.act])
        self.hi = np.array([m.actuator_ctrlrange[a][1] for a in self.act])
        self.integ = np.zeros(n)
        self.hand = np.zeros(2); self.hand_goal = np.zeros(2); self.hand_rate = 3.0
        self.suck = 0.0
        self.tp = None; self.tR = None; self.mode = 'full'
        self.jacp = np.zeros((3, m.nv)); self.jacr = np.zeros((3, m.nv))
        self.dref = mujoco.MjData(m)
        self.hand_q, self.hand_qy = {}, {}
        for k in (2, 3):
            a, b = SECTIONS[k]
            self.hand_q[k] = [m.jnt_qposadr[jid(f'jx{i}')] for i in range(a, b)]
            self.hand_qy[k] = [m.jnt_qposadr[jid(f'jy{i}')] for i in range(a, b)]
        self.vref = self.vals()
        self.correct = True; self.lead = True; self.local = False  # local: follower IK on its own sections, base frozen
        self.w = self.w0.copy(); self.ease = 0; self.bias = np.zeros(3)  # bias: measured sag, added to the IK target
        for i, a in enumerate(self.act): d.ctrl[a] = self.vals()[i]

    # --- state -------------------------------------------------------------
    def vals(self):
        q = self.d.qpos
        return np.array([q[ad].sum() for ad in self.qadr])

    def wrist(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def tip_pos(self):
        return self.d.site_xpos[self.tip].copy()

    # --- one control tick --------------------------------------------------
    def set_ref(self, v):
        q = self.dref.qpos
        q[:] = self.d.qpos
        for i, ad in enumerate(self.qadr):
            for a in ad: q[a] = v[i] / len(ad)
        for k, c in ((2, self.hand[0]), (3, self.hand[1])):
            for a in self.hand_q[k]: q[a] = c / len(self.hand_q[k])
            for a in self.hand_qy[k]: q[a] = 0
        mujoco.mj_kinematics(self.m, self.dref); mujoco.mj_comPos(self.m, self.dref)

    def ik(self, data, p, R, iters=3):
        m = self.m; v0 = self.vref.copy()
        for _ in range(iters):
            self.set_ref(self.vref)
            sp = data.site_xpos[self.site]; sR = data.site_xmat[self.site].reshape(3, 3)
            ep = np.clip(p - sp, -0.05, 0.05)
            if self.mode == 'full':
                er = 0.5 * sum(np.cross(sR[:, i], R[:, i]) for i in range(3))
            elif self.mode == 'tangent':
                er = np.cross(sR[:, 2], R[:, 2])
            else:
                er = np.zeros(3)
            mujoco.mj_jacSite(m, data, self.jacp, self.jacr, self.site)
            J = np.zeros((6, self.n))
            for i, cs in enumerate(self.cols):
                J[:3, i] = self.jacp[:, cs].sum(1) / len(cs)
                J[3:, i] = self.jacr[:, cs].sum(1) / len(cs)
            ow = 0.0 if self.mode == 'none' else 0.4
            e = np.concatenate([ep, np.clip(er, -0.3, 0.3) * ow]); J[3:] *= ow
            W = self.weights()
            Jw = J * W
            P = self.post if self.lead else 0.2 * self.post  # without the gantry the sections must bend harder to reach
            A = np.vstack([Jw, np.diag(P)])
            b = np.concatenate([e, -P * self.vref])
            dx = np.linalg.solve(A.T @ A + 0.01 ** 2 * np.eye(self.n), A.T @ b)
            self.vref = np.clip(self.vref + dx * W, self.lo, self.hi)
        if self.ease > 0:  # just took the gantry from a bent, locally-solved shape: blend in, don't snap
            self.ease -= 1; self.vref = v0 + np.clip(self.vref - v0, -self.estep, self.estep)

    def weights(self):
        return self.w if self.lead else self.w * self.mask

    def take_lead(self):
        """This arm's IK now drives the shared gantry; start from where everything is."""
        self.lead = True; self.vref = self.vals(); self.integ[:] = 0; self.tp, self.tR = self.wrist(); self.bias[:] = 0; self.correct = True
        if self.local: self.ease = int(1.5 / CTRL_DT)
        self.local = False

    def go_local(self):
        """Follower that tracks its own wrist target with its sections while another arm (or nobody) drives the gantry."""
        self.lead = False; self.local = True; self.vref = self.vals(); self.integ[:] = 0; self.tp, self.tR = self.wrist()

    def tick(self):
        d = self.d
        if not self.lead and not self.local:  # a follower on a shared hub: sections hold their last command, only the hand moves
            return self._hand_tick()
        if not self.lead: self.vref[:4] = self.vals()[:4]  # the gantry belongs to the leader
        if self.tp is None:
            self.tp, self.tR = self.wrist()
        self.ik(self.dref, self.tp + self.bias, self.tR)
        # slow integral correction for gravity sag / contact, from the real wrist error
        p, R = self.wrist()
        self.set_ref(self.vref)
        sp = self.dref.site_xpos[self.site].copy()
        err = (self.tp - p)
        if np.linalg.norm(sp - self.tp) < 0.03 and self.correct:
            mujoco.mj_jacSite(self.m, self.dref, self.jacp, None, self.site)
            W = self.weights()
            J = np.stack([self.jacp[:, cs].sum(1) / len(cs) for cs in self.cols], 1) * W
            dv = W * (J.T @ np.linalg.solve(J @ J.T + 0.02 ** 2 * np.eye(3), np.clip(err, -0.03, 0.03)))
            self.integ = np.clip(self.integ + 0.15 * dv, -self.ilim, self.ilim)
        cmd = np.clip(self.vref + self.integ, self.lo, self.hi)
        for i, a in enumerate(self.act):
            if self.lead or i >= 4: d.ctrl[a] = cmd[i]
        self._hand_tick()

    def _hand_tick(self):
        d = self.d
        step = self.hand_rate * CTRL_DT
        self.hand += np.clip(self.hand_goal - self.hand, -step, step)
        d.ctrl[self.hand_act[0]] = self.hand[0]; d.ctrl[self.hand_act[1]] = 0
        d.ctrl[self.hand_act[2]] = self.hand[1]; d.ctrl[self.hand_act[3]] = 0
        for a in self.suck_act: d.ctrl[a] = self.suck

    def reset_integ(self):
        self.integ[:] = 0


class Motion:
    """Motion primitives (generators yielding once per control tick) for self.bot."""

    def move(self, pos, R=None, dur=2.0, mode=None):
        b = self.bot
        if b.tp is None: b.tp, b.tR = b.wrist()
        if mode: b.mode = mode
        p0, q0 = b.tp.copy(), quat_from_mat(b.tR)
        q1 = quat_from_mat(R) if R is not None else q0
        n = max(1, int(dur / CTRL_DT))
        for k in range(1, n + 1):
            s = minjerk(k / n)
            b.tp = p0 + s * (np.asarray(pos) - p0)
            b.tR = mat_from_quat(slerp(q0, q1, s))
            yield

    def path(self, fn, dur):
        """fn(s in [0,1]) -> (pos, R or None); follows it for dur seconds."""
        n = max(1, int(dur / CTRL_DT))
        for k in range(1, n + 1):
            p, R = fn(k / n)
            self.bot.tp = np.asarray(p, float)
            if R is not None: self.bot.tR = R
            yield

    def hand(self, c2, c3, dur=1.0):
        b = self.bot
        b.hand_goal = np.array([c2, c3], float)
        b.hand_rate = max(np.abs(b.hand_goal - b.hand).max() / max(dur, 1e-3), 0.5)
        yield from self.wait(dur)

    def wait(self, t):
        for _ in range(max(1, int(t / CTRL_DT))): yield

    def settle(self, tol=0.01, tmax=1.5):
        for _ in range(int(tmax / CTRL_DT)):
            p, _ = self.bot.wrist()
            if np.linalg.norm(p - self.bot.tp) < tol: return
            yield


class Arm(Motion):
    """Motion primitives bound to one arm of a multi-arm Runner."""

    def __init__(self, runner, bot):
        self.runner, self.bot, self.m, self.d = runner, bot, runner.m, runner.d


class Runner(Motion):
    """Drives physics + control ticks for every arm; skills are generators that yield per tick."""

    def __init__(self, m, d, on_frame=None, prefixes=('',), base_prefix=None):
        self.m, self.d = m, d
        self.bots = [Tentacle(m, d, p, base_prefix) for p in prefixes]
        self.bot = self.bots[0]
        self.arms = {p: Arm(self, b) for p, b in zip(prefixes, self.bots)}
        self.substeps = int(round(CTRL_DT / m.opt.timestep))
        self.on_frame = on_frame
        self.hooks = []

    def step(self):
        for b in self.bots: b.tick()
        for h in self.hooks: h(self)
        for _ in range(self.substeps): mujoco.mj_step(self.m, self.d)
        if self.on_frame: self.on_frame(self)

    def run(self, gen):
        for _ in gen: self.step()

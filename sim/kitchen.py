"""Kitchen state (stove, pot temperature, lid) and the tentacle's task skills."""
import numpy as np
import mujoco

from model import WORLD, POT_H, SALT_H, CROCK_H, JAR_R
from control import Runner, frame, CTRL_DT

Z = np.array([0, 0, 1.0])
GRASP = {  # site, axis column of the body frame, radius, preferred approach heading
    'lid': ('lid_bar', 'lid', 0, 0.0075, (-1, 0, 0), 0.006),
    'salt': ('salt_grip', 'salt', 2, 0.024, (0, -1, 0), 0.004),
    'spoon': ('spoon_grip', 'spoon', 2, 0.0115, (-1, 0, 0), 0.004),
    'pot_l': ('pot_hl', 'pot', 0, 0.008, (0, -1, 0), 0.006),  # hub scene: the pot is free and has two bar handles
    'pot_r': ('pot_hr', 'pot', 0, 0.008, (0, -1, 0), 0.006),
    'jar': ('jar_grip', 'jar', 2, JAR_R, (1, 0, 0), 0.004),
}
SAFE_Z = 1.42
HOOK = 4.2


def rot_about(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


class GraspFailed(Exception):
    pass


class Kitchen:
    def __init__(self, m, d, log=print, runner=None, prefix='', world=None):
        """world=None: this object owns the kitchen state and the Runner. Otherwise it is an extra arm's
        skill set sharing world's state (stove, temperature) and runner."""
        self.m, self.d, self.log, self.p = m, d, log, prefix
        self.world = world or self
        if world is None:
            self.r = runner or Runner(m, d)
            self.r.hooks.append(lambda r: self.tick())
        else:
            self.r = world.r.arms[prefix]
        cz = WORLD['counter_z']; self.cz = cz
        self.top = cz + 2 * WORLD['stove']['half'][2]
        self.lid_rest = np.array([*WORLD['lid_rest'], cz + 0.016 + 0.013 + 0.002])
        self.salt_home = np.array([*WORLD['salt']['pos'], cz + SALT_H / 2 + 0.002])
        self.crock = np.array([*WORLD['crock']['pos'], cz])
        if world is None: self._stove, self._temp = False, 20.0
        self.autonomy = True; self.auto_fired = False; self.auto_paused = False
        self.held = None; self.queue = []; self.events = []
        self.heading = {}  # per-scene approach heading overrides for GRASP
        self.button = self.site('button')
        self.hand_bodies = {self.body(f'{prefix}link{i}') for i in range(20)}
        self.home_pos = [-0.2, 0.5, 1.55]

    pot = property(lambda s: s.bpos('pot'))  # pot body origin = centre of its base (the hub scene's pot can move)
    lid_home = property(lambda s: s.bpos('pot') + [0, 0, POT_H + 0.003])
    stove_on = property(lambda s: s.world._stove, lambda s, v: setattr(s.world, '_stove', v))
    temp = property(lambda s: s.world._temp, lambda s, v: setattr(s.world, '_temp', v))

    # --- helpers -----------------------------------------------------------
    def site(self, n): return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, n)
    def body(self, n): return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)
    def spos(self, n): return self.d.site_xpos[self.site(n)].copy()
    def bpos(self, n): return self.d.xpos[self.body(n)].copy()
    def bmat(self, n): return self.d.xmat[self.body(n)].reshape(3, 3).copy()

    def lid_on(self):
        p = self.bpos('lid')
        return np.linalg.norm(p[:2] - self.pot[:2]) < 0.04 and abs(p[2] - self.lid_home[2]) < 0.03

    def boiling(self): return self.temp >= 100.0

    def say(self, msg):
        self.events.append((self.d.time, msg)); self.log(f'[{self.d.time:6.1f}s] {msg}')

    # --- world tick: heat model, lid rattle, autonomy ------------------------
    def tick(self):
        dt = CTRL_DT
        on_burner = np.linalg.norm(self.bpos('pot')[:2] - WORLD['stove']['pos']) < 0.08  # the hub can carry it off
        if self.stove_on and on_burner: self.temp = min(104.0, self.temp + 4.0 * dt)
        else: self.temp = max(20.0, self.temp - 0.6 * dt)
        lid = self.body('lid')
        self.d.xfrc_applied[lid] = 0
        if self.boiling() and self.lid_on() and self.held != 'lid':
            if int(self.d.time * 7) % 3 == 0: self.d.xfrc_applied[lid, 2] = 2.6
            if self.autonomy and not self.auto_fired and not self.auto_paused:
                self.auto_fired = True
                self.say('Pot is boiling with the lid on: taking the lid off, stirring, turning the heat off.')
                self.queue[:0] = ['lid_off', 'stir', 'stove_off']
        if not self.stove_on and self.temp < 95: self.auto_fired = False

    # --- grasp geometry ------------------------------------------------------
    def grasp_frame(self, name):
        sname, bname, col, rad, tpref, margin = GRASP[name]; tpref = self.heading.get(name, tpref)
        C = self.spos(sname); a = self.bmat(bname)[:, col]; tpref = np.array(tpref, float)
        if abs(a @ Z) > 0.7:
            if a @ Z < 0: a = -a
            t = tpref - a * (a @ tpref)
        else:
            t = np.cross(Z, a)
            if t @ tpref < 0: a, t = -a, -t
        t /= np.linalg.norm(t)
        if abs(a @ Z) <= 0.7 and np.cross(a, t) @ Z > 0: a = -a  # bars: wrist above, curl down and under
        y = np.cross(a, t); rho = rad + 0.0195 + margin
        W = C - rho * y
        return W, frame(a, -t), t

    # --- skills ----------------------------------------------------------------
    def transit(self, z=SAFE_Z):
        p, R = self.r.bot.wrist()
        if p[2] < z - 0.02:
            yield from self.r.move([p[0], p[1], z], self.r.bot.tR, 1.4)

    def home(self):
        yield from self.transit()
        yield from self.r.hand(0, 0, 0.8)
        yield from self.r.move(self.home_pos, frame([1, 0, 0], Z), 2.5, 'full')

    def grasp(self, name, tries=2):
        for k in range(tries):
            try:
                return (yield from self._grasp_once(name))
            except GraspFailed:
                if k == tries - 1: raise
                self.say(f'Retrying the {name}.')

    def _grasp_once(self, name):
        r, b = self.r, self.r.bot
        W, R, t = self.grasp_frame(name)
        pre = W - 0.42 * t
        b.suck = 0
        yield from self.transit()
        yield from r.hand(0, 0, 0.6)
        yield from r.move(pre + [0, 0, 0.16], R, 3.0, 'full')
        yield from r.move(pre, R, 1.2); yield from r.hand(-0.15, -0.15, 0.5) if R[:, 1] @ Z < -0.5 else r.hand(0.15, 0.15, 0.5); yield from r.settle(0.01, 1.0)
        W, R, t = self.grasp_frame(name)
        yield from r.move(W, R, 2.0); yield from r.settle(0.006, 1.2)
        bn = GRASP[name][1]
        b.suck = 1.0
        yield from r.hand(HOOK, HOOK, 1.2)
        yield from r.wait(0.3)
        pose = (self.bpos(bn), self.bmat(bn))
        if name in ('lid', 'salt'):  # lock it level/upright, keeping its yaw
            c, s_ = pose[1][0, 0], pose[1][1, 0]; n = np.hypot(c, s_)
            pose = (pose[0], np.array([[c / n, -s_ / n, 0], [s_ / n, c / n, 0], [0, 0, 1]]))
        self.weld(name, True, pose)  # suckers latched and arm wrapped: lock the object to the hand
        self.held = name
        z0 = self.bpos(GRASP[name][1])[2]
        yield from r.move(b.tp + [0, 0, 0.12], R, 1.5)
        yield from r.wait(0.4)
        self.update_hold()
        if self.bpos(GRASP[name][1])[2] < z0 + 0.04:
            self.say(f'Lost the {name}.')
            yield from self.release(); raise GraspFailed(name)

    def weld(self, name, on, obj_pose=None):
        """Grip lock: once the hand has wrapped and the suckers fire, hold the object rigidly to the hand."""
        m, d = self.m, self.d
        e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f'grip_{self.p}{GRASP[name][1] if name in GRASP else name}')
        if on:
            b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
            R1 = d.xmat[b1].reshape(3, 3)
            p2, R2 = obj_pose if obj_pose is not None else (d.xpos[b2].copy(), d.xmat[b2].reshape(3, 3))
            m.eq_data[e, 0:3] = 0  # relpose: body2 pose in body1's frame
            m.eq_data[e, 3:6] = R1.T @ (p2 - d.xpos[b1])
            q = np.zeros(4); mujoco.mju_mat2Quat(q, (R1.T @ R2).flatten())
            m.eq_data[e, 6:10] = q
            m.eq_data[e, 10] = 1
        d.eq_active[e] = int(on)

    def update_hold(self):
        p, Rw = self.r.bot.wrist(); bid = self.body(GRASP[self.held][1])
        self.hold_off = (Rw.T @ (self.d.xpos[bid] - p), Rw.T @ self.d.xmat[bid].reshape(3, 3))

    def obj_to_wrist(self, obj_pos, R=None):
        R = self.r.bot.tR if R is None else R
        return obj_pos - R @ self.hold_off[0]

    def carry(self, obj_pos, dur=3.0, lift=0.12):
        r = self.r
        above = obj_pos + [0, 0, lift]
        yield from r.move(self.obj_to_wrist(above), None, dur)
        yield from r.move(self.obj_to_wrist(obj_pos), None, 1.6); yield from r.settle(0.006, 1.0)

    def release(self):
        r, b = self.r, self.r.bot
        name = self.held
        if name: self.weld(name, False)
        b.suck = 0
        hand = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in self.hand_bodies]
        saved = [(self.m.geom_contype[g], self.m.geom_conaffinity[g]) for g in hand]
        for g in hand: self.m.geom_contype[g] = self.m.geom_conaffinity[g] = 0  # let go without flicking the object
        try:
            yield from r.hand(0, 0, 1.0)
            self.held = None
            t = -b.tR[:, 2]
            if b.tR[:, 1] @ Z < -0.5:  # wrapped from above: lift straight off
                yield from r.move(b.tp + [0, 0, 0.10], None, 1.0)
                yield from r.move(b.tp - 0.25 * t, None, 1.5)
            else:
                yield from r.move(b.tp - 0.42 * t, None, 2.2)
            yield from r.move(b.tp + [0, 0, 0.15], None, 1.0)
            for _ in range(6):  # collisions come back on only once no link is left inside a prop (it would hook it)
                if not self.overlaps(hand): break
                yield from r.move(b.tp + [0, 0, 0.06], None, 0.6)
        finally:
            for g, (ct, ca) in zip(hand, saved): self.m.geom_contype[g], self.m.geom_conaffinity[g] = ct, ca

    def overlaps(self, geoms, props=('pot', 'lid', 'jar', 'jar_cap', 'salt', 'spoon')):
        m, d = self.m, self.d
        ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in props} - {-1}
        other = [g for g in range(m.ngeom) if m.geom_bodyid[g] in ids and m.geom_contype[g] | m.geom_conaffinity[g]]
        return any(mujoco.mj_geomDistance(m, d, g, h, 0.01, None) < 0 for g in geoms for h in other)

    def lid_off(self):
        if not self.lid_on(): self.say('Lid is already off.'); return
        self.say('Taking the lid off.')
        yield from self.grasp('lid')
        yield from self.carry(self.lid_rest)
        yield from self.release()

    def lid_on_task(self):
        if self.lid_on(): self.say('Lid is already on.'); return
        self.say('Putting the lid on.')
        yield from self.grasp('lid')
        yield from self.carry(self.lid_home + [0, 0, 0.03], lift=0.10)
        yield from self.r.settle(0.003, 1.5)
        yield from self.r.move(self.obj_to_wrist(self.lid_home + [0, 0, 0.006]), None, 1.2)
        yield from self.r.settle(0.004, 0.8)
        yield from self.release()

    def poke(self, on):
        r, b = self.r, self.r.bot
        if self.stove_on == on: self.say(f'Stove is already {"on" if on else "off"}.'); return
        self.say(f'Turning the stove {"on" if on else "off"}.')
        yield from self.transit()
        yield from r.hand(0, 0, 0.6)
        btn = self.d.site_xpos[self.button].copy()
        R = frame([1, 0, 0], Z)
        L = 0.335
        yield from r.move(btn + [0, 0, L + 0.12], R, 3.0, 'tangent')
        yield from r.settle(0.008, 1.5)
        yield from r.move(btn + [0, 0, L - 0.006], R, 1.2)
        for _ in range(40):
            tip = b.tip_pos()
            if np.linalg.norm(tip[:2] - btn[:2]) < 0.03 and tip[2] < btn[2] + 0.012:
                self.stove_on = on; break
            yield
        yield from r.wait(0.3)
        yield from r.move(btn + [0, 0, L + 0.15], R, 1.2)
        if self.stove_on != on: self.say('Missed the button.')

    def stir(self, fetch=True, put_back=True, during=None, after=None):
        """during/after: optional generator factories run with the spoon in the pot, before and after the circles
        (on the hub another arm wraps the pot there, and lets go again)."""
        r = self.r
        if self.lid_on(): yield from self.lid_off()
        self.say('Stirring the pot.')
        if fetch:
            yield from self.grasp('spoon')
            yield from r.move(r.bot.tp + [0, 0, 0.22], None, 1.6)
        sp = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, 'spoon_bowl')
        bid = self.body('spoon')
        bowl_off = self.d.xmat[bid].reshape(3, 3).T @ (self.d.site_xpos[sp] - self.d.xpos[bid])
        def spoon_for_bowl(q):  # spoon body position putting the bowl at q (spoon kept as held)
            Rs = r.bot.tR @ self.hold_off[1]
            return q - Rs @ bowl_off
        c = self.pot + [0, 0, 0.04]
        yield from self.carry(spoon_for_bowl(c), dur=3.0, lift=0.22)
        if during: yield from during()
        R0 = r.bot.tR.copy(); rad = 0.045; loops = 3
        def circ(s):
            a = 2 * np.pi * loops * s; k = min(1, s * 6, (1 - s) * 6)
            q = c + k * rad * np.array([np.cos(a), np.sin(a), 0])
            return self.obj_to_wrist(spoon_for_bowl(q), R0), None
        yield from r.path(circ, 7.0)
        if after: yield from after()
        yield from r.move(r.bot.tp + [0, 0, 0.24], None, 1.5)
        self.spoon_for_bowl = spoon_for_bowl
        if put_back: yield from self.spoon_back()

    def spoon_back(self):
        yield from self.carry(self.spoon_for_bowl(self.crock + [0, 0, 0.05]), dur=3.0, lift=0.24)
        yield from self.release()

    def salt(self, fetch=True):
        r = self.r
        if self.lid_on(): yield from self.lid_off()
        self.say('Adding salt.')
        if fetch: yield from self.grasp('salt')
        yield from self.carry(self.pot + [0.0, 0.03, 0.17], dur=3.2, lift=0.06)
        R0 = r.bot.tR.copy(); p0 = r.bot.tp.copy(); t = -R0[:, 2]
        Rt = rot_about(t, 2.2) @ R0
        r.bot.correct = False  # the tilt is a reflex, not a pose to servo onto: an integrator here winds up the gantry
        yield from r.move(self.obj_to_wrist(self.pot + [0.0, 0.03, POT_H + 0.07], Rt), Rt, 2.2)  # shaker mouth just over the rim
        pt = r.bot.tp.copy()
        for _ in range(4):
            yield from r.move(pt - [0, 0, 0.035], Rt, 0.25)
            self.events.append((self.d.time, 'salt'))
            yield from r.move(pt, Rt, 0.25)
        yield from r.move(p0, R0, 1.6)
        r.bot.reset_integ(); r.bot.correct = True
        yield from r.move(p0 + [0, 0, 0.08], R0, 1.0)  # clear the rim before heading home
        yield from self.carry(self.salt_home + [0, 0, 0.004], dur=3.6, lift=0.1)
        yield from self.release()

    TASKS = {'lid_off': 'lid_off', 'lid_on': 'lid_on_task', 'stir': 'stir', 'salt': 'salt', 'home': 'home',
             'stove_on': None, 'stove_off': None}

    def task(self, name):
        if name == 'stove_on': return self.poke(True)
        if name == 'stove_off': return self.poke(False)
        return getattr(self, self.TASKS[name])()

    def run_queue(self, max_idle=0.0):
        """Run queued tasks (autonomy may push more) then idle max_idle seconds."""
        while True:
            while self.queue:
                try:
                    yield from self.task(self.queue.pop(0))
                except GraspFailed:
                    self.queue.clear()
            idle = 0.0
            while not self.queue and idle < max_idle:
                yield; idle += CTRL_DT
            if not self.queue: return

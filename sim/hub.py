"""Three tentacles on one hub, carried by one light ceiling gantry (model.build(hub=True)).

One arm at a time leads: its IK drives the shared gantry (x, y, drop, twist) and its own sections. The other two
are followers: their sections hold a stowed curl so they stay clear of the counter. For the flour jar all three
arms close around it together and the hub carries it.

    python sim/hub.py          # soup routine + jar move, headless, prints a log
"""
import numpy as np, mujoco
import model
from control import Runner, CTRL_DT, frame, minjerk, WEIGHT
from kitchen import Kitchen, GraspFailed, Z, HOOK, GRASP

ARMS = {'a_': 'Arm A', 'b_': 'Arm B', 'c_': 'Arm C'}
STOW = (1.3, 0.0, 1.6, 0.0, 3.0, 3.5)  # s0x s0y s1x s1y, hand curl (s2, s3): coiled outward and up
OPEN = (0.35, 0.0, 0.25, 0.0, 0.0, 0.0)
SPREAD = (0.7, 0.0, 0.8, 0.0, 2.0, 2.0)
WRAP = (-0.2, 0.0, -0.5, 0.0, -2.0, -2.5)  # proximal in a little, distal coils round the jar
TUCK = (1.4, 0.0, 1.8, 0.0, HOOK, HOOK)  # holding something up and out of the way while another arm works
PIN_WIN = np.array([0.10, 0.10, 0.15, 0.6])  # gantry freedom (x, y, drop, twist) while an arm holds
THREAD_PITCH = 0.004   # cap rise per turn (m)
CAP_TURNS = 0.75       # turns until the cap comes free
THREAD_TORQUE = 0.25   # thread friction (N m): more than the jar's own grip on the counter, so it must be held
HUB_Z0 = model.RAIL_Z - 0.035 - 0.12  # hub joint height at drop = 0


class Hub:
    OWNER = {'stove_on': 'a_', 'stove_off': 'a_', 'lid_off': 'a_', 'lid_on': 'a_', 'stir': 'b_', 'salt': 'c_'}

    def __init__(self, log=print, m=None):
        self.m = m = m or mujoco.MjModel.from_xml_path(model.write(hub=True))
        self.d = d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        self.R = Runner(m, d, prefixes=tuple(ARMS), base_prefix='')
        self.c = Kitchen(m, d, log, runner=self.R, prefix='a_')
        self.arm = {'a_': self.c, **{p: Kitchen(m, d, log, prefix=p, world=self.c) for p in ('b_', 'c_')}}
        self.c.autonomy = False
        for k in self.arm.values():
            k.salt_home[:2] = model.WORLD['hub_salt']
            k.heading['salt'] = (1, 0, 0)  # come in from -x: the default +y approach swings the stowed arms into the jar
        say = self.c.say; self.msgs = []
        for p, k in self.arm.items():
            k.events = self.c.events
            k.say = lambda msg, n=ARMS[p]: (self.msgs.append({'t': d.time, 'who': 'bot', 'text': f'{n}: {msg}'}), say(f'{n}: {msg}'))
        self.bot = {b.prefix: b for b in self.R.bots}
        aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.sec = {p: [aid(f'{p}a_s{k}{ax}') for k in (0, 1) for ax in 'xy'] for p in ARMS}
        self.base = [aid(n) for n in ('a_gx', 'a_gy', 'a_drop', 'a_twist')]
        self.leader = 'a_'; self.pose = {p: 'straight' for p in ARMS}; self.phase = 'idle'
        for p in ('b_', 'c_'): self.bot[p].lead = False
        self.lo0, self.hi0 = self.bot['a_'].lo.copy(), self.bot['a_'].hi.copy(); self.pinned = False
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.jb, self.cb = bid('jar'), bid('jar_cap')
        self.eq_thread = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, 'thread')
        self.cap_turn, self.cap_yaw = 0.0, 0.0
        self.R.hooks.append(lambda r: self.thread_tick())

    # --- shared-hub plumbing --------------------------------------------------
    def shape(self, p, target, dur=1.2):
        """Ramp a follower's sections + hand to target (s0x s0y s1x s1y c2 c3)."""
        b = self.bot[p]; c0 = np.array([self.d.ctrl[a] for a in self.sec[p]])
        b.hand_goal = np.array(target[4:], float); b.hand_rate = max(np.abs(b.hand_goal - b.hand).max() / dur, 0.5)
        n = max(1, int(dur / CTRL_DT))
        for k in range(1, n + 1):
            s = minjerk(k / n)
            for a, v0, v1 in zip(self.sec[p], c0, target[:4]): self.d.ctrl[a] = v0 + s * (v1 - v0)
            yield

    def lead(self, p):
        """Hand the gantry to arm p: the old leader coils up, p uncoils, then p's IK takes over. Arms that are
        holding something ('hold': local IK on a world point, 'tuck': carried up out of the way) keep holding."""
        busy = {q for q in ARMS if q != p and self.pose[q] in ('hold', 'tuck')}
        if self.leader == p and self.bot[p].lead and all(self.pose[q] == 'stow' for q in ARMS if q != p and q not in busy): return
        old = self.leader
        if self.bot[old].lead and old != p:
            if self.pose[old] == 'hold': self.bot[old].go_local()  # sections + spool keep its grip point still as the hub moves
            else:
                if old not in busy: yield from self.arm[old].transit()  # lift clear before the old leader coils up
                self.bot[old].lead = False
        yield from self.par(*(self.shape(q, STOW) for q in ARMS if q != p and q not in busy and self.pose[q] != 'stow'),
                            self.shape(p, (0, 0, 0, 0, 0, 0)) if self.pose[p] not in ('straight', 'hold', 'tuck') else None)
        if self.pose[p] == 'tuck':
            yield from self.shape(p, (0.3, 0.0, 0.3, 0.0, *self.bot[p].hand), 1.6)  # uncoil, keep the grip
            self.pose[p] = 'straight'
        for q in ARMS:
            if q not in busy: self.pose[q] = 'straight' if q == p else 'stow'
        self.bot[p].take_lead(); self.leader = p

    def tuck(self, p):
        """p keeps its grip and curls up so the object rides with the hub, clear of the counter."""
        self.bot[p].lead = self.bot[p].local = False
        yield from self.shape(p, TUCK, 1.6); self.pose[p] = 'tuck'

    def stow(self, p, dur=1.2):
        self.bot[p].lead = self.bot[p].local = False
        yield from self.shape(p, STOW, dur); self.pose[p] = 'stow'

    def touching(self, body):
        """Arms (prefixes) whose links touch body."""
        m, d = self.m, self.d; b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body); hit = set()
        for c in d.contact[:d.ncon]:
            for g1, g2 in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if m.geom_bodyid[g1] == b:
                    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g2]) or ''
                    if n[:2] in ARMS: hit.add(n[:2])
        return hit

    def hug(self, p, body, z, tmax=4.0):
        """While another arm leads, p wraps its distal end round body at height z: its sections (local IK, the
        gantry stays with the leader) press the wrist in toward the body's axis until the links touch, then the
        tip coils round and the suckers latch. Contact and friction do the holding; there is no weld."""
        k, b = self.arm[p], self.bot[p]; r = k.r
        b.go_local(); b.mode = 'none'; b.suck = 0
        yield from r.hand(0.4, 0.4, 0.6)
        c = self.c.bpos(body); c[2] = z
        u = b.wrist()[0] - c; u[2] = 0; u /= np.linalg.norm(u)
        for k_ in range(int(tmax / 0.5)):
            if p in self.touching(body): break
            yield from r.move(c + u * max(0.0, 0.16 - 0.03 * k_), None, 0.5)
        if p not in self.touching(body):
            k.say(f'Could not reach the {body}.'); raise GraspFailed(body)
        b.suck = 1.0
        yield from r.hand(-HOOK, -HOOK, 1.2) if (np.cross(u, b.wrist()[1][:, 0]) @ Z) > 0 else r.hand(HOOK, HOOK, 1.2)
        self.pose[p] = 'hug'

    def unhug(self, p):
        k, b = self.arm[p], self.bot[p]
        b.suck = 0
        yield from k.r.hand(0, 0, 0.8)
        yield from self.stow(p)

    # --- jar: a screw cap on a thread with friction --------------------------
    def thread_tick(self):
        m, d, e = self.m, self.d, self.eq_thread
        if not d.eq_active[e]: return
        Rj = d.xmat[self.jb].reshape(3, 3); Rr = Rj.T @ d.xmat[self.cb].reshape(3, 3)
        yaw = np.arctan2(Rr[1, 0], Rr[0, 0]); self.cap_turn += (yaw - self.cap_yaw + np.pi) % (2 * np.pi) - np.pi; self.cap_yaw = yaw
        m.eq_data[e, 2] = model.JAR_H / 2 + model.CAP_H + THREAD_PITCH * max(self.cap_turn, 0) / (2 * np.pi)
        w = np.zeros(6); wj = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.cb, w, 0)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.jb, wj, 0)
        z = Rj[:, 2]; tau = -np.clip(20 * (w[:3] - wj[:3]) @ z, -THREAD_TORQUE, THREAD_TORQUE) * z
        d.xfrc_applied[self.cb, 3:6] = tau; d.xfrc_applied[self.jb, 3:6] = -tau
        if self.cap_turn >= CAP_TURNS * 2 * np.pi:
            d.eq_active[e] = 0; d.xfrc_applied[self.cb] = 0; d.xfrc_applied[self.jb] = 0
            self._say('Jar cap is off the thread.')

    def turn_grip(self, p, on):
        """Point grip of p's hand on the cap rim (lets the hand drag the rim round without fixing its own twist)."""
        m, d = self.m, self.d; e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f'turn_{p}cap')
        if on:
            b1 = m.eq_obj1id[e]; p1, R1 = d.xpos[b1], d.xmat[b1].reshape(3, 3)
            pc, Rc = d.xpos[self.cb], d.xmat[self.cb].reshape(3, 3)
            u = self.bot[p].wrist()[0] - pc; u[2] = 0; rim = pc + (model.JAR_R + 0.004) * u / np.linalg.norm(u)
            m.eq_data[e, 0:3] = R1.T @ (rim - p1); m.eq_data[e, 3:6] = Rc.T @ (rim - pc)
        d.eq_active[e] = int(on)

    def open_jar(self, holder='a_', turner='b_'):
        """A wraps the jar and holds it still; B drags the cap rim round in quarter-turn strokes until it is free,
        then lifts it off and sets it down. Without the hold the thread friction just spins the jar."""
        kh, kt = self.arm[holder], self.arm[turner]
        rc = model.JAR_R + 0.03
        ring = lambda a, dz=0.02: self.c.bpos('jar_cap') + [rc * np.cos(a), rc * np.sin(a), dz]
        self._say(f'{ARMS[holder]} holds the jar, {ARMS[turner]} unscrews the cap.')
        a0 = np.arctan2(*(self.c.bpos('jar')[[1, 0]] - self.c.pot[[1, 0]]))  # B works on the side away from the stove
        yield from self.lead(turner)
        yield from kt.transit()
        yield from kt.r.hand(0.8, 0.8, 0.6)
        yield from kt.r.move(ring(a0, 0.15), None, 3.0, 'none')
        yield from kt.r.move(ring(a0, 0.05), None, 1.5)
        self.pin(); kh.say('Holding the jar.')
        yield from self.hold_local(holder, 'jar')
        a = a0
        for _ in range(8):
            if not self.d.eq_active[self.eq_thread]: break
            yield from kt.r.move(ring(a, 0.05), None, 0.8); yield from kt.r.move(ring(a), None, 0.6)
            self.turn_grip(turner, True)
            yield from kt.r.path(lambda s_, a=a: (ring(a + s_ * np.pi / 2), None), 1.6)
            self.turn_grip(turner, False)
            yield from kt.r.move(ring(a + np.pi / 2, 0.05), None, 0.5)
        if self.d.eq_active[self.eq_thread]:
            self._say('The cap will not turn.'); yield from self.release_local(holder); self.unpin(); raise GraspFailed('jar_cap')
        yield from kt.r.move(ring(a + np.pi / 2), None, 0.6)
        kt.weld('jar_cap', True); kt.held = 'jar_cap'; kt.update_hold()
 
        yield from kt.r.move(kt.r.bot.tp + [0, 0, 0.03], None, 0.8)
 
        yield from self.release_local(holder); self.unpin()
        put = self.c.bpos('jar') + 0.22 * np.array([np.cos(a0), np.sin(a0), 0]); put[2] = self.c.cz + model.CAP_H + 0.002
        yield from kt.carry(put, dur=2.5, lift=0.06)
        yield from kt.release()
        kt.say('Cap off.')

    def hold(self, p, name):
        """Arm p takes the gantry, wraps name in place (no lift) and keeps it: once another arm leads, p's sections
        freeze and the grip stays on, so p steadies name while the other arm works."""
        yield from self.lead(p)
        k, b = self.arm[p], self.bot[p]; r = k.r
        W, R, t = k.grasp_frame(name)
        b.suck = 0
        if not self.pinned:  # pinned: another arm is holding on, so come in short and low
            yield from k.transit()
            yield from r.hand(0, 0, 0.6)
            yield from r.move(W - 0.30 * t + [0, 0, 0.14], R, 3.0, 'full')
        else: yield from r.hand(0, 0, 0.6)
        yield from r.move(W - 0.12 * t + [0, 0, 0.03], R, 1.6, 'full')
        yield from r.hand(0.15, 0.15, 0.4)
        W, R, t = k.grasp_frame(name)
        yield from r.move(W, R, 1.6); yield from r.settle(0.006, 1.2)
        b.suck = 1.0
        yield from r.hand(HOOK, HOOK, 1.0); yield from r.wait(0.3)
        k.weld(name, True); k.held = name; k.update_hold(); self.pose[p] = 'hold'

    def hold_local(self, p, name):
        """While another arm leads, p reaches name with its own sections and spool only (the gantry is pinned) and
        grips it in place."""
        k, b = self.arm[p], self.bot[p]; r = k.r
        if self.pose[p] == 'stow': yield from self.shape(p, (0, 0, 0, 0, 0, 0), 1.5)  # uncoil first: from the coil the IK gets stuck
        b.go_local(); b.suck = 0
        W, R, t = k.grasp_frame(name)
        yield from r.hand(0, 0, 0.6)
        yield from r.move(W + [0, 0, 0.05], R, 2.5, 'none')  # position only: sections + spool can't also set the roll
        W, R, t = k.grasp_frame(name)
        yield from r.move(W, R, 1.4); yield from r.settle(0.008, 1.5)
        miss = np.linalg.norm(b.wrist()[0] - W)
        body = GRASP[name][1]
        if miss > 0.04 and not (miss < 0.15 and p in self.touching(body)):  # suckers latch wherever the arm touches
            k.say(f'Missed the {name} by {miss * 100:.0f} cm.'); raise GraspFailed(name)
        b.suck = 1.0
        yield from r.hand(HOOK, HOOK, 1.0); yield from r.wait(0.3)
        if p not in self.touching(body) and miss > 0.04: k.say(f'Lost the {name}.'); raise GraspFailed(name)
        k.weld(name, True); k.held = name; k.update_hold(); self.pose[p] = 'hold'

    def release_local(self, p):
        """p lets go in place, backs its tip off on local IK, then coils up."""
        k, b = self.arm[p], self.bot[p]; r = k.r
        if k.held: k.weld(k.held, False)
        b.suck = 0; k.held = None
        yield from r.hand(0, 0, 0.8)
        yield from r.move(b.tp - 0.08 * (-b.tR[:, 2]) + [0, 0, 0.08], None, 1.2)
        yield from self.stow(p, 2.0)

    def let_go(self, p):
        """p takes the gantry back, opens its grip in place and backs off."""
        yield from self.lead(p)
        yield from self.arm[p].release()
        self.pose[p] = 'straight'

    def pin(self, win=PIN_WIN):
        """Keep the gantry within win of where it is now (x, y, drop, twist) for every arm's IK: an arm that is
        holding something follows a few cm of hub motion on its soft sections, not a trip across the counter."""
        q = np.array([self.d.ctrl[a] for a in self.base]); self.pinned = True
        for b in self.R.bots:
            b.lo[:4] = np.maximum(self.lo0[:4], q - win); b.hi[:4] = np.minimum(self.hi0[:4], q + win)

    def unpin(self):
        self.pinned = False
        for b in self.R.bots: b.lo[:], b.hi[:] = self.lo0, self.hi0

    def stir_held(self, holder='c_'):
        """B stirs while C holds a pot handle so the spoon can't drag the pot round the burner. B puts the spoon in
        first; then the gantry is pinned and C reaches the handle with its own sections and spool."""
        kb = self.arm['b_']
        if self.c.lid_on(): yield from self.seq(self.lead('a_'), self.c.lid_off())  # a lid held aloft would swing into things here
        yield from self.lead('b_')
        def grab():
            self.pin(); self.arm[holder].say('Holding the pot steady.')
            yield from self.hold_local(holder, self.nearest(holder, ('pot_l', 'pot_r')))
        def done():
            yield from self.release_local(holder); self.unpin()
        yield from kb.stir(during=grab, after=done)

    def salt_lid(self, put_back=True):
        """A holds the lid up out of the way while C salts, then puts it back (or on the rest if the pot is to stay
        open)."""
        had = self.c.lid_on()
        if had: yield from self.lid_aside()
        yield from self.lead('c_')
        yield from self.arm['c_'].salt()
        if not had: return
        if put_back: yield from self.lid_back()
        else:
            yield from self.lead('a_')
            yield from self.arm['a_'].carry(self.c.lid_rest); yield from self.arm['a_'].release()

    def lid_aside(self):
        """A lifts the lid off and keeps it up out of the way (no trip to a lid rest)."""
        ka = self.arm['a_']
        yield from self.lead('a_')
        ka.say('Lifting the lid and holding it.')
        yield from ka.grasp('lid')
        yield from ka.r.move(ka.r.bot.tp + [0, 0, 0.15], None, 1.2)
        yield from self.tuck('a_')

    def lid_back(self):
        """A, still holding the lid, puts it back on the pot."""
        ka = self.arm['a_']
        yield from self.lead('a_')
        ka.say('Putting the lid back on.')
        yield from ka.carry(ka.lid_home + [0, 0, 0.03], lift=0.10)
        yield from ka.r.settle(0.003, 1.5)
        yield from ka.r.move(ka.obj_to_wrist(ka.lid_home + [0, 0, 0.006]), None, 1.2)
        yield from ka.r.settle(0.004, 0.8)
        yield from ka.release()

    def nearest(self, p, names):
        base = self.c.bpos(f'{p}tentacle')
        return min(names, key=lambda n: np.linalg.norm(self.c.spos(GRASP[n][0])[:2] - base[:2]))

    def par(self, *gens):
        gens = [g for g in gens if g is not None]
        while gens:
            alive = []
            for g in gens:
                try: next(g); alive.append(g)
                except StopIteration: pass
            gens = alive
            if gens: yield

    def seq(self, *gens):
        for g in gens: yield from g

    def task(self, name):
        if name == 'team': return self.routine()
        if name == 'jar': return self.jar()
        if name == 'home': return self.seq(self.lead('a_'), self.c.home())
        p = self.OWNER.get(name, 'a_')
        pre = self.task('lid_off') if name in ('salt', 'stir') and self.c.lid_on() else iter(())
        return self.seq(pre, self.lead(p), self.arm[p].task(name))

    # --- base moves without IK (all three arms act together) -----------------
    def base_move(self, x, y, drop, twist=None, dur=2.5):
        for b in self.R.bots: b.lead = b.local = False
        q0 = np.array([self.d.ctrl[a] for a in self.base])
        q1 = np.array([x, y, drop, q0[3] if twist is None else twist])
        n = max(1, int(dur / CTRL_DT))
        for k in range(1, n + 1):
            s = minjerk(k / n)
            for a, v in zip(self.base, q0 + s * (q1 - q0)): self.d.ctrl[a] = v
            yield

    def wrap_carry(self, name, to, grip_dz, rest_z, label):
        """All three arms close around name like a soft multi-finger hand; the hub carries it to to and sets it
        down with its origin at rest_z. grip_dz: hub joint height above the body origin for the wrap."""
        c = self.c; m, d = self.m, self.d
        jb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        hub = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'hub')
        self.phase = name; self.say_all(f'Picking up the {label} together.')
        jp = d.xpos[jb].copy()
        grip_drop = HUB_Z0 - (jp[2] + grip_dz)
        yield from self.base_move(d.qpos[self.qadr('gx')], d.qpos[self.qadr('gy')], 0.05, twist=0.0, dur=2.0)
        yield from self.par(*(self.shape(p, OPEN) for p in ARMS))
        yield from self.base_move(jp[0], jp[1], 0.05, dur=3.0)
        yield from self.base_move(jp[0], jp[1], grip_drop, dur=2.5)
        yield from self.par(*(self.shape(p, WRAP, 1.8) for p in ARMS))
        for _ in range(int(0.4 / CTRL_DT)): yield
        touching = self.touching(name)
        if len(touching) < 2:
            self.say_all(f'Only {len(touching)} arm(s) on the {label}; letting go.')
            yield from self.par(*(self.shape(p, OPEN) for p in ARMS)); raise GraspFailed(name)
        e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f'grip_hub_{name}')
        R1 = d.xmat[hub].reshape(3, 3)
        m.eq_data[e, 0:3] = 0; m.eq_data[e, 3:6] = R1.T @ (d.xpos[jb] - d.xpos[hub])
        q = np.zeros(4); mujoco.mju_mat2Quat(q, (R1.T @ d.xmat[jb].reshape(3, 3)).flatten()); m.eq_data[e, 6:10] = q; m.eq_data[e, 10] = 1
        d.eq_active[e] = 1
        self.say_all(f'{label.capitalize()} wrapped by {len(touching)} arms.')
        yield from self.base_move(jp[0], jp[1], grip_drop - 0.2, dur=2.0)
        yield from self.base_move(to[0], to[1], grip_drop - 0.2, dur=3.5)
        put = d.qpos[self.qadr('drop')] + d.xpos[jb][2] - rest_z
        yield from self.base_move(to[0], to[1], min(put, 0.85), dur=2.5)
        for _ in range(int(0.3 / CTRL_DT)): yield
        d.eq_active[e] = 0
        yield from self.par(*(self.shape(p, SPREAD, 2.5) for p in ARMS))  # uncurl outward from under the jar
        for _ in range(int(2.0 / CTRL_DT)):
            if not self.touching(name): break
            yield
        yield from self.base_move(to[0], to[1], 0.05, dur=2.0)
        self.say_all(f'{label.capitalize()} moved.')
        for p in ARMS: self.pose[p] = 'open'
        yield from self.lead('a_'); self.phase = 'done'

    def jar(self, to=(-0.62, 0.12)):
        yield from self.wrap_carry('jar', to, JAR_GRIP_DZ, self.c.cz + model.JAR_H / 2 + 0.004, 'flour jar')

    def carry_pot(self, arms=('a_', 'c_'), to=None):
        """Two arms take a handle each and the hub carries the full pot (about 2.4 kg) off the burner to the trivet."""
        to = np.array(model.WORLD['hub_trivet'] if to is None else to, float)
        p, q = arms
        if self.nearest(p, ('pot_l', 'pot_r')) == 'pot_r': p, q = q, p
        self.say_all('Lifting the pot off the burner together.')
        yield from self.hold(p, 'pot_l')
        self.pin(); self.bot[p].go_local()
        yield from self.hold_local(q, 'pot_r')
        self.unpin()
        for k in (p, q): self.bot[k].lead = False
        pot = self.c.bpos('pot'); x, y, dr, tw = [self.d.ctrl[a] for a in self.base]
        rest = self.c.cz + 0.012 + 0.002  # pot base on the trivet
        tx, ty = x + to[0] - pot[0], y + to[1] - pot[1]
        yield from self.base_move(x, y, max(0.0, dr - 0.30), tw, 2.5)  # high enough to clear the crock and spoon
        yield from self.base_move(tx, ty, max(0.0, dr - 0.30), tw, 4.0)
        for _ in range(int(1.0 / CTRL_DT)): yield  # let the swing die down, then correct for the soft arms' sag
        e = to - self.c.bpos('pot')[:2]
        tx, ty = tx + e[0], ty + e[1]
        yield from self.base_move(tx, ty, max(0.0, dr - 0.30), tw, 1.2)
        yield from self.base_move(tx, ty, min(0.85, self.d.ctrl[self.base[2]] + self.c.bpos('pot')[2] - rest), tw, 2.5)
        for _ in range(int(0.4 / CTRL_DT)): yield
        for k in (p, q):
            self.arm[k].weld(self.arm[k].held, False); self.arm[k].held = None; self.bot[k].suck = 0
        yield from self.par(self.shape(p, (*self.bot[p].vals()[4:8], 0, 0), 0.8), self.shape(q, (*self.bot[q].vals()[4:8], 0, 0), 0.8))
        yield from self.base_move(tx, ty, dr - 0.3, tw, 2.0)
        self.say_all('Pot is on the trivet.')
        yield from self.par(self.stow(p), self.stow(q))

    def qadr(self, j): return self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)]

    def say_all(self, msg): self._say(f'All arms: {msg}')

    def _say(self, msg):
        self.msgs.append({'t': self.d.time, 'who': 'bot', 'text': msg})
        self.c.events.append((self.d.time, msg)); self.c.log(f'[{self.d.time:6.1f}s] {msg}')

    # --- recipe -----------------------------------------------------------------
    def routine(self):
        c = self.c
        try:
            c.auto_paused = True
            for name in ('stove_on', 'lid_off', 'stir', 'salt', 'stove_off', 'lid_on'):
                self.phase = name
                yield from self.task(name)
            self.phase = 'park'
            yield from self.task('home')
            self.phase = 'done'
        except GraspFailed:
            self.phase = 'putting things back'; self._say('Stopping the recipe and putting things back.')
            for p, k in self.arm.items():
                if k.held is None: continue
                yield from self.lead(p)
                if k.held in ('salt', 'lid'):
                    yield from k.carry(k.salt_home + [0, 0, 0.004] if k.held == 'salt' else k.lid_rest, dur=3.0, lift=0.08)
                yield from k.release()
            if c.stove_on: yield from self.seq(self.lead('a_'), c.poke(False))
            self.phase = 'done'
            raise
        finally:
            c.auto_paused = False


JAR_GRIP_DZ = 0.82  # hub joint height above the jar centre for the three-arm wrap


if __name__ == '__main__':
    import sys, time
    H = Hub(); t0 = time.time(); n = 0
    gen = H.jar() if 'jar' in sys.argv else H.seq(H.routine(), H.jar())
    for _ in gen:
        H.R.step(); n += 1
        if n % 250 == 0: print(f'{H.d.time:6.1f} {H.phase}', flush=True)
    c = H.c
    print(f'done sim {H.d.time:.1f}s wall {time.time() - t0:.0f}s lid_on={c.lid_on()} stove={c.stove_on}')
    for n in ('lid', 'salt', 'spoon', 'jar'): print(n, c.bpos(n).round(3))

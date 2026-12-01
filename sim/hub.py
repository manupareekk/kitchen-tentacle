"""Three tentacles on one hub, carried by one light ceiling gantry (model.build(hub=True)).

One arm at a time leads: its IK drives the shared gantry (x, y, drop, twist), its own sections and its own
extend/retract spool. The others either stow, keep holding what they hold, or work on local IK (sections +
spool) while the gantry stays put. The combined tasks:
    stir_lid   A holds the lid up while B stirs
    stir_salt  A holds the lid up while B stirs and then C salts
    salt_lid   A holds the lid up while C salts
    carry_pot  A takes the lid off; B and C take a handle each and the hub carries the pot to the trivet
    open_jar   A and C wrap the jar; B reels itself up to cap height and unscrews the cap (a friction thread)
    jar        all three wrap the flour jar and the hub moves it

    python sim/hub.py          # the combined routine, headless, prints a log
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
LEVEL_S = 1.3  # S-bend that folds a holding arm up without turning what it holds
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
        self.leader = 'a_'; self.pose = {p: 'straight' for p in ARMS}; self.phase = 'idle'; self.untuck = {}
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
            v = self.untuck.pop(p, (0.3, 0.0, 0.3, 0.0))
            yield from self.shape(p, (*v, *self.bot[p].hand), 1.6)  # uncoil, keep the grip
            self.pose[p] = 'straight'
        for q in ARMS:
            if q not in busy: self.pose[q] = 'straight' if q == p else 'stow'
        self.bot[p].take_lead(); self.leader = p

    def tuck(self, p, level=False):
        """p keeps its grip and curls up so the object rides with the hub, clear of the counter. level: S-bend the two
        sections against each other and reel the arm in instead, so the held object (the lid) stays right side up."""
        self.bot[p].lead = self.bot[p].local = False
        if not level:
            yield from self.shape(p, TUCK, 1.6); self.pose[p] = 'tuck'; return
        v = np.array([self.d.ctrl[a] for a in self.sec[p]]); self.untuck[p] = v
        yield from self.par(self.shape(p, (*(v + [LEVEL_S, 0, -LEVEL_S, 0]), *self.bot[p].hand), 1.6),
                            self.spool(p, -model.EXT_RETRACT, 1.6))
        self.pose[p] = 'tuck'

    def clear(self):
        """Between tasks: coil every free arm, pay the spools back out to 0 and lift the hub straight up, so the next
        trip never drags an arm across the pot."""
        free = [q for q in ARMS if self.pose[q] not in ('hold', 'tuck')]
        x, y = self.d.ctrl[self.base[0]], self.d.ctrl[self.base[1]]
        if self.d.ctrl[self.base[2]] > 0.1: yield from self.base_move(x, y, 0.05, dur=2.0)  # up first, arms as they are
        yield from self.par(*(self.shape(q, STOW) for q in free), *(self.spool(q, 0.0) for q in free))
        for q in free: self.bot[q].lead = self.bot[q].local = False; self.pose[q] = 'stow'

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

    def unwrap(self, p):
        self.bot[p].suck = 0
        yield from self.shape(p, SPREAD, 2.0)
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

    def open_jar(self, holders=('a_', 'c_'), turner='b_'):
        """The hub parks right over the jar. Two arms wrap the jar body (contact + suckers, no weld) so the thread
        friction can't spin it; the third pulls itself up its spool to cap height and drags the cap rim round in
        quarter-turn strokes until the cap comes off the thread, then lifts it away."""
        kt, bt = self.arm[turner], self.bot[turner]
        rc = model.JAR_R + 0.03
        ring = lambda a, dz=0.02: self.c.bpos('jar_cap') + [rc * np.cos(a), rc * np.sin(a), dz]
        names = ' and '.join(ARMS[h] for h in holders)
        self._say(f'{names} hold the jar, {ARMS[turner]} unscrews the cap.')
        jp = self.c.bpos('jar'); grip_drop = HUB_Z0 - (jp[2] + JAR_GRIP_DZ)
        x, y = self.d.qpos[self.qadr('gx')], self.d.qpos[self.qadr('gy')]
        yield from self.base_move(x, y, 0.05, twist=0.0, dur=2.0)
        yield from self.par(*(self.shape(p, OPEN) for p in ARMS))
        yield from self.base_move(jp[0], jp[1], 0.05, dur=3.0)
        yield from self.base_move(jp[0], jp[1], grip_drop, dur=2.5)
        for h in holders: self.arm[h].say('Holding the jar.')
        yield from self.par(*(self.shape(p, WRAP, 1.8) for p in ARMS))  # all three close at once so no single arm shoves the jar over
        for _ in range(int(0.4 / CTRL_DT)): yield
        on = (self.touching('jar') | self.touching('jar_cap')) & set(holders)
        if len(on) < len(holders):
            off = self.d.xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'hub')][:2] - self.c.bpos('jar')[:2]
            self._say(f'Only {len(on)} holding arm(s) on the jar (hub {100 * np.linalg.norm(off):.0f} cm off centre); letting go.')
            yield from self.par(*(self.unwrap(p) for p in ARMS)); raise GraspFailed('jar')
        for h in holders: self.bot[h].suck = 1.0
        self.lock('jar', True)
        yield from self.shape(turner, OPEN, 1.5)  # the turner lets go; the two holders keep the jar
        u = self.c.bpos(f'{turner}tentacle') - self.c.bpos('jar_cap'); a0 = np.arctan2(u[1], u[0])
        bt.go_local(); bt.mode = 'none'
        yield from kt.r.move(ring(a0, 0.06), None, 2.0); yield from kt.r.settle(0.01, 1.5)
        kt.say('Unscrewing the cap.')
        a = a0
        for _ in range(10):
            yield from kt.r.move(ring(a), None, 0.6); self.turn_grip(turner, True)
            yield from kt.r.path(lambda s_, a=a: (ring(a + s_ * np.pi / 2), None), 1.6)
            if not self.d.eq_active[self.eq_thread]: break  # off the thread: keep pinching the rim
            self.turn_grip(turner, False)
            yield from kt.r.move(ring(a + np.pi / 2, 0.08), None, 0.5)  # up off the rim, then back round clear of the cap
            yield from kt.r.path(lambda s_, a=a: (self.c.bpos('jar_cap') + [(rc + 0.04) * np.cos(a + (1 - s_) * np.pi / 2), (rc + 0.04) * np.sin(a + (1 - s_) * np.pi / 2), 0.08], None), 0.8)
        if self.d.eq_active[self.eq_thread]:
            self._say('The cap will not turn.'); self.lock('jar', False)
            yield from self.par(*(self.unwrap(h) for h in holders)); raise GraspFailed('jar_cap')
        yield from kt.r.move(bt.tp + [0, 0, 0.08], None, 1.0)
        rest_z = self.c.cz + model.JAR_H / 2 + 0.004  # the wrap may have lifted the jar a little: set it back down
        x, y, dr, tw = [self.d.ctrl[a_] for a_ in self.base]
        yield from self.base_move(x, y, min(0.85, dr + self.c.bpos('jar')[2] - rest_z), tw, 2.0)
        self.lock('jar', False)
        yield from self.par(*(self.unwrap(h) for h in holders))
        yield from self.lead(turner); bt.mode = 'none'
        put = self.c.bpos('jar') + [0.0, -0.30, 0]; put[2] = self.c.cz + model.CAP_H / 2 + 0.01
        off = bt.wrist()[0] - self.c.bpos('jar_cap')
        hi = self.c.bpos('jar_cap')[2] + 0.10 - put[2]  # carry the cap over at rim height + 10 cm, never across the jar
        yield from kt.r.move(self.c.bpos('jar_cap') + off + [0, 0, 0.10], None, 1.0)
        yield from kt.r.move(put + off + [0, 0, hi], None, 2.5)
        yield from kt.r.move(put + off + [0, 0, 0.10], None, 1.0)
        yield from kt.r.move(put + off, None, 1.5); yield from kt.r.settle(0.005, 1.0)
        self.turn_grip(turner, False)
        yield from kt.r.move(bt.tp + [0, 0, 0.12], None, 1.0)
        x, y = self.d.ctrl[self.base[0]], self.d.ctrl[self.base[1]]
        yield from self.base_move(x, y, 0.05, dur=2.0)  # straight up before coiling: the coil sweeps a wide arc
        yield from self.stow(turner)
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

    def pin(self, win=PIN_WIN):
        """Keep the gantry within win of where it is now (x, y, drop, twist) for every arm's IK: an arm that is
        holding something follows a few cm of hub motion on its soft sections, not a trip across the counter."""
        q = np.array([self.d.ctrl[a] for a in self.base]); self.pinned = True
        for b in self.R.bots:
            b.lo[:4] = np.maximum(self.lo0[:4], q - win); b.hi[:4] = np.minimum(self.hi0[:4], q + win)

    def unpin(self):
        self.pinned = False
        for b in self.R.bots: b.lo[:], b.hi[:] = self.lo0, self.hi0

    def stir_lid(self):
        """A holds the lid up out of the way while B stirs, then puts it back: no trip to a lid rest."""
        had = self.c.lid_on()
        if had: yield from self.lid_aside()
        yield from self.lead('b_')
        yield from self.arm['b_'].stir()
        if had: yield from self.lid_back()

    def stir_salt(self, put_back=True):
        """A holds the lid up the whole time while B stirs and then C salts; one lid trip instead of two. The lid
        goes back on the pot, or onto the rest when the pot is about to be carried."""
        had = self.c.lid_on()
        if had: yield from self.lid_aside()
        yield from self.lead('b_'); yield from self.arm['b_'].stir()
        yield from self.lead('c_'); yield from self.arm['c_'].salt()
        if not had: return
        if put_back: yield from self.lid_back()
        else:
            yield from self.lead('a_'); self.arm['a_'].say('Lid onto the rest: the pot is going to the trivet.')
            yield from self.par(self.spool('b_', -0.2), self.spool('c_', -0.2))  # reel the coiled arms up off the pot rim
            yield from self.place_upright('a_', self.c.lid_rest); yield from self.set_down('a_')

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

    def place_upright(self, p, pos, lift=0.12):
        """Carry what p holds to pos turned right side up (tucking the arm turns a held lid over)."""
        k = self.arm[p]; r = k.r; k.update_hold()
        bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, GRASP[k.held][1])
        x = self.d.xmat[bid].reshape(3, 3)[:, 0].copy(); x[2] = 0
        if np.linalg.norm(x) < 1e-3: x = np.array([1.0, 0, 0])
        R = frame(x, [0, 0, 1]) @ k.hold_off[1].T
        yield from r.move(k.obj_to_wrist(pos + [0, 0, lift], R), R, 3.0, 'full')
        yield from r.move(k.obj_to_wrist(pos + [0, 0, 0.01], R), R, 1.6); yield from r.settle(0.006, 1.0)

    def set_down(self, p):
        """p lets go of what it holds and the hub rises straight up. Kitchen.release backs the hand off sideways, which
        swings the coiled arms across whatever sits next to the object; this never moves the hub sideways."""
        k = self.arm[p]; b = k.r.bot; m = self.m
        if k.held: k.weld(k.held, False)
        b.suck = 0
        hand = [g for g in range(m.ngeom) if m.geom_bodyid[g] in k.hand_bodies]
        saved = [(m.geom_contype[g], m.geom_conaffinity[g]) for g in hand]
        for g in hand: m.geom_contype[g] = m.geom_conaffinity[g] = 0
        try:
            yield from k.r.hand(0, 0, 1.0); k.held = None
            b.lead = b.local = False
            x, y, dr, tw = [self.d.ctrl[a] for a in self.base]
            yield from self.base_move(x, y, max(0.05, dr - 0.35), tw, 2.0)
            for _ in range(6):
                if not k.overlaps(hand): break
                yield from self.base_move(x, y, max(0.05, self.d.ctrl[self.base[2]] - 0.06), tw, 0.6)
        finally:
            for g, (ct, ca) in zip(hand, saved): m.geom_contype[g], m.geom_conaffinity[g] = ct, ca
        yield from self.stow(p)

    def lid_aside(self):
        """A lifts the lid off and keeps it up out of the way (no trip to a lid rest)."""
        ka = self.arm['a_']
        yield from self.lead('a_')
        ka.say('Lifting the lid and holding it.')
        yield from ka.grasp('lid')
        yield from ka.r.move(ka.r.bot.tp + [0, 0, 0.15], None, 1.2)
        yield from self.tuck('a_', level=True)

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
        hub_tasks = {'jar': self.jar, 'open_jar': self.open_jar, 'pot': self.carry_pot,
                     'stir': self.stir_lid,   # A holds the lid up while B stirs
                     'salt': self.salt_lid}   # A holds the lid up while C salts
        if name in hub_tasks: return self.seq(self.clear(), hub_tasks[name]())  # clear() pays every spool back out
        if name == 'home': return self.seq(self.lead('a_'), self.c.home())
        p = self.OWNER.get(name, 'a_')
        if name in ('stove_on', 'stove_off'): return self.seq(self.clear(), self.lead(p), self.arm[p].task(name))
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
        e = self.lock(name, True)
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

    def spool(self, p, v, dur=1.0):
        """Ramp p's own extend/retract axis to v (negative pulls the arm up into the hub)."""
        a = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, f'{p}a_ext'); v0 = self.d.ctrl[a]
        n = max(1, int(dur / CTRL_DT))
        for k in range(1, n + 1):
            self.d.ctrl[a] = v0 + minjerk(k / n) * (v - v0); yield

    def lock(self, name, on):
        """Suckers latched after a contact-checked wrap: weld name to the hub where it is now."""
        m, d = self.m, self.d
        jb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name); hub = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'hub')
        e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f'grip_hub_{name}')
        if on:
            R1 = d.xmat[hub].reshape(3, 3)
            m.eq_data[e, 0:3] = 0; m.eq_data[e, 3:6] = R1.T @ (d.xpos[jb] - d.xpos[hub])
            q = np.zeros(4); mujoco.mju_mat2Quat(q, (R1.T @ d.xmat[jb].reshape(3, 3)).flatten()); m.eq_data[e, 6:10] = q; m.eq_data[e, 10] = 1
        d.eq_active[e] = int(on)
        return e

    def jar(self, to=(-0.62, 0.12)):
        yield from self.wrap_carry('jar', to, JAR_GRIP_DZ, self.c.cz + model.JAR_H / 2 + 0.004, 'flour jar')

    def carry_pot(self, arms=('b_', 'c_'), to=None):
        """Two arms take a handle each and the hub carries the full pot (about 2.4 kg) off the burner to the trivet."""
        to = np.array(model.WORLD['hub_trivet'] if to is None else to, float)
        p, q = arms
        if self.nearest(p, ('pot_l', 'pot_r')) == 'pot_r': p, q = q, p
        lid = self.c.lid_on()
        if lid:
            self.arm['a_'].say('Taking the lid off so it can\'t slide off on the way.')
            yield from self.seq(self.lead('a_'), self.arm['a_'].lid_off(), self.arm['a_'].transit())
            yield from self.stow('a_')
        idle = [k for k in ARMS if k not in (p, q)]
        yield from self.par(*(self.spool(k, -model.EXT_RETRACT) for k in idle))  # idle arm rides up, clear of pot and props
        self.say_all('Lifting the pot off the burner together.')
        yield from self.hold(p, 'pot_l')
        self.arm[p].weld('pot_l', False)  # suckers only while q comes in: p's soft arm can't tip the pot off the burner
        self.pin()
        yield from self.spool(q, -model.EXT_RETRACT)  # the hub is low now: q uncoils reeled up, clear of the salt and pot
        yield from self.hold(q, 'pot_r')  # p keeps its handle on local IK while q's IK nudges the pinned gantry
        self.arm[p].weld('pot_l', True); self.arm[p].update_hold()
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
        yield from self.base_move(tx, ty, min(0.85, self.d.ctrl[self.base[2]] + self.c.bpos('pot')[2] - rest - 0.04), tw, 2.5)
        for _ in range(int(0.8 / CTRL_DT)): yield
        e = to - self.c.bpos('pot')[:2]; tx, ty = tx + e[0], ty + e[1]  # hovering 4 cm up: one more sag correction
        yield from self.base_move(tx, ty, self.d.ctrl[self.base[2]], tw, 1.0)
        for _ in range(int(0.5 / CTRL_DT)): yield
        yield from self.base_move(tx, ty, min(0.85, self.d.ctrl[self.base[2]] + self.c.bpos('pot')[2] - rest), tw, 1.2)
        for _ in range(int(0.4 / CTRL_DT)): yield
        for k in (p, q):
            self.arm[k].weld(self.arm[k].held, False); self.arm[k].held = None; self.bot[k].suck = 0
        m = self.m; hand = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.arm[p].hand_bodies | self.arm[q].hand_bodies]
        saved = [(m.geom_contype[g], m.geom_conaffinity[g]) for g in hand]
        for g in hand: m.geom_contype[g] = m.geom_conaffinity[g] = 0  # unwrapping arms slide off the handles, never drag the pot
        try:
            yield from self.par(*(self.spool(k, -model.EXT_RETRACT, 1.5) for k in (p, q)),  # reel the arms up off the handles
                                *(self.shape(k, (*self.bot[k].vals()[4:8], 0, 0), 1.5) for k in (p, q)))
            yield from self.base_move(tx, ty, dr - 0.3, tw, 2.0)
            for _ in range(6):
                if not (self.arm[p].overlaps(hand)): break
                yield from self.base_move(tx, ty, max(0.05, self.d.ctrl[self.base[2]] - 0.06), tw, 0.6)
        finally:
            for g, (ct, ca) in zip(hand, saved): m.geom_contype[g], m.geom_conaffinity[g] = ct, ca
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
            for name, g in (('stove_on', lambda: self.task('stove_on')), ('stir + salt', lambda: self.stir_salt(put_back=False)),
                            ('stove_off', lambda: self.task('stove_off')), ('open jar', self.open_jar), ('pot', self.carry_pot)):
                self.phase = name
                yield from self.clear()
                yield from g()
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
    gen = H.jar() if 'jar' in sys.argv else H.routine()
    for _ in gen:
        H.R.step(); n += 1
        if n % 250 == 0: print(f'{H.d.time:6.1f} {H.phase}', flush=True)
    c = H.c
    print(f'done sim {H.d.time:.1f}s wall {time.time() - t0:.0f}s lid_on={c.lid_on()} stove={c.stove_on}')
    for n in ('lid', 'salt', 'spoon', 'jar'): print(n, c.bpos(n).round(3))

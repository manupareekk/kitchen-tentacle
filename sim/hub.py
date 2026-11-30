"""Three tentacles on one hub, carried by one light ceiling gantry (model.build(hub=True)).

One arm at a time leads: its IK drives the shared gantry (x, y, drop, twist) and its own sections. The other two
are followers: their sections hold a stowed curl so they stay clear of the counter. For the flour jar all three
arms close around it together and the hub carries it.

    python sim/hub.py          # soup routine + jar move, headless, prints a log
"""
import numpy as np, mujoco
import model
from control import Runner, CTRL_DT, frame, minjerk
from kitchen import Kitchen, GraspFailed, Z

ARMS = {'a_': 'Arm A', 'b_': 'Arm B', 'c_': 'Arm C'}
STOW = (1.3, 0.0, 1.6, 0.0, 3.0, 3.5)  # s0x s0y s1x s1y, hand curl (s2, s3): coiled outward and up
OPEN = (0.35, 0.0, 0.25, 0.0, 0.0, 0.0)
SPREAD = (0.7, 0.0, 0.8, 0.0, 2.0, 2.0)
WRAP = (-0.2, 0.0, -0.5, 0.0, -2.0, -2.5)  # proximal in a little, distal coils round the jar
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
        """Hand the gantry to arm p: the old leader coils up, p uncoils, then p's IK takes over."""
        if self.leader == p and self.bot[p].lead and all(self.pose[q] == 'stow' for q in ARMS if q != p): return
        old = self.leader
        if self.bot[old].lead:
            yield from self.arm[old].transit()  # lift clear before the old leader coils up
            self.bot[old].lead = False
        yield from self.par(*(self.shape(q, STOW) for q in ARMS if q != p and self.pose[q] != 'stow'),
                            self.shape(p, (0, 0, 0, 0, 0, 0)) if self.pose[p] != 'straight' else None)
        for q in ARMS: self.pose[q] = 'straight' if q == p else 'stow'
        self.bot[p].take_lead(); self.leader = p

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

    def jar_contacts(self):
        m, d = self.m, self.d; jar = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'jar'); hit = set()
        for c in d.contact[:d.ncon]:
            for g1, g2 in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if m.geom_bodyid[g1] == jar:
                    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g2]) or ''
                    if n[:2] in ARMS: hit.add(n[:2])
        return hit

    def jar(self, to=(-0.62, 0.12)):
        """All three arms close around the flour jar like a soft multi-finger hand; the hub carries it."""
        c = self.c; m, d = self.m, self.d
        jb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'jar')
        hub = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'hub')
        self.phase = 'jar'; self.say_all('Picking up the flour jar together.')
        jp = d.xpos[jb].copy()
        lift_drop = HUB_Z0 - (jp[2] + 0.95)
        grip_drop = HUB_Z0 - (jp[2] + JAR_GRIP_DZ)
        yield from self.base_move(d.qpos[self.qadr('gx')], d.qpos[self.qadr('gy')], 0.05, twist=0.0, dur=2.0)
        yield from self.par(*(self.shape(p, OPEN) for p in ARMS))
        yield from self.base_move(jp[0], jp[1], 0.05, dur=3.0)
        yield from self.base_move(jp[0], jp[1], grip_drop, dur=2.5)
        yield from self.par(*(self.shape(p, WRAP, 1.8) for p in ARMS))
        for _ in range(int(0.4 / CTRL_DT)): yield
        touching = self.jar_contacts()
        if len(touching) < 2:
            self.say_all(f'Only {len(touching)} arm(s) on the jar; letting go.')
            yield from self.par(*(self.shape(p, OPEN) for p in ARMS)); raise GraspFailed('jar')
        e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, 'grip_hub_jar')
        R1 = d.xmat[hub].reshape(3, 3)
        m.eq_data[e, 0:3] = 0; m.eq_data[e, 3:6] = R1.T @ (d.xpos[jb] - d.xpos[hub])
        q = np.zeros(4); mujoco.mju_mat2Quat(q, (R1.T @ d.xmat[jb].reshape(3, 3)).flatten()); m.eq_data[e, 6:10] = q; m.eq_data[e, 10] = 1
        d.eq_active[e] = 1
        self.say_all(f'Jar wrapped by {len(touching)} arms.')
        yield from self.base_move(jp[0], jp[1], grip_drop - 0.2, dur=2.0)
        yield from self.base_move(to[0], to[1], grip_drop - 0.2, dur=3.5)
        rest_z = c.cz + model.JAR_H / 2 + 0.004  # lower until the jar sits on the counter
        put = d.qpos[self.qadr('drop')] + d.xpos[jb][2] - rest_z
        yield from self.base_move(to[0], to[1], min(put, 0.85), dur=2.5)
        for _ in range(int(0.3 / CTRL_DT)): yield
        d.eq_active[e] = 0
        yield from self.par(*(self.shape(p, SPREAD, 2.5) for p in ARMS))  # uncurl outward from under the jar
        for _ in range(int(2.0 / CTRL_DT)):
            if not self.jar_contacts(): break
            yield
        yield from self.base_move(to[0], to[1], 0.05, dur=2.0)
        self.say_all('Jar moved.')
        for p in ARMS: self.pose[p] = 'open'
        yield from self.lead('a_'); self.phase = 'done'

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

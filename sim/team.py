"""Three tentacles on one pair of ceiling rails, in the full room model (model.build(room=True)).

Each arm has its own bridge, so bridges keep their left-to-right order and stay apart; the script below
schedules the arms so they never need to pass each other.

    python sim/team.py          # runs the cooking routine headless and prints a log
"""
import numpy as np, mujoco
import model
from control import Runner, CTRL_DT, frame
from kitchen import Kitchen, GraspFailed, Z

ARMS = {'': 'Middle arm', 'r_': 'Right arm', 'l_': 'Left arm'}
MIN_GAP = 0.15  # bridge centre spacing at which the end trucks touch (truck half-length 0.075 m)


class Team:
    def __init__(self, log=print, m=None):
        self.m = m = m or mujoco.MjModel.from_xml_path(model.write(room=True))
        self.d = d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        self.R = Runner(m, d, prefixes=tuple(ARMS))
        self.c = Kitchen(m, d, log, runner=self.R)
        self.arm = {'': self.c, 'r_': Kitchen(m, d, log, prefix='r_', world=self.c), 'l_': Kitchen(m, d, log, prefix='l_', world=self.c)}
        self.c.autonomy = False
        say = self.c.say; self.msgs = []
        for p, k in self.arm.items():
            k.events = self.c.events
            k.say = lambda msg, n=ARMS[p]: (self.msgs.append({'t': d.time, 'who': 'bot', 'text': f'{n}: {msg}'}), say(f'{n}: {msg}'))
        self.arm['r_'].home_pos = [0.95, 0.15, 1.55]
        self.arm['l_'].home_pos = [-0.95, 0.15, 1.55]
        self.bx = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, p + 'gx')] for p in ('l_', '', 'r_')]
        self.x0 = [m.body_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p + 'bridge')][0] for p in ('l_', '', 'r_')]
        self.min_gap = np.inf; self.phase = 'idle'
        self.R.hooks.append(lambda r: self._gaps())

    def bridges(self):
        return [self.d.qpos[a] + x for a, x in zip(self.bx, self.x0)]

    def _gaps(self):
        x = self.bridges(); g = min(x[1] - x[0], x[2] - x[1])
        if g < self.min_gap: self.min_gap, self.min_gap_at = g, (round(self.d.time, 1), self.phase)

    def park(self, p, pos, dur=2.5):
        k = self.arm[p]
        yield from k.transit()
        yield from k.r.hand(0, 0, 0.6)
        yield from k.r.move(pos, frame([1, 0, 0], Z), dur, 'full')

    def par(self, *gens):
        gens = [g for g in gens if g is not None]
        while gens:
            alive = []
            for g in gens:
                try: next(g); alive.append(g)
                except StopIteration: pass
                except GraspFailed:  # abort the whole step; the caller decides how to recover
                    for h in gens:
                        if h is not g: h.close()
                    raise
            gens = alive
            if gens: yield

    def seq(self, *gens):
        for g in gens: yield from g

    def wait_until(self, cond):
        while not cond(): yield

    ARM_FOR = {'stove_on': 'r_', 'stove_off': 'r_', 'lid_off': 'r_', 'lid_on': 'r_', 'salt': 'l_', 'stir': ''}
    CLEAR = {'r_': {'l_': None, '': [-0.3, 0.55, 1.6]}, 'l_': {'r_': None, '': [0.5, 0.6, 1.6]}, '': {'l_': None, 'r_': None}}

    def task(self, name):
        """One brain task on the arm that owns it, after moving the other bridges out of its way."""
        if name == 'team': return self.routine()
        if name == 'home': return self.seq(self.par(self.park('l_', self.arm['l_'].home_pos), self.park('r_', self.arm['r_'].home_pos)), self.c.home())
        p = self.ARM_FOR[name]
        clear = [self.park(q, pos or self.arm[q].home_pos) for q, pos in self.CLEAR[p].items()]
        pre = self.task('lid_off') if name in ('salt', 'stir') and self.c.lid_on() else iter(())
        return self.seq(pre, self.par(*clear), self.arm[p].task(name))

    REST = {'salt': lambda k: k.salt_home + [0, 0, 0.004], 'lid': lambda k: k.lid_rest}

    def routine(self):
        auto, self.c.autonomy = self.c.autonomy, False  # the routine handles a boiling pot itself
        try:
            yield from self._routine()
        except GraspFailed:
            self.phase = 'putting things back'; self.c.say('Stopping the recipe and putting things back.')
            for p, k in self.arm.items():
                if k.held is None: continue
                yield from self.par(*(self.park(q, pos or self.arm[q].home_pos) for q, pos in self.CLEAR[p].items()))
                if k.held in self.REST: yield from k.carry(self.REST[k.held](k), dur=3.0, lift=0.08)
                yield from k.release()
            if self.c.stove_on:
                yield from self.seq(self.park('l_', self.arm['l_'].home_pos), self.park('', self.CLEAR['r_'][''], 2.5),
                                    self.arm['r_'].poke(False))
            self.phase = 'done'
            raise
        finally:
            self.c.autonomy = auto

    def _routine(self):
        """Stove + lid (right) while salt is fetched (left); stir (middle); salt (left); stove off + lid (right)."""
        c, r, l = self.c, self.arm['r_'], self.arm['l_']
        self.phase = 'stove + lid | fetch salt'
        yield from self.par(
            self.seq(self.park('', [0.12, 0.62, 1.6], 2.0),  # wait between the busy outer arms
                     self.wait_until(lambda: self.bridges()[2] > 0.9), self.park('', [0.26, 0.62, 1.6], 1.0),
                     self.wait_until(lambda: l.held == 'salt' and self.bridges()[0] < -0.3), self.park('', [0.0, 0.62, 1.6], 1.5)),
            self.seq(r.poke(True), r.lid_off(), self.park('r_', r.home_pos)),
            self.seq(self.wait_until(lambda: self.bridges()[1] > 0.24),  # middle bridge has made room
                     l.grasp('salt'), l.carry(np.array([-0.5, 0.12, 1.25]), dur=2.5, lift=0.1)))
        self.phase = 'stir'
        yield from c.stir()
        self.phase = 'salt'
        yield from self.park('', [0.5, 0.6, 1.6], 2.5)
        yield from l.salt(fetch=False)
        self.phase = 'lid on'
        yield from self.park('l_', l.home_pos)
        yield from self.park('', [-0.3, 0.55, 1.6], 2.5)
        self.phase = 'stove off'
        yield from r.poke(False)  # before the lid, so a boiling covered pot doesn't trigger autonomy
        yield from r.lid_on_task()
        self.phase = 'park'
        yield from self.par(self.park('r_', r.home_pos), c.home())
        self.phase = 'done'


if __name__ == '__main__':
    import time
    T = Team(); t0 = time.time(); n = 0
    for _ in T.routine():
        T.R.step(); n += 1
        if n % 250 == 0:
            print(f'{T.d.time:6.1f} {T.phase:28s} bridges', np.round(T.bridges(), 2), 'gap', round(T.min_gap, 3), flush=True)
    c = T.c
    print(f'done sim {T.d.time:.1f}s wall {time.time() - t0:.0f}s lid_on={c.lid_on()} stove={c.stove_on} min_gap={T.min_gap:.3f} at {T.min_gap_at}')
    for n in ('lid', 'salt', 'spoon'): print(n, c.bpos(n).round(3))

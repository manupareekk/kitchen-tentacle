"""Stateful sim session shared by the live server and the video renderer: queue plain-English commands,
step the kitchen + tentacle, and keep a chat log."""
import re, threading, time
import numpy as np, mujoco
import model, brain
from kitchen import Kitchen, GraspFailed
from control import CTRL_DT


JAR_RE = r'\b(jar|flour|canister)\b'
OPEN_RE = r'\b(open|unscrew|uncap)\b'
POT_OBJ_RE = r'\b(carry|move|take|lift|transfer)\s+((the|this|that|my|our|your)\s+)?pot\b(?!\s+lid)'  # the pot itself is what gets moved
POT_RE = r'\bpot\b.*\b(off the (burner|stove|heat|hob)|trivet|carry|move)\b|\b(carry|move)\b.*\bpot\b'


class Sim:
    def __init__(self, room=False, hub=False):
        """room=True: three arms in the full synthetic room (sim/team.py) instead of one arm over the splat counter.
        hub=True: the same room with one light gantry and a three-tentacle hub (sim/hub.py)."""
        self.lock = threading.Lock(); self.hub = hub; self.room = room or hub
        self.m = mujoco.MjModel.from_xml_path(model.write(room=room, hub=hub))
        self.reset()
        self.speed = 1.0; self.paused = False; self.lockstep = False; self.pending = 0

    def reset(self):
        if getattr(self, 'gen', None) is not None: self.gen.close()  # runs task cleanup (e.g. restores collisions)
        self.log = []
        if self.hub:
            from hub import Hub, ARMS
            self.team = Hub(log=lambda s: None, m=self.m); self.d = self.team.d; self.k = self.team.c; self.k.autonomy = True
            for p, a in self.team.arm.items(): a.say = lambda msg, n=ARMS[p]: self._say(f'{n}: {msg}')
            self.team.say_all = lambda msg: self._say(f'All arms: {msg}')
        elif self.room:
            from team import Team, ARMS
            self.team = Team(log=lambda s: None, m=self.m); self.d = self.team.d; self.k = self.team.c; self.k.autonomy = True
            for p, a in self.team.arm.items(): a.say = lambda msg, n=ARMS[p]: self._say(f'{n}: {msg}')
        else:
            self.d = mujoco.MjData(self.m); mujoco.mj_forward(self.m, self.d)
            self.k = Kitchen(self.m, self.d, log=lambda s: None)
            self.k.say = self._say
        self.gen = None; self.task = None; self.nlog = 0
        self.salt_t = []

    def _say(self, msg):
        self.k.events.append((self.d.time, msg)); self.log.append({'t': round(self.d.time, 1), 'who': 'bot', 'text': msg})

    def command(self, text):
        k = self.k
        self.log.append({'t': round(self.d.time, 1), 'who': 'you', 'text': text})
        lid = k.lid_on(); stove = k.stove_on
        if self.hub and self.task in ('stir', 'salt') and self.team.arm['a_'].held == 'lid': lid = True  # A puts it back after
        for t in ([self.task] if self.task else []) + k.queue:  # plan from the state after queued work
            if t == 'lid_off': lid = False
            if t == 'lid_on': lid = True
            if t == 'stove_on': stove = True
            if t == 'stove_off': stove = False
            if t == 'team': lid, stove = (False, False) if self.hub else (True, False)  # hub routine ends with the pot on the trivet, lid on its rest
            if t == 'pot': lid = False
        if self.hub and (re.search(JAR_RE, text.lower()) or re.search(POT_RE, text.lower())):
            plan, said = [], []  # jar / pot clauses go to the whole hub, the rest through the brain, in the order given
            for c in brain.split(text):
                c = re.split(r'\bso( that)? (i|we|you) can\b|\bin order to\b', c)[0]  # a stated purpose is not a task
                if re.search(JAR_RE, c) and re.search(OPEN_RE, c): plan.append('open_jar'); said.append('arms A and C hold the jar, arm B unscrews the cap')
                elif re.search(JAR_RE, c): plan.append('jar'); said.append('all three arms carry the flour jar')
                elif re.search(POT_RE, c) and (not re.search(r'\blid\b', c) or re.search(POT_OBJ_RE, c)): plan.append('pot'); said.append('arm A takes the lid off, arms B and C carry the pot to the trivet'); lid = False
                else:
                    p, r = brain.parse(c, lid_on=lid, stove_on=stove, auto_lid=False)
                    for t in p:
                        if t in ('lid_off', 'lid_on'): lid = t == 'lid_on'
                        if t in ('stove_on', 'stove_off'): stove = t == 'stove_on'
                    plan += p
                    if p: said.append(r.removeprefix('OK: ').rstrip('.'))
            reply = 'OK: ' + ', then '.join(said) + '.'
        elif self.hub and re.search(r'\b(all three|all arms|team|together)\b', text.lower()):
            plan, reply = ['team'], 'OK: burner on, A holds the lid up while B stirs and then C salts, lid to its rest, burner off, A + C hold the jar while B unscrews it, B + C carry the pot to the trivet.'
        elif self.room and re.search(r'\b(all three|all arms|team|together)\b', text.lower()):
            plan, reply = ['team'], 'OK: right arm burner + lid, left arm salt, middle arm stirs.'
        else:
            plan, reply = brain.parse(text, lid_on=lid, stove_on=stove, auto_lid=not self.hub)
        k.queue += plan
        self.log.append({'t': round(self.d.time, 1), 'who': 'brain', 'text': reply})

    def tick(self):
        k = self.k
        if self.gen is None and k.queue:
            self.task = k.queue.pop(0); self.gen = (self.team.task if self.room else k.task)(self.task)
        if self.gen is not None:
            try: next(self.gen)
            except StopIteration: self.gen = None; self.task = None
            except GraspFailed: self.gen = None; self.task = None; k.queue.clear()
        k.r.step()
        for (t, e) in k.events[self.nlog:]:
            if e == 'salt': self.salt_t.append(t)
        self.nlog = len(k.events)

    def run(self):
        last = time.time()
        while True:
            if self.lockstep:
                if self.pending <= 0: time.sleep(0.002); continue
                with self.lock:
                    for _ in range(2): self.tick()
                    self.pending -= 1
                continue
            now = time.time(); dt = now - last
            if self.paused or dt < CTRL_DT / self.speed: time.sleep(0.002); continue
            last = now if dt > 0.2 else last + CTRL_DT / self.speed
            with self.lock: self.tick()

    def scene(self):
        m = self.m; geoms = []
        for g in range(m.ngeom):
            if m.geom_group[g] >= 3: continue
            rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
            geoms.append({'name': mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), 'type': int(m.geom_type[g]),
                          'size': m.geom_size[g].round(5).tolist(), 'rgba': np.asarray(rgba).round(3).tolist(),
                          'body': int(m.geom_bodyid[g]), 'pos': m.geom_pos[g].round(5).tolist(), 'quat': m.geom_quat[g].round(5).tolist()})
        bodies = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
        k = self.k
        return {'type': 'scene', 'geoms': geoms, 'bodies': bodies, 'pot': k.pot.tolist(), 'room': self.room, 'hub': self.hub,
                'splat': None if self.room else '/assets/splat/counter_aligned.splat',
                'tasks': list(brain.B['describe'].keys()), 'button': self.d.site_xpos[k.button].tolist()}

    def frame(self):
        d, k = self.d, self.k
        msg = {'type': 'frame', 't': round(d.time, 3), 'xpos': d.xpos.round(4).flatten().tolist(), 'xquat': d.xquat.round(4).flatten().tolist(),
               'tip': k.r.bot.tip_pos().round(4).tolist(),
               'state': {'temp': round(k.temp, 1), 'stove': k.stove_on, 'lid': bool(k.lid_on()), 'boiling': bool(k.boiling()),
                         'task': self.task, 'queue': list(k.queue), 'held': k.held, 'autonomy': k.autonomy,
                         'suck': float(k.r.bot.suck), 'hand': k.r.bot.hand.round(2).tolist()},
               'salt': [t for t in self.salt_t if d.time - t < 1.5]}
        return msg

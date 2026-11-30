"""Render the three-arm room video: sim/team.py's routine in the full synthetic room (no splat).
With --hub: sim/hub.py's one-gantry, three-tentacle hub doing the soup routine, then the flour jar.

    MUJOCO_GL=egl python tools/room_video.py /tmp/roomvid [--hub]
    python tools/compose.py /tmp/roomvid room.mp4 --speed 2.4x --title "Three octopus arms, one ceiling" --sub "..."
"""
import json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'sim')); sys.path.insert(0, os.path.join(ROOT, 'tools'))
import numpy as np, mujoco
from PIL import Image
from video import W, H, STEP, project, mj_cam
from team import Team
from hub import Hub

SHOTS = {'rails': ((-1.6, -1.75, 1.05), (0.25, 0.35, 2.05), 70), 'wide': ((1.85, -2.05, 1.62), (-0.05, 0.3, 1.55), 74),
         'close': ((0.78, -0.78, 1.72), (0.12, 0.24, 1.25), 56)}
CLOSE = {'stir', 'salt', 'jar', 'lid_off', 'lid_on'}


def main(out, hub=False):
    os.makedirs(out, exist_ok=True)
    T = Hub(log=lambda s: None) if hub else Team(log=lambda s: None); m, d, k = T.m, T.d, T.c
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    ren = mujoco.Renderer(m, H, W)
    T.msgs += [{'t': 0, 'who': 'you', 'text': 'make soup, all three arms'},
               {'t': 0, 'who': 'brain', 'text': 'OK: arm A burner + lid, arm B stirs, arm C salts.' if hub else
                'OK: right arm burner + lid, left arm salt, middle arm stirs.'}]
    salt_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'salt_cap')
    steam, salt = [], []; rng = np.random.default_rng(0); seen = 0
    meta = open(os.path.join(out, 'frames.jsonl'), 'w'); st = {'i': 0, 'shot': 'rails', 'cut': 0}

    def frame():
        nonlocal seen
        i = st['i']; want = 'rails' if i < 110 else ('close' if T.phase in CLOSE else 'wide')
        if want != st['shot'] and i - st['cut'] > 45: st['shot'], st['cut'] = want, i
        sh = SHOTS[st['shot']]; m.vis.global_.fovy = sh[2]
        ren.update_scene(d, mj_cam(sh)); img = ren.render().astype(float)
        dt = STEP * 0.02; pot = k.pot; heat = max(0.0, (k.temp - 60) / 40)
        for _ in range(rng.poisson(heat * (1 if k.lid_on() else 4))):
            r_, th = math.sqrt(rng.random()) * 0.08, rng.random() * 6.28
            steam.append([pot[0] + r_ * math.cos(th), pot[1] + r_ * math.sin(th), pot[2] + 0.12, 1.8 + rng.random()])
        for s in steam: s[0] += rng.normal(0, 0.003); s[1] += rng.normal(0, 0.003); s[2] += 0.12 * dt; s[3] -= dt
        steam[:] = [s for s in steam if s[3] > 0]
        shakes = [e for e in k.events if e[1] == 'salt']
        while seen < len(shakes):
            seen += 1; c = d.site_xpos[salt_site]
            for _ in range(25): salt.append([*c, *rng.normal(0, 0.06, 2), -0.3 - 0.3 * rng.random(), 1.0])
        for s in salt: s[5] -= 4.9 * dt; s[0] += s[3] * dt; s[1] += s[4] * dt; s[2] += s[5] * dt; s[6] -= dt
        salt[:] = [s for s in salt if s[6] > 0 and s[2] > pot[2] + 0.1]
        for group, col, base_r, alpha in ((steam, 245, 0.022, 0.07), (salt, 250, 0.0035, 0.9)):
            if not group: continue
            px, py, z, kk = project(np.array([g[:3] for g in group]), sh)
            for x, y, zz, g in zip(px, py, z, group):
                rr = max(1, int(base_r * kk / zz * (1 + (0.8 if group is steam else 0) * (2.5 - g[3]))))
                x0, x1, y0, y1 = int(x) - rr, int(x) + rr + 1, int(y) - rr, int(y) + rr + 1
                if x0 < 0 or y0 < 0 or x1 > W or y1 > H: continue
                yy, xx = np.mgrid[y0:y1, x0:x1]; fall = np.clip(1 - ((xx - x) ** 2 + (yy - y) ** 2) / rr ** 2, 0, 1)
                al = alpha * fall * (min(1, g[3]) if group is steam else 1)
                img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - al[..., None]) + col * al[..., None]
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(out, f'f{i:05d}.jpg'), quality=92)
        s = {'temp': k.temp, 'stove': k.stove_on, 'lid': bool(k.lid_on()), 'boiling': bool(k.boiling()),
             'task': None if T.phase in ('idle', 'done') else T.phase}
        meta.write(json.dumps({'i': i, 't': d.time, 'state': s, 'nmsg': sum(x['t'] <= d.time for x in T.msgs)}) + '\n')
        st['i'] += 1

    for _ in range(30): frame()
    n = 0
    def story():
        yield from T.routine()
        if hub:
            T.msgs += [{'t': d.time, 'who': 'you', 'text': 'move the flour jar to the front'},
                       {'t': d.time, 'who': 'brain', 'text': 'OK: all three arms wrap the jar, the hub carries it.'}]
            yield from T.jar()
    for _ in story():
        T.R.step(); n += 1
        if n % STEP == 0: frame()
        if st['i'] % 300 == 0 and n % STEP == 0: print('frame', st['i'], round(d.time, 1), T.phase, flush=True)
    for _ in range(45): T.R.step(); T.R.step(); frame()
    meta.close(); json.dump(sorted(T.msgs, key=lambda x: x['t']), open(os.path.join(out, 'msgs.json'), 'w'))
    gap = '' if hub else f'min bridge gap {T.min_gap:.3f} {T.min_gap_at}'
    print('frames', st['i'], gap, 'lid', k.lid_on(), 'stove', k.stove_on, 'jar', k.bpos('jar').round(3) if hub else '')


if __name__ == '__main__':
    main(sys.argv[1], hub='--hub' in sys.argv)

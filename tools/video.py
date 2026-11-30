"""Render the social video: Python MuJoCo (EGL) composited over a Gaussian-splat background.

The splat is rendered once per fixed shot in the browser (tools/bg.mjs). Each frame we render the MuJoCo
geoms with segmentation + depth, occlude them against a depth map splatted from the Gaussian centres,
add steam/salt particles, and dump frames for tools/compose.py to caption.

    MUJOCO_GL=egl python tools/video.py /tmp/shots /tmp/vid
"""
import hashlib, json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'sim')); sys.path.insert(0, os.path.join(ROOT, 'tools'))
import numpy as np, mujoco
from PIL import Image
import splat_io
from session import Sim

W, H, STEP = 1080, 1920, 4  # 4 control steps (0.08 s sim) per 30 fps frame = 2.4x
SHOTS = {'wide': ((0.85, -0.95, 1.75), (0.12, 0.25, 1.42), 58), 'close': ((0.68, -0.52, 1.62), (0.16, 0.24, 1.22), 52)}
CLOSE_TASKS = {'stir', 'salt'}
STORY = [{'cmd': 'turn on the stove'}, {'hot': 96, 'wait': 1.0}, {'cmd': 'add salt', 'idle': 1.0},
         {'cmd': 'put the lid on and park', 'idle': 1.0}]


def basis(P, T):
    P, T = np.array(P, float), np.array(T, float); f = T - P; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    return P, f, r, u


def project(X, shot):
    (P, f, r, u), fov = basis(*shot[:2]), shot[2]
    k = (H / 2) / math.tan(math.radians(fov) / 2); d = X - P
    z = d @ f; return W / 2 + k * (d @ r) / z, H / 2 - k * (d @ u) / z, z, k


def splat_depth(shot, pts):
    px, py, z, k = project(pts['pos'].astype(float), shot)
    rad = np.clip(pts['scale'].max(1) * k / np.maximum(z, 1e-3) * 1.2, 1, 7).astype(int)
    ok = (z > 0.05) & (px >= 0) & (px < W) & (py >= 0) & (py < H) & (pts['rgba'][:, 3] > 90)
    px, py, z, rad = px[ok].astype(int), py[ok].astype(int), z[ok], rad[ok]
    D = np.full(H * W, np.inf)
    for R in range(1, 8):
        s = rad == R
        if not s.any(): continue
        for dx in range(-R + 1, R):
            for dy in range(-R + 1, R):
                if dx * dx + dy * dy >= R * R: continue
                x, y = np.clip(px[s] + dx, 0, W - 1), np.clip(py[s] + dy, 0, H - 1)
                np.minimum.at(D, y * W + x, z[s])
    return D.reshape(H, W)


def mj_cam(shot):
    P, T, _ = shot; v = np.array(T) - np.array(P); dist = np.linalg.norm(v)
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.lookat[:] = T; c.distance = dist
    c.azimuth = math.degrees(math.atan2(v[1], v[0])); c.elevation = math.degrees(math.asin(v[2] / dist)); return c


def main(shots_dir, out):
    os.makedirs(out, exist_ok=True)
    S = Sim(); m, d = S.m, S.d
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    pts = splat_io.load(os.path.join(ROOT, 'assets/splat/counter_aligned.splat'))
    bg = {n: np.asarray(Image.open(os.path.join(shots_dir, f'{n}.jpg')).convert('RGB').resize((W, H)), float) for n in SHOTS}
    depth = {}
    for n in SHOTS:
        key = hashlib.md5(repr((SHOTS[n], W, H)).encode()).hexdigest()[:8]  # depth is tied to the camera
        p = os.path.join(shots_dir, f'{n}_{key}_depth.npy')
        if not os.path.exists(p): np.save(p, splat_depth(SHOTS[n], pts))
        depth[n] = np.load(p)
    ren = mujoco.Renderer(m, H, W)
    steam, salt = [], []; rng = np.random.default_rng(0)
    meta = open(os.path.join(out, 'frames.jsonl'), 'w'); i = 0; step = 0; idle = None; t_mark = None; shot = 'wide'
    cut = [-99]
    salt_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'salt_cap'); seen_salt = 0

    def frame():
        nonlocal i, shot, seen_salt
        k = S.k; near = np.linalg.norm(k.r.bot.tip_pos()[:2] - k.pot[:2]) < 0.3
        want = 'close' if S.task in CLOSE_TASKS and near else 'wide'
        if want != shot and i - cut[0] > 45: shot = want; cut[0] = i  # hold each shot >= 1.5 s
        sh = SHOTS[shot]; m.vis.global_.fovy = sh[2]; cam = mj_cam(sh)
        m.vis.global_.fovy = sh[2]
        ren.disable_depth_rendering(); ren.disable_segmentation_rendering()
        ren.update_scene(d, cam); rgb = ren.render().astype(float)
        ren.enable_depth_rendering(); ren.update_scene(d, cam); dep = ren.render()
        ren.disable_depth_rendering(); ren.enable_segmentation_rendering(); ren.update_scene(d, cam); seg = ren.render()[..., 0]
        ren.disable_segmentation_rendering()
        mask = (seg >= 0) & (dep < depth[shot] + 0.03)
        a = mask[..., None].astype(float)
        img = bg[shot] * (1 - a) + rgb * a
        # particles: steam off a hot pot, salt grains on each shake
        dt = STEP * 0.02; pot = k.pot
        heat = max(0.0, (k.temp - 60) / 40); lid = k.lid_on()
        for _ in range(rng.poisson(heat * (1 if lid else 4))):
            r_, th = math.sqrt(rng.random()) * 0.08, rng.random() * 6.28
            steam.append([pot[0] + r_ * math.cos(th), pot[1] + r_ * math.sin(th), pot[2] + 0.12, 1.8 + rng.random()])
        for s in steam: s[0] += rng.normal(0, 0.003); s[1] += rng.normal(0, 0.003); s[2] += 0.12 * dt; s[3] -= dt
        steam[:] = [s for s in steam if s[3] > 0]
        while seen_salt < len(S.salt_t):
            seen_salt += 1; c = d.site_xpos[salt_site]
            for _ in range(25): salt.append([*c, *rng.normal(0, 0.06, 2), -0.3 - 0.3 * rng.random(), 1.0])
        for s in salt: s[5] -= 4.9 * dt; s[0] += s[3] * dt; s[1] += s[4] * dt; s[2] += s[5] * dt; s[6] -= dt
        salt[:] = [s for s in salt if s[6] > 0 and s[2] > pot[2] + 0.1]
        for group, col, base_r, alpha in ((steam, 245, 0.022, 0.07), (salt, 250, 0.0035, 0.9)):
            if not group: continue
            X = np.array([g[:3] for g in group]); px, py, z, kk = project(X, sh)
            for x, y, zz, g in zip(px, py, z, group):
                rr = max(1, int(base_r * kk / zz * (1 + (0.8 if group is steam else 0) * (2.5 - g[3]))))
                x0, x1, y0, y1 = int(x) - rr, int(x) + rr + 1, int(y) - rr, int(y) + rr + 1
                if x0 < 0 or y0 < 0 or x1 > W or y1 > H: continue
                yy, xx = np.mgrid[y0:y1, x0:x1]; fall = np.clip(1 - ((xx - x) ** 2 + (yy - y) ** 2) / rr ** 2, 0, 1)
                al = alpha * fall * (min(1, g[3]) if group is steam else 1)
                img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - al[..., None]) + col * al[..., None]
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(out, f'f{i:05d}.jpg'), quality=92)
        st = {'temp': k.temp, 'stove': k.stove_on, 'lid': bool(lid), 'boiling': bool(k.boiling()), 'task': S.task}
        meta.write(json.dumps({'i': i, 't': d.time, 'state': st, 'nmsg': len(S.log)}) + '\n'); i += 1

    for _ in range(20): frame()
    while d.time < 400:
        busy = S.task or S.k.queue
        idle = None if busy else (d.time if idle is None else idle)
        nxt = STORY[step] if step < len(STORY) else None
        if nxt:
            if 'wait' in nxt:
                t_mark = d.time if t_mark is None else t_mark
                go = d.time - t_mark >= nxt['wait']
            else:
                go = idle is not None and d.time - idle >= nxt.get('idle', 0.5)
            if go:
                if 'cmd' in nxt: S.command(nxt['cmd'])
                if 'hot' in nxt: S.k.stove_on = True; S.k.temp = float(nxt['hot'])
                print(f't={d.time:.1f} {nxt}', flush=True); step += 1; idle = None; t_mark = None
        elif idle is not None and d.time - idle > 2.5: break
        for _ in range(STEP): S.tick()
        frame()
        if i % 300 == 0: print('frame', i, round(d.time, 1), S.task, flush=True)
    for _ in range(30): frame()
    meta.close(); json.dump(S.log, open(os.path.join(out, 'msgs.json'), 'w'))
    print('frames', i)


if __name__ == '__main__':
    main(*sys.argv[1:3])

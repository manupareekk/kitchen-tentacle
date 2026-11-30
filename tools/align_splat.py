"""Level the Mip-NeRF 360 'counter' splat into a z-up metric world frame.

Countertop plane is RANSAC-fit, scale is set from the half-sheet tray / oven mitt
(~0.33 m per splat unit), counter top lands at z = COUNTER_Z. The baking tray is
removed so the cooktop mesh can sit in its place.
"""
import json, sys, numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import splat_io

SCALE = 0.27
COUNTER_Z = 0.91

def fit_plane(p, al):
    m = (al > 200) & (np.linalg.norm(p, axis=1) < 3.5); P = p[m]
    rng = np.random.default_rng(0); best = (0, None)
    for _ in range(3000):
        s = P[rng.choice(len(P), 3)]; n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9: continue
        n /= np.linalg.norm(n); k = (np.abs((P - s[0]) @ n) < 0.02).sum()
        if k > best[0]: best = (k, (n, s[0]))
    n, o = best[1]; Q = P[np.abs((P - o) @ n) < 0.03]; cen = Q.mean(0)
    n = np.linalg.svd(Q - cen, full_matrices=False)[2][2]
    if n[1] > 0: n = -n  # COLMAP y-down: up is -y
    ex = np.cross([0, 0, 1.], n); ex /= np.linalg.norm(ex); ey = np.cross(n, ex)
    return cen, np.stack([ex, ey, n])

def main(src, dst, world_json):
    a = splat_io.load(src); p = a['pos'].astype(float); al = a['rgba'][:, 3]
    cen, R = fit_plane(p, al)
    q = (p - cen) @ R.T * SCALE
    q[:, 2] += COUNTER_Z
    world = json.load(open(world_json))
    # drop the tray: points inside the cooktop footprint, just above the counter
    st = world['stove']; c, s = np.cos(-st['yaw']), np.sin(-st['yaw'])
    lx = c * (q[:, 0] - st['pos'][0]) - s * (q[:, 1] - st['pos'][1])
    ly = s * (q[:, 0] - st['pos'][0]) + c * (q[:, 1] - st['pos'][1])
    hx, hy = world['tray_clear']
    tray = (np.abs(lx) < hx) & (np.abs(ly) < hy) & (q[:, 2] > COUNTER_Z - 0.01) & (q[:, 2] < COUNTER_Z + 0.08)
    keep = ~tray & (np.linalg.norm(q[:, :2], axis=1) < 3.0) & (q[:, 2] > -0.2) & (q[:, 2] < 3.0)
    rq = Rot.from_matrix(R)
    qw = a['rot'].astype(float) / 128 - 1  # w x y z
    rot = (rq * Rot.from_quat(qw[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    rot *= np.sign(rot[:, :1] + 1e-9)
    out = a.copy(); out['pos'] = q; out['scale'] = a['scale'] * SCALE
    out['rot'] = np.clip(rot * 128 + 128, 0, 255).astype(np.uint8)
    splat_io.save(dst, out[keep])
    print('kept', keep.sum(), 'of', len(a), 'tray removed', tray.sum())

if __name__ == '__main__':
    main(*sys.argv[1:4])

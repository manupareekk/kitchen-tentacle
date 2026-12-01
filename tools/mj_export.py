"""Record the hub routine as per-frame geom poses for the Blender Cycles render (tools/blender_render.py).

    python tools/mj_export.py /tmp/hub_poses.npz [--frames N]
Same frame timing and camera cuts as tools/room_video.py --hub.
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'sim')); sys.path.insert(0, os.path.join(ROOT, 'tools'))
import numpy as np, mujoco
from room_video import SHOTS, CLOSE
from video import STEP
from hub import Hub


def main(out, nmax=None):
    T = Hub(log=lambda s: None); m, d = T.m, T.d
    vis = [g for g in range(m.ngeom) if m.geom_rgba[g, 3] > 0 and m.geom_group[g] < 3]
    name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
    body = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ''
    pos, mat, shot, phase = [], [], [], []; st = {'i': 0, 'shot': 'rails', 'cut': 0}

    def frame():
        i = st['i']; want = 'rails' if i < 110 else ('close' if T.phase in CLOSE else 'wide')
        if want != st['shot'] and i - st['cut'] > 45: st['shot'], st['cut'] = want, i
        pos.append(d.geom_xpos[vis].astype(np.float32)); mat.append(d.geom_xmat[vis].astype(np.float32))
        shot.append(st['shot']); phase.append(T.phase); st['i'] += 1
        return nmax is not None and st['i'] >= nmax

    def save():
        np.savez_compressed(out, pos=np.array(pos), mat=np.array(mat), type=m.geom_type[vis], size=m.geom_size[vis],
                            rgba=np.where((m.geom_matid[vis] >= 0)[:, None], m.mat_rgba[m.geom_matid[vis]], m.geom_rgba[vis]), name=np.array([name(g) for g in vis]),
                            matname=np.array([mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, m.geom_matid[g]) or '' for g in vis]), body=np.array([body(g) for g in vis]),
                            shot=np.array(shot), phase=np.array(phase), shots=json.dumps(SHOTS))
    done = any(frame() for _ in range(30)); n = 0
    if not done:
        for _ in T.routine():
            T.R.step(); n += 1
            if n % STEP == 0 and frame(): break
            if n % (STEP * 300) == 0: print('frame', st['i'], round(d.time, 1), T.phase, flush=True)
        else:
            for _ in range(45):
                T.R.step(); T.R.step()
                if frame(): break
    save(); print('frames', st['i'], 'geoms', len(vis))


if __name__ == '__main__':
    a = sys.argv[1:]; nmax = int(a[a.index('--frames') + 1]) if '--frames' in a else None
    main(a[0], nmax)

"""Headless acceptance run of the combined hub routine: python tools/check_hub.py (exits 1 on any failure)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'sim'))
import numpy as np, mujoco
import model
from hub import Hub, ARMS

H = Hub(log=print); m, d, c = H.m, H.d, H.c
up = lambda b: d.xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)].reshape(3, 3)[2, 2]
jar0 = c.bpos('jar').copy()
for _ in H.routine(): H.R.step()
trivet = np.array(model.WORLD['hub_trivet'], float)
checks = {
    'routine finished': H.phase == 'done',
    'burner off': not c.stove_on,
    'salt upright': up('salt') > 0.98,
    'pot on trivet (< 5 cm)': np.linalg.norm(c.bpos('pot')[:2] - trivet[:2]) < 0.05,
    'pot upright': up('pot') > 0.98,
    'lid not left on the burner': not c.lid_on(),
    'lid on its rest (< 5 cm)': np.linalg.norm(c.bpos('lid')[:2] - c.lid_rest[:2]) < 0.05 and up('lid') > 0.98,
    'nothing held': all(H.arm[p].held is None for p in ARMS),
    'jar upright': up('jar') > 0.98,
    'jar moved < 15 cm': np.linalg.norm(c.bpos('jar')[:2] - jar0[:2]) < 0.15,
    'cap off the thread': not d.eq_active[H.eq_thread],
}
for k, v in checks.items(): print(('PASS ' if v else 'FAIL ') + k)
print('pot', c.bpos('pot').round(3), 'jar', c.bpos('jar').round(3), 'cap', c.bpos('jar_cap').round(3), 'lid', c.bpos('lid').round(3), 'lid up %.3f' % up('lid'), 'rest', c.lid_rest.round(3))
sys.exit(0 if all(checks.values()) else 1)

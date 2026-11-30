"""Headless run: python scripts/run.py "take the lid off then stir" [--video out.mp4] [--idle 30]"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim'))
import mujoco, numpy as np
import model, brain
from kitchen import Kitchen

ap = argparse.ArgumentParser()
ap.add_argument('command', nargs='*', default=['make soup'])
ap.add_argument('--video'); ap.add_argument('--idle', type=float, default=0.0)
ap.add_argument('--no-autonomy', action='store_true'); ap.add_argument('--hot', action='store_true', help='start with the stove on near boiling')
a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(model.write()); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
k = Kitchen(m, d); k.autonomy = not a.no_autonomy
if a.hot: k.stove_on = True; k.temp = 92.0
out, ren = None, None
if a.video:
    import imageio.v2 as iio
    out = iio.get_writer(a.video, fps=25, macro_block_size=8)
    ren = mujoco.Renderer(m, 720, 720); cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.15, 0.2, 1.15]; cam.distance = 1.9; cam.azimuth = -130; cam.elevation = -22
    n = [0]
    def grab(r):
        n[0] += 1
        if n[0] % 2 == 0: ren.update_scene(d, cam); out.append_data(ren.render())
    k.r.on_frame = grab
plan, reply = brain.parse(' '.join(a.command), lid_on=k.lid_on(), stove_on=k.stove_on)
print(reply)
k.queue = plan
t0 = time.time()
k.r.run(k.run_queue(max_idle=a.idle))
k.r.run(k.home())
print(f'done: sim {d.time:.1f}s wall {time.time() - t0:.1f}s lid_on={k.lid_on()} stove_on={k.stove_on} temp={k.temp:.0f}')
for name in ['lid', 'salt', 'spoon']: print(name, k.bpos(name).round(3))
if out:
    out.close(); print('wrote', a.video, n[0] // 2, 'frames')

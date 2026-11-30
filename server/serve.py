"""Live sim server for the browser demo.

Runs the Python MuJoCo kitchen + tentacle in real time and streams body poses over a websocket.
The browser renders the Gaussian splat plus the physics geoms and sends plain-English commands back.

    python server/serve.py            # ws on :8765, static web/dist on :8765/
"""
import asyncio, json, os, sys, time, threading
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'sim'))
import numpy as np, mujoco
from aiohttp import web
from session import Sim


SIM = Sim(room=os.environ.get('ROOM') == '1', hub=os.environ.get('HUB') == '1')


async def ws_handler(request):
    ws = web.WebSocketResponse(heartbeat=20); await ws.prepare(request)
    with SIM.lock: await ws.send_str(json.dumps(SIM.scene()))
    sent_log = max(0, len(SIM.log) - 30)

    async def pump():
        nonlocal sent_log
        while not ws.closed:
            with SIM.lock:
                f = SIM.frame()
                if len(SIM.log) < sent_log: sent_log = 0
                f['log'] = SIM.log[sent_log:]; sent_log = len(SIM.log)
            await ws.send_str(json.dumps(f))
            await asyncio.sleep(0.005 if SIM.lockstep else 1 / 30)
            if SIM.lockstep:
                while SIM.pending > 0 and not ws.closed: await asyncio.sleep(0.002)
                if SIM.lockstep: await asyncio.sleep(0)
    task = asyncio.create_task(pump())
    async for msg in ws:
        try: c = json.loads(msg.data)
        except Exception: continue
        with SIM.lock:
            if 'cmd' in c: SIM.command(str(c['cmd'])[:300])
            if 'autonomy' in c: SIM.k.autonomy = bool(c['autonomy'])
            if c.get('reset'): SIM.reset()
            if 'speed' in c: SIM.speed = float(np.clip(c['speed'], 0.25, 4))
            if 'lockstep' in c: SIM.lockstep = bool(c['lockstep']); SIM.pending = 0
            if 'advance' in c: SIM.pending += int(c['advance'])
            if 'hot' in c: SIM.k.stove_on = True; SIM.k.temp = float(c['hot'])
    task.cancel()
    return ws


def main(port=int(os.environ.get('PORT', 8765))):
    threading.Thread(target=SIM.run, daemon=True).start()
    app = web.Application()
    app.router.add_get('/ws', ws_handler)
    app.router.add_static('/assets/', os.path.join(ROOT, 'assets'))
    dist = os.path.join(ROOT, 'web', 'dist')
    if os.path.isdir(dist):
        app.router.add_get('/', lambda r: web.FileResponse(os.path.join(dist, 'index.html')))
        app.router.add_static('/', dist)
    web.run_app(app, host=os.environ.get('HOST', '127.0.0.1'), port=port)


if __name__ == '__main__':
    main()

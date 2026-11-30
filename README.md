# kitchen-tentacle

A 20-link continuum "tentacle" hangs from an XY gantry on the ceiling of a Gaussian-splat kitchen and cooks:
burner on/off, lid off/on, salt, stir. It takes plain-English commands and also acts on its own (a boiling pot with
the lid on gets the lid pulled, a stir, and the heat cut).

- **Scene:** the public Mip-NeRF 360 `counter` 3DGS model (dylanebert/3dgs), leveled to z-up metres. The baking tray
  is cut out and replaced by a MuJoCo cooktop, pot, lid, spoon in a crock, and a salt shaker.
- **Robot:** ceiling rail X/Y carriage, winch (`drop`), base twist, two tendon-driven proximal sections, and a distal
  "hand" that curls around objects. Links 12-19 carry sucker pads; grasps latch with suction + wrap, held by a weld.
- **Control:** damped least-squares IK on a kinematic reference copy, minimum-jerk moves, slerp orientation.
- **Brain:** `sim/brain.py` splits a sentence into clauses, maps them to skills, and inserts prerequisites
  (`stir the pot` with the lid on becomes `lid_off, stir`).

## Run

```bash
pip install -r requirements.txt
npm install
npm run splat                       # download + align the public splat (~33 MB)

# Python only
python scripts/run.py "make soup" --video soup.mp4

# Browser demo: Python sim over websocket + Spark/Three.js viewer
python server/serve.py              # :8765
npm run dev                         # :5173, proxies /ws and /assets
```

Commands to try: `make soup`, `take the lid off and stir`, `add salt`, `turn the stove off`, `go home`.
Toggle autonomy, or hit "near boil" to watch it react.

## Social video

```bash
npm run dev & python server/serve.py &
node tools/bg.mjs /tmp/shots/wide.jpg 0.85,-0.95,1.75,0.12,0.25,1.42 58     # splat-only backgrounds (Chrome CDP :29229)
node tools/bg.mjs /tmp/shots/close.jpg 0.55,-0.38,1.42,0.17,0.24,1.08 50
MUJOCO_GL=egl python tools/video.py /tmp/shots /tmp/vid   # MuJoCo frames, depth-occluded against the splat
python tools/compose.py /tmp/vid kitchen-tentacle.mp4 --speed 2.4x   # captions + HUD, H.264 1080x1920
```

## Layout

`sim/model.py` (MJCF generator) · `sim/control.py` (IK) · `sim/kitchen.py` (skills, heat, autonomy) ·
`sim/brain.py` · `sim/session.py` · `server/serve.py` · `web/` · `tools/`

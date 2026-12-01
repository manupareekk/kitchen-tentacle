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
node tools/bg.mjs /tmp/shots/close.jpg 0.68,-0.52,1.62,0.16,0.24,1.22 52
MUJOCO_GL=egl python tools/video.py /tmp/shots /tmp/vid   # MuJoCo frames, depth-occluded against the splat
python tools/compose.py /tmp/vid kitchen-tentacle.mp4 --speed 2.4x   # captions + HUD, H.264 1080x1920
```

## Three-arm room

`model.build(room=True)` (written to `assets/room.xml`) puts three prefixed arms (`l_`, middle, `r_`) on one pair of
ceiling rails in a full synthetic kitchen: walls, island with the cooktop, back counter with sink, uppers, fridge.

- **Ceiling hardware (visual):** unistrut and hanger rods, aluminium extrusion with a steel linear guide and a gear rack
  per side, cable trays with drag chain. Each bridge has end trucks on the guides, a rack-pinion servo per side, a belt
  for the cross axis and its own drag chain. Each carriage has a winch drum + servo and a 4-servo tendon pack.
- **Scheduling:** bridges share the rails, so they keep their left-to-right order. `sim/team.py` assigns each task to an
  arm (right: burner + lid, left: salt, middle: stir) and parks the other bridges out of the way first. The end trucks
  collide, and `Team.min_gap` records the closest bridge spacing (touching is 0.15 m).

```bash
python sim/team.py                                  # headless three-arm soup, prints bridge spacing
ROOM=1 PORT=8766 python server/serve.py             # live preview of the room (no splat)
MUJOCO_GL=egl python tools/room_video.py /tmp/roomvid
python tools/compose.py /tmp/roomvid room.mp4 --speed 2.4x --title "Three octopus arms, one ceiling" \
  --sub "MuJoCo room sim: rails, rack-pinion servos, winches"
```

In room mode the brain also takes `make soup, all three arms` (any command with "all three", "team" or "together").

## One hub, three tentacles, light gantry

`model.build(hub=True)` (`assets/hub.xml`) replaces the three bridges with one consumer-scale gantry: 2040 aluminium
extrusion rails on short ceiling brackets, GT2 belts, NEMA 17-sized motors, a winch drop and a pan joint. One
190 mm hub carries three tentacles at 120 degrees, splayed 12 degrees outward.

- **Shared base:** `sim/hub.py` gives the gantry to one arm at a time (`Hub.lead`). The leader's IK drives the base and
  its own sections; the other two coil up (`STOW`), keep holding what they hold, or work on local IK.
- **Per-arm spool:** each tentacle can reel itself 25 cm up into the hub or pay out 5 cm (`{a,b,c}_ext`), so one arm
  can hold low while another works higher.
- **Arms working at once:** A holds the lid up while B stirs and C salts (`Hub.stir_salt`); B and C carry the pot to
  the trivet by its handles (`Hub.carry_pot`); A and C hold the jar while B unscrews the cap (`Hub.open_jar`).
- **Three-arm wrap:** `Hub.jar()` opens all three arms around a 0.9 kg flour jar, coils them round it, checks that at
  least two arms touch it, lifts it with the hub and sets it down upright 0.62 m away.
- **Build list and comparison:** `docs/BUILD.md` (about $1.7k parts) and `docs/COMPARISON.md` (vs humanoids and fixed
  arms for cooking, wiping and fetching).

```bash
python sim/hub.py                                   # headless combined routine (stir + salt, open jar, pot carry)
python tools/check_hub.py                           # same routine, checks final states (pot, lid, salt, jar, cap, burner)
HUB=1 PORT=8767 python server/serve.py              # live preview
MUJOCO_GL=egl python tools/room_video.py /tmp/hubvid --hub
```

Photoreal version (Blender Cycles: brushed aluminium extrusion, rubber belts, steel hub, silicone arms, translucent suckers),
replaying the same run from recorded geom poses:

```bash
python tools/mj_export.py /tmp/hub_poses.npz                     # every video frame's geom poses + camera cut
blender -b -P tools/blender_render.py -- /tmp/hub_poses.npz /tmp/cyc --scale 0.5 --samples 16 [--frames 0:-1:2] [--gpu]
```

In hub mode the brain also takes `pick up the flour jar with all three arms`, `open the flour jar` and
`move the pot to the trivet`.

### Not modelled (IRL gaps)

Tentacles cannot collide with each other (no inter-arm contact check), state is perfect (no camera shape estimation),
grasps are held by a weld once wrapped, and the rail hardware is visual only (the servos are ideal position actuators).

## Layout

`sim/model.py` (MJCF generator) · `sim/control.py` (IK) · `sim/kitchen.py` (skills, heat, autonomy) ·
`sim/brain.py` · `sim/team.py` (three-arm scheduling) · `sim/hub.py` (shared hub) · `sim/session.py` · `server/serve.py` · `web/` · `tools/`

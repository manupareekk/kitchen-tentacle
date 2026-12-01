# Ceiling hub vs humanoid vs fixed arm, for three kitchen tasks

The comparison is between three ways to put robot hands over a kitchen counter:

- **Ceiling hub (this repo):** one light gantry over the counter, one hub, three soft tendon-driven tentacles (`docs/BUILD.md`).
- **Humanoid:** a bipedal or wheeled-base humanoid with two 6-7 DoF arms and hands (e.g. Figure 02, Tesla Optimus,
  Unitree G1, 1X NEO class).
- **Fixed arm:** one rigid 6-7 DoF arm bolted to the counter, parallel-jaw or suction gripper
  (e.g. UFactory xArm 6, Franka FR3, Kinova Gen3, low-cost SO-100/Koch class at the cheap end).

Hub numbers come from the sim and the BOM. Humanoid and arm numbers are public spec-sheet values or typical
ranges, rounded. None of these are measured side-by-side, so read this as an engineering estimate.

## Specs that matter in a kitchen

| | Ceiling hub | Humanoid | Fixed arm |
|---|---|---|---|
| Parts cost | ~$1.7k-2.3k (BOM, incl. per-arm extend spools) | $16k (Unitree G1 base) to $30k-100k+ (announced/expected) | $300 (SO-100) to $9k (xArm 6) to $30k+ (Franka) |
| Floor space used | 0 m^2 | ~0.3-0.5 m^2 standing, plus space to walk | ~0.05 m^2 of counter plus its swept volume |
| Reach | whole counter run: 3.0 x 1.4 m footprint, 0.85 m drop | anywhere it can walk to; arm ~0.6-0.7 m from torso | sphere of 0.7-0.85 m radius from the base |
| Payload | ~1-2 kg wrap grip near the hub (design target, not measured) | ~2-5 kg per arm (spec sheets vary) | 3-5 kg (xArm 6 5 kg, Franka 3 kg), <0.5 kg for hobby arms |
| Position accuracy | ~1-2 cm at the tip (soft arm, sag, camera-estimated shape) | ~mm-cm, depends on hand and walking | ~0.1 mm repeatability |
| Moving mass near people | ~4 kg, soft silicone arms | 35-70 kg | 10-20 kg of rigid links |
| Hands | 3 soft arms: wrap, hook, suction, or all three as one big gripper | 2 dexterous hands | 1 gripper |
| Install | ceiling joists, a weekend of drilling | none | bolt to counter |

## Task 1: the soup routine (stove on, lid off, stir, salt, stove off, lid on)

Sim result for the hub (`python sim/hub.py`): finishes all six steps in about 130 s of sim time with one gantry,
arm A on burner + lid, arm B stirring, arm C salting. The lid ends on the pot, the salt back on its spot, the burner off.
The combined hub routine (`Hub.routine`, checked by `tools/check_hub.py`) instead sets the lid upright on its rest and
carries the pot to the trivet afterwards.

| | Ceiling hub | Humanoid | Fixed arm |
|---|---|---|---|
| Can reach stove, pot and pantry shelf from one place | yes, travels over all of them | yes, by stepping | only if they fit in ~0.8 m |
| Two things at once (hold lid while stirring) | yes in sim: arm A holds the lid up while B stirs and C salts. All arms share one base, so they must work within ~0.8 m of each other; each arm's own 30 cm spool lets them work at different heights | yes, two arms | no |
| Heat / steam | tentacles hang straight over the burner: silicone skin is OK, TPU vertebrae are not | hands over the pot; same issue | arm reaches in from the side; easiest to keep cables away |
| Precision needed (knob, button) | marginal: a 1-2 cm soft tip needs a big button or a camera loop | fine | best |

**Where the hub wins:** coverage of the whole counter for the price, nothing on the floor.
**Where it loses:** knob turning and fine pinches; a rigid arm is more precise.

## What the three arms do at the same time (sim)

Each arm has its own extend/retract spool in the hub (`{a,b,c}_ext`, -0.25 to +0.05 m, ~$35 per arm). Without
it, all three hang from the one drop axis at the same height, and an arm holding something pins the hub at that
height; the first versions of these tasks dragged the pot, dropped the spoon and knocked the jar over.

| Task (`sim/hub.py`) | Arms | Sim result |
|---|---|---|
| `stir_salt` | A holds the lid up (folded in an S-bend and reeled in on its spool so the lid stays level); B stirs, then C salts | lid back on the pot (or onto the rest in the full routine, since the pot is carried next), salt shaker back upright |
| `carry_pot` | A takes the lid off if it is still on; B and C take a handle each; hub carries the 2.4 kg pot | pot set down on the trivet 1-2 cm from target, upright; the arms reel up on their spools to let go without shoving it |
| `open_jar` | A and C wrap the jar; B reels itself up to cap height and turns the cap in quarter-turn strokes | cap comes off a friction thread after 3/4 turn, jar stays upright (moved ~2 cm), cap set on the counter |
| `jar` | all three wrap a 0.9 kg jar | hub lifts it and moves it 0.62 m |

Honest notes:
- Holding the pot while stirring turned out not to matter in sim: the 2.4 kg pot did not turn at all while stirred
  (0.0 deg measured), so the hold+stir task was replaced by lid+stir. A light bowl would be a different story.
- Once a wrap is confirmed by contact, held objects are welded to the arm or hub (suction stand-in). Real suction
  and friction must do that job, so payloads here are not hardware numbers.
- The jar's thread is a friction model (0.25 N m, 3/4 turn), not a modelled screw thread.

## Task 2: wiping the counter

| | Ceiling hub | Humanoid | Fixed arm |
|---|---|---|---|
| Coverage | full counter, gantry sweeps 3 m | full, but walks along it | ~0.8 m radius, needs re-mounting |
| Contact force | soft arm presses with the tendon tension and sags into the surface; low and compliant, good for wiping, weak for scrubbing | strong, controllable | strong, controllable with F/T sensing |
| Around clutter | comes from above, lifts over objects | from the side, has to reach over | from the side |

**Hub:** a good fit. Wiping wants coverage and gentle contact; it does not need millimetres. Scrubbing burnt pans
is out of reach: there is not enough force.

## Task 3: fetching items across the counter (salt, spice jars, a 1 kg flour jar)

Sim result: the three arms wrap a 0.9 kg jar together, the hub lifts it 0.2 m, moves it 0.62 m and sets it down upright
(`Hub.jar()`). A single tentacle handles the 100 g salt shaker.

| | Ceiling hub | Humanoid | Fixed arm |
|---|---|---|---|
| Range of a fetch | anywhere under the gantry | anywhere in the room | within reach of the base |
| Odd shapes (round jars, bags, bowls) | wrap grip tolerates shape and position error by centimetres | dexterous hands, good | parallel jaw needs a good grasp pose |
| Heavy items (>2 kg, a full pot of water) | no: the soft arms and the Z winch are sized for ~1-2 kg | yes, with two hands | 3-5 kg arms, yes near the base |
| Cupboards and fridge | no: it comes from above and cannot open doors at the side | yes | only what it can reach |

## Honest summary

The hub is a good fit for a narrow job: light, round or awkward items and wiping across a whole counter run, with nothing
on the floor, at about a tenth of the cost of a rigid research arm. It is a poor fit for precision, force, heavy pots,
doors and anything outside the gantry footprint, where a humanoid or a rigid arm wins.

The sim makes the hub look better than hardware will:

- The IK reads the exact arm shape; a real tentacle needs cameras or shape sensors.
- A weld constraint holds objects once grasped; real wraps can slip.
- Servo, belt and tendon stretch and backlash are not modelled.
- No heat, steam, food or people.

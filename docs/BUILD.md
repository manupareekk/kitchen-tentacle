# Build list: one ceiling gantry, one hub, three tentacles

This is the hardware that `sim/model.py` (`build(hub=True)`) represents. It is a starting point for a prototype,
not a tested product. Prices are rough US retail ranges for hobby/maker parts (AliExpress / Amazon / OpenBuilds /
StepperOnline class suppliers) and will drift; check before buying.

Target: about 3.0 m of travel along the counter, 1.4 m across, 0.85 m vertical drop, three 0.8 m tentacles,
hub + arms under 4 kg moving mass.

## Layout

```
ceiling joists
  |  drop brackets every ~0.7 m (lag-screwed into joists, not drywall anchors)
  +-- 2x 2040 extrusion rails along the counter (X), GT2 belt in each, 1.52 m apart
        +-- bridge: 1x 2040 extrusion across (Y), two V-wheel plates, one NEMA 17 + pulley on each end (X)
              +-- carriage: V-wheel plate on the bridge, NEMA 17 + GT2 belt (Y)
                    +-- winch drum + NEMA 17 (Z drop, Dyneema cable), pan servo (twist)
                          +-- hub (printed, 190 mm diameter): 3 tentacle mounts at 120 deg, splayed 12 deg
                                +-- per tentacle: extend/retract spool (30 cm), 4 sections x 2 tendon pairs = 8 tendons, 4 servo winches
```

## Bill of materials

| # | Part | Qty | Unit (USD) | Total | Notes |
|---|------|-----|-----------:|------:|-------|
| **Ceiling structure** |
| 1 | 2040 V-slot extrusion, 1.5 m | 4 | 18 | 72 | 2 per long rail (joined), 3 m each |
| 2 | 2040 V-slot extrusion, 1.6 m (bridge) | 1 | 20 | 20 | |
| 3 | Joining plates + T-nuts + M5 screws kit | 1 | 30 | 30 | |
| 4 | Drop brackets (90 deg steel L, 150 mm) + lag screws | 10 | 4 | 40 | into joists; 2 per 1.5 m |
| **Motion (X, Y, Z, twist)** |
| 5 | Closed-loop NEMA 17 stepper + driver (e.g. 42HS + 2209 or integrated servo) | 4 | 45 | 180 | 2 on X (both bridge ends), 1 Y, 1 Z winch |
| 6 | V-wheel gantry plate kit (4 wheels, eccentric spacers) | 3 | 22 | 66 | 2 bridge ends, 1 carriage |
| 7 | GT2 6 mm belt, 10 m + 20T pulleys + idlers | 1 | 35 | 35 | X x2 3.1 m, Y 1.6 m |
| 8 | Winch drum (printed) + 2 mm Dyneema line, 5 m | 1 | 15 | 15 | drop to 0.85 m; line breaking load >150 kg |
| 9 | Brake for the Z axis: worm-gear NEMA 17 or electromagnetic brake | 1 | 60 | 60 | hub must not fall when power is lost |
| 10 | Pan servo (35 kg-cm metal gear) + slip ring 12-wire | 1 | 45 | 45 | twist; slip ring lets it turn >360 deg |
| 11 | Limit switches + drag chain 15x20, 3 m | 1 | 35 | 35 | homing; cables to the carriage |
| **Hub and tentacles** |
| 12 | Tendon servos: 12 x 25 kg-cm digital servo (or 12 x Dynamixel XL430 for feedback, ~+$600) | 12 | 18 | 216 | 4 per tentacle, each pulls one antagonistic pair |
| 13 | Printed vertebrae (PETG/TPU), 20 per tentacle | 60 | ~0.5 | 30 | filament; geometry from `model.tentacle()` (4 cm pitch, 34 -> 11 mm radius) |
| 14 | Nitinol or spring-steel backbone, 1 m | 3 | 12 | 36 | keeps vertebrae spaced and returns the arm straight |
| 15 | Tendon line (PE braid 0.5 mm, 100 m) + PTFE tube | 1 | 20 | 20 | 8 tendons per arm |
| 16 | Food-safe silicone sleeve (cast, Platinum cure, 1 kg) + molds | 1 | 60 | 60 | washable skin over each arm |
| 17 | Suckers: silicone suction cups 10-20 mm, or cast-in cups | 40 | 0.6 | 24 | distal 8 links of each arm (the sim's `SUCKER_LINKS`) |
| 18 | Micro vacuum pump 12 V + 3 solenoid valves + tubing | 1 | 45 | 45 | one valve per arm so arms grip independently |
| 19 | Hub shell + mounts (printed), bearings, fasteners | 1 | 30 | 30 | 190 mm cylinder |
| 19b | Per-arm extend/retract: N20 12 V gearmotor with encoder + printed spool + sleeve + limit switch | 3 | 35 | 105 | each arm reels itself up 25 cm into the hub or pays out 5 cm, so one arm can hold low while another works higher |
| **Electronics** |
| 20 | Controller: Raspberry Pi 5 (8 GB) | 1 | 80 | 80 | runs IK + task planner (`sim/control.py` logic) |
| 21 | Motion board: BTT Octopus / SKR (Klipper) or ESP32 + drivers | 1 | 60 | 60 | gantry steppers |
| 22 | Servo bus board: 2 x PCA9685 (or U2D2 for Dynamixel) | 1 | 20 | 20 | in the hub |
| 23 | 24 V 350 W PSU + 24->7.4 V 20 A buck for the hub servos | 1 | 55 | 55 | |
| 24 | Cameras: 2 x wide USB/CSI cameras (ceiling + hub) | 2 | 30 | 60 | object and arm-shape estimation |
| 25 | Current sensors + E-stop mushroom button + contactor | 1 | 40 | 40 | cuts motor power, Z brake engages |
| 26 | Wiring, connectors, 12-core cable to hub (4 m) | 1 | 40 | 40 | |
| **Total** | | | | **~$1,700** | about $2,300 with Dynamixel tendon servos |

Not included: tools, a 3D printer, ceiling repair, and your time (expect several weekends of tuning).

## Wiring

```
24 V PSU --+-- motion board -- 4x closed-loop NEMA 17 (X1, X2, Y, Z) + limit switches
           |                    Z brake (power-to-release: drops on E-stop)
           +-- E-stop contactor (cuts 24 V to motion board and hub buck)
           +-- 24->7.4 V buck --(12-core cable through drag chain + slip ring)--> hub
                                    hub: 2x PCA9685 -> 12 tendon servos, 1 pan servo
                                         3 N20 spool motors (DRV8833 x2) + 3 encoders + 3 limit switches
                                         3 vacuum solenoids, pump
Raspberry Pi 5 -- USB --> motion board (G-code / Klipper API)
               -- I2C/USB --> hub servo bus
               -- USB/CSI --> 2 cameras
```

## Mapping to the sim

| Sim (`sim/model.py`, `hub_arm()`) | Real part |
|---|---|
| `gx` slide, `a_gx` position actuator kp 3000 | 2 NEMA 17 on the bridge ends, GT2 belts in the 2040 rails |
| `gy` slide | NEMA 17 on the carriage, GT2 belt along the bridge |
| `drop` slide + `cable` tendon | winch drum, Dyneema line, braked NEMA 17 |
| `{a,b,c}_ext` slide, `{a,b,c}_a_ext` actuator (-0.25 to +0.05 m) | per-arm N20 spool in the hub (part 19b) |
| `twist` hinge | pan servo + slip ring |
| `tilt` hinge (kp 300) | compliance of the hanging hub, not an actuator you buy |
| `{a,b,c}_a_s{0..3}{x,y}` tendon actuators | 4 servos per arm, each winding one antagonistic tendon pair |
| `{a,b,c}_suck*` adhesion | suction cups on the distal links, one vacuum valve per arm |
| `grip_*` / `grip_hub_jar` weld | not real: in hardware the wrap + suction friction has to hold the object |

## Safety (read before mounting anything overhead)

- Screw brackets into joists. Moving mass is ~4 kg; plan for 4x that as a static and braking load per bracket pair.
- The Z axis must hold when power is cut (worm gear or brake). Test by pulling the plug with the hub lowered.
- Limit gantry speed to ~0.3 m/s near people, and keep the tentacles soft (silicone skin, low tendon force) so
  a hit is a push, not an impact.
- Keep the arms out of open flame: TPU softens around 80 C and silicone skins should stay below ~200 C.
- A real E-stop that cuts motor power, not a software button.

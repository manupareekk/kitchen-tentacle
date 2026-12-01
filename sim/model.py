"""Builds the MJCF for the kitchen + ceiling-gantry tentacle robot.

World frame: z up, metres, counter top at world.json counter_z (matches the
aligned splat). The same XML is loaded by the Python sim and the browser.
"""
import json, math, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORLD = json.load(open(os.path.join(ROOT, 'assets', 'world.json')))

CEIL = 2.30
RAIL_Z = 2.22
N_LINKS = 20
LINK_L = 0.04
SECTIONS = [(0, 6), (6, 12), (12, 16), (16, 20)]  # [start, end) link indices
R_BASE, R_TIP = 0.034, 0.011
SUCKER_LINKS = range(12, 20)

POT_R, POT_H, POT_T = 0.09, 0.12, 0.006
LID_R = 0.096
BAR_H = 0.085   # lid handle bar height above lid top
CROCK_R, CROCK_H = 0.05, 0.12
SPOON_L = 0.30
SALT_R, SALT_H = 0.024, 0.095
JAR_R, JAR_H = 0.075, 0.20
CAP_H = 0.012   # screw-cap half height
JAR_XML = '''<body name="jar" pos="{pos}">
      <freejoint name="jar"/>
      <geom name="jar" type="cylinder" size="{r} {h}" mass="0.9" rgba="0.80 0.86 0.90 0.9" condim="6" friction="1.0 0.02 0.01"/>
      <site name="jar_grip" pos="0 0 -0.03" size="0.006"/>
    </body>
    <body name="jar_cap" pos="{cap}">
      <freejoint name="jar_cap"/>
      <geom name="jar_cap" type="cylinder" size="{rc} {ch}" mass="0.05" rgba="0.55 0.40 0.25 1" condim="6" friction="1.0 0.02 0.01"/>
      {ribs}
      <site name="cap_rim" pos="{rim}" size="0.005"/>
    </body>'''


def cap_ribs(n=18):
    r = JAR_R + 0.004
    return '\n      '.join(f'<geom type="box" pos="{f(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), 0)}" euler="0 0 {2 * math.pi * k / n:.4f}" '
                           f'size="0.0015 0.003 {CAP_H * 0.9:.4f}" rgba="0.45 0.32 0.2 1" contype="0" conaffinity="0"/>' for k in range(n))


def f(*v):
    return ' '.join(f'{x:.4f}' for x in v)


def link_radius(i):
    return R_BASE + (R_TIP - R_BASE) * i / (N_LINKS - 1)


def ring(name, r, h, z0, t, n, rgba, extra=''):
    """Open cylinder wall from n boxes."""
    out = []
    for k in range(n):
        a = 2 * math.pi * k / n
        out.append(f'<geom name="{name}{k}" type="box" pos="{f((r + t / 2) * math.cos(a), (r + t / 2) * math.sin(a), z0 + h / 2)}" '
                   f'euler="0 0 {a:.4f}" size="{f(t / 2, r * math.pi / n * 1.08, h / 2)}" rgba="{rgba}" {extra}/>')
    return '\n'.join(out)


def tentacle(p='', rgba=None):
    xml, close = [], []
    for i in range(N_LINKS):
        r = link_radius(i)
        pos = '0 0 0' if i == 0 else f(0, 0, -LINK_L)
        rng = 0.55 if i < 12 else 1.15
        stiff = 4.0 * (1 - i / N_LINKS) + 1.2
        s = f'<body name="{p}link{i}" pos="{pos}">'
        if i == 12:
            s += f'<site name="{p}wrist" pos="0 0 0" size="0.012" rgba="1 1 0 0.0"/>'
        col = f' rgba="{rgba}"' if rgba else ''
        s += (f'<joint name="{p}jx{i}" type="hinge" axis="1 0 0" range="{-rng} {rng}" stiffness="{stiff:.3f}" damping="0.06" armature="0.002"/>'
              f'<joint name="{p}jy{i}" type="hinge" axis="0 1 0" range="{-rng} {rng}" stiffness="{stiff:.3f}" damping="0.06" armature="0.002"/>'
              f'<geom name="{p}lg{i}" class="tentacle" fromto="0 0 0 0 0 {-LINK_L:.4f}" size="{r:.4f}" mass="{0.02 * (1 - i / N_LINKS) + 0.004:.4f}"{col}/>')
        if i in SUCKER_LINKS:
            s += f'<geom class="sucker" pos="{f(0, r * 0.82, -LINK_L / 2)}" size="{r * 0.42:.4f}"/>'
        if i == N_LINKS - 1:
            s += f'<site name="{p}tip" pos="{f(0, 0, -LINK_L - r)}" size="0.008" rgba="1 0 0 0"/>'
        xml.append(s)
        close.append('</body>')
    return '\n'.join(xml) + '\n' + '\n'.join(close)


ARMS_ROOM = [  # prefix, bridge home x, gx range (relative), tentacle colour
    ('', 0.0, (-0.9, 0.9), None),
    ('r_', 0.8, (-0.9, 0.65), '0.78 0.30 0.42 1'),
    ('l_', -0.8, (-0.65, 0.9), '0.90 0.55 0.26 1'),
]
ROOM_CEIL = 2.44
RAIL_Y, RAIL_HALF_ROOM = 0.76, 1.6


def arm(p='', x0=0.0, xr=(-0.9, 0.9), rgba=None, room=False):
    """One gantry bridge + carriage + winch + tentacle. Every name is prefixed so several arms can share the rails."""
    tendons, acts = [], []
    for k, (a, b) in enumerate(SECTIONS):
        for ax in 'xy':
            tendons.append(f'<fixed name="{p}s{k}{ax}">' + ''.join(f'<joint joint="{p}j{ax}{i}" coef="1"/>' for i in range(a, b)) + '</fixed>')
            kp = [60, 40, 16, 12][k]
            lim = 0.55 * (b - a) if k < 2 else 1.15 * (b - a)
            acts.append(f'<position name="{p}a_s{k}{ax}" tendon="{p}s{k}{ax}" kp="{kp}" kv="{kp * 0.05:.2f}" ctrlrange="{-lim:.2f} {lim:.2f}" forcerange="-{kp * 1.2:.1f} {kp * 1.2:.1f}"/>')
    acts += [f'<adhesion name="{p}suck{i}" body="{p}link{i}" ctrlrange="0 1" gain="4"/>' for i in SUCKER_LINKS]
    gantry = [f'<position name="{p}a_gx" joint="{p}gx" kp="3000" kv="300" ctrlrange="{f(*xr)}"/>',
              f'<position name="{p}a_gy" joint="{p}gy" kp="2000" kv="200" ctrlrange="-0.7 0.7"/>',
              f'<position name="{p}a_drop" joint="{p}drop" kp="2500" kv="250" ctrlrange="0 0.85"/>',
              f'<position name="{p}a_twist" joint="{p}twist" kp="40" kv="4" ctrlrange="-6.3 6.3"/>']
    hw_bridge = hw_carriage = hw_hub = ''
    if room:
        hw_bridge = bridge_hardware(p)
        hw_carriage = (f'<geom class="hw" type="box" pos="0.045 0 0.048" size="0.028 0.06 0.018" material="alu"/>'
                       f'<geom class="hw" type="box" pos="-0.045 0 0.048" size="0.028 0.06 0.018" material="alu"/>'
                       f'<geom class="hw" type="cylinder" pos="0 0.095 -0.005" euler="0 1.5708 0" size="0.034 0.04" material="drum"/>'
                       f'<geom class="hw" type="cylinder" pos="0.07 0.095 -0.005" euler="0 1.5708 0" size="0.026 0.032" material="servo"/>'
                       f'<geom class="hw" type="cylinder" pos="0 -0.095 0.0" size="0.03 0.025" material="servo"/>')
        hw_hub = ''.join(f'<geom class="hw" type="box" pos="{f(0.062 * math.cos(a), 0.062 * math.sin(a), 0.0)}" euler="0 0 {a:.4f}" size="0.016 0.011 0.02" material="servo"/>'
                         for a in (0.7854, 2.3562, 3.9270, 5.4978))
    body = f'''<body name="{p}bridge" pos="{f(x0, 0, RAIL_Z)}">
      <joint name="{p}gx" type="slide" axis="1 0 0" range="{f(*xr)}" damping="40" armature="2"/>
      <geom type="box" size="0.035 0.80 0.025" class="rail" mass="4" rgba="0.25 0.27 0.3 1"/>{hw_bridge}
      <body name="{p}carriage" pos="0 0 -0.05">
        <joint name="{p}gy" type="slide" axis="0 1 0" range="-0.7 0.7" damping="30" armature="1"/>
        <geom type="box" size="0.07 0.07 0.03" class="rail" mass="2" rgba="0.92 0.55 0.15 1"/>
        <geom type="cylinder" pos="0 0 -0.035" size="0.03 0.012" class="rail" mass="0.2" rgba="0.2 0.2 0.22 1"/>{hw_carriage}
        <site name="{p}spool" pos="0 0 -0.045" size="0.005"/>
        <body name="{p}hub" pos="0 0 -0.09">
          <joint name="{p}drop" type="slide" axis="0 0 -1" range="0 0.85" damping="25" armature="1"/>
          <joint name="{p}twist" type="hinge" axis="0 0 1" range="-6.3 6.3" damping="0.6" armature="0.02"/>
          <geom type="cylinder" size="0.045 0.022" class="rail" mass="0.4" rgba="0.92 0.55 0.15 1"/>{hw_hub}
          <site name="{p}hub_top" pos="0 0 0.022" size="0.005"/>
          <body name="{p}tentacle" pos="0 0 -0.024">
{tentacle(p, rgba)}
          </body>
        </body>
      </body>
    </body>'''
    return dict(
        body=body,
        tendon=f'<spatial name="{p}cable" width="0.004" rgba="0.1 0.1 0.1 1"><site site="{p}spool"/><site site="{p}hub_top"/></spatial>\n    ' + '\n    '.join(tendons),
        act='\n    '.join(gantry) + '\n    ' + '\n    '.join(acts),
        eq='\n    '.join(f'<weld name="grip_{p}{o}" body1="{p}link15" body2="{o}" active="false" solref="0.01 1"/>' for o in ('lid', 'salt', 'spoon')),
        contact=f'<exclude body1="{p}hub" body2="{p}link0"/>')


HUB_ARMS = [('a_', 0.0, '0.85 0.38 0.30 1'), ('b_', 2.0944, '0.90 0.55 0.26 1'), ('c_', 4.1888, '0.78 0.30 0.42 1')]
HUB_R, HUB_SPLAY = 0.07, 0.22
EXT_RETRACT, EXT_OUT = 0.20, 0.20  # per-arm spool: pull the arm up into its sleeve, or pay out a little


def quat_zx(az, ax):
    """Quaternion (w x y z) for a yaw az about z followed by a roll ax about the new x."""
    cz, sz, cx, sx = math.cos(az / 2), math.sin(az / 2), math.cos(ax / 2), math.sin(ax / 2)
    return f(cz * cx, cz * sx, sz * sx, sz * cx)


def tentacle_act(p):
    tendons, acts = [], []
    for k, (a, b) in enumerate(SECTIONS):
        for ax in 'xy':
            tendons.append(f'<fixed name="{p}s{k}{ax}">' + ''.join(f'<joint joint="{p}j{ax}{i}" coef="1"/>' for i in range(a, b)) + '</fixed>')
            kp = [60, 40, 16, 12][k]
            lim = 0.55 * (b - a) if k < 2 else 1.15 * (b - a)
            acts.append(f'<position name="{p}a_s{k}{ax}" tendon="{p}s{k}{ax}" kp="{kp}" kv="{kp * 0.05:.2f}" ctrlrange="{-lim:.2f} {lim:.2f}" forcerange="-{kp * 1.2:.1f} {kp * 1.2:.1f}"/>')
    acts += [f'<adhesion name="{p}suck{i}" body="{p}link{i}" ctrlrange="0 1" gain="4"/>' for i in SUCKER_LINKS]
    return tendons, acts


def hub_arm():
    """One light gantry (2040 extrusion bridge, belt-driven V-wheel carriage, winch drop, pan + tilt wrist) carrying
    a hub with three tentacles on its rim, 120 degrees apart and splayed outward like a soft multi-finger gripper."""
    tendons, acts, mounts, eq = [], [], [], []
    for p, az, rgba in HUB_ARMS:
        t, a = tentacle_act(p); tendons += t; acts += a
        mounts.append(f'<body name="{p}tentacle" pos="{f(HUB_R * math.cos(az), HUB_R * math.sin(az), -0.062)}" quat="{quat_zx(az - math.pi / 2, HUB_SPLAY)}">'
                      f'<geom class="hw" type="cylinder" pos="0 0 0.006" size="0.038 0.008" material="alu"/>'
                      f'<geom class="hw" type="cylinder" pos="0 0 {EXT_RETRACT / 2 + 0.01:.4f}" size="0.037 {EXT_RETRACT / 2:.4f}" material="alu" rgba="0.6 0.62 0.65 0.35"/>'  # sleeve the arm retracts into
                      f'<body name="{p}ext"><joint name="{p}ext" type="slide" axis="0 0 -1" range="{-EXT_RETRACT} {EXT_OUT}" damping="30" armature="0.3"/><inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>'
                      f'\n{tentacle(p, rgba)}\n</body></body>')
        acts.append(f'<position name="{p}a_ext" joint="{p}ext" kp="1500" kv="150" ctrlrange="{-EXT_RETRACT} {EXT_OUT}"/>')
        eq += [f'<weld name="grip_{p}{o}" body1="{p}link15" body2="{o}" active="false" solref="0.01 1"/>' for o in ('lid', 'salt', 'spoon', 'pot', 'jar', 'jar_cap')]
        eq.append(f'<connect name="turn_{p}cap" body1="{p}link15" body2="jar_cap" anchor="0 0 0" active="false" solref="0.01 1"/>')
        mounts.append(f'<geom class="hw" type="box" pos="{f(0.045 * math.cos(az + 1.0472), 0.045 * math.sin(az + 1.0472), 0.012)}" euler="0 0 {az:.4f}" size="0.021 0.021 0.019" material="servo"/>')
    eq.append('<weld name="grip_hub_jar" body1="hub" body2="jar" active="false" solref="0.01 1"/>')
    eq.append('<weld name="grip_hub_pot" body1="hub" body2="pot" active="false" solref="0.01 1"/>')
    eq.append(f'<connect name="thread" body1="jar" body2="jar_cap" anchor="0 0 {JAR_H / 2 + CAP_H:.4f}" solref="0.005 1"/>')
    gantry = ['<position name="a_gx" joint="gx" kp="9000" kv="900" ctrlrange="-1.3 1.3"/>',
              '<position name="a_gy" joint="gy" kp="7000" kv="700" ctrlrange="-0.7 0.7"/>',
              '<position name="a_drop" joint="drop" kp="2500" kv="250" ctrlrange="0 0.85"/>',
              '<position name="a_twist" joint="twist" kp="40" kv="4" ctrlrange="-6.3 6.3"/>',
              '<position name="a_tilt" joint="tilt" kp="300" kv="20" ctrlrange="-0.5 0.5"/>']
    nema = lambda pos: f'<geom class="hw" type="box" pos="{pos}" size="0.021 0.021 0.024" material="servo"/>'
    hw_bridge = ''.join(f'<geom class="hw" type="box" pos="{f(0, sy * RAIL_Y, 0.05)}" size="0.05 0.03 0.004" material="alu"/>'
                        f'<geom class="hw" type="cylinder" pos="{f(0.035, sy * (RAIL_Y - 0.016), 0.03)}" size="0.012 0.006" material="belt"/>'
                        f'<geom class="hw" type="cylinder" pos="{f(-0.035, sy * (RAIL_Y - 0.016), 0.03)}" size="0.012 0.006" material="belt"/>'
                        + nema(f(0, sy * (RAIL_Y - 0.06), 0.03)) for sy in (-1, 1))
    hw_bridge += ''.join(f'<geom class="hw" type="box" pos="{f(sx * 0.012, 0, 0)}" size="0.001 0.70 0.003" material="belt"/>' for sx in (-1, 1))
    hw_bridge += nema(f(0, 0.66, -0.045))
    body = f'''<body name="bridge" pos="{f(0, 0, RAIL_Z)}">
      <joint name="gx" type="slide" axis="1 0 0" range="-1.3 1.3" damping="40" armature="2"/>
      <geom name="bridge_ext" type="box" size="0.01 0.80 0.02" class="rail" mass="1.2" material="alu"/>
      <geom class="hw" type="box" size="0.0105 0.80 0.003" material="servo"/>{hw_bridge}
      <body name="carriage" pos="0 0 -0.035">
        <joint name="gy" type="slide" axis="0 1 0" range="-0.7 0.7" damping="30" armature="1"/>
        <geom type="box" size="0.05 0.045 0.004" class="rail" mass="0.4" material="alu"/>
        <geom class="hw" type="cylinder" pos="0 0.07 -0.015" euler="0 1.5708 0" size="0.03 0.03" material="drum"/>
        {nema("0.055 0.07 -0.015")}
        <site name="spool" pos="0 0 -0.02" size="0.005"/>
        <body name="hub" pos="0 0 -0.12">
          <joint name="drop" type="slide" axis="0 0 -1" range="0 0.85" damping="25" armature="1"/>
          <joint name="twist" type="hinge" axis="0 0 1" range="-6.3 6.3" damping="0.6" armature="0.02"/>
          <joint name="tilt" type="hinge" axis="1 0 0" range="-0.5 0.5" damping="0.6" armature="0.02"/>
          <geom name="hub" type="cylinder" pos="0 0 -0.02" size="0.095 0.035" class="rail" mass="0.9" material="drum"/>
          <geom class="hw" type="cylinder" pos="0 0 0.025" size="0.03 0.012" material="servo"/>
          <site name="hub_top" pos="0 0 0.037" size="0.005"/>
          <site name="hub_grip" pos="0 0 -0.30" size="0.005"/>
          {"".join(mounts)}
        </body>
      </body>
    </body>'''
    return dict(body=body,
                tendon='<spatial name="cable" width="0.003" rgba="0.1 0.1 0.1 1"><site site="spool"/><site site="hub_top"/></spatial>\n    ' + '\n    '.join(tendons),
                act='\n    '.join(gantry + acts), eq='\n    '.join(eq),
                contact=''.join(f'<exclude body1="{b}" body2="{p}link{i}"/>' for p, _, _ in HUB_ARMS for b in ('hub', f'{p}tentacle') for i in range(8)))


def bridge_hardware(p):
    """Visual drive hardware on a bridge: end trucks on the linear guides, rack pinion servos, Y belt, cable chain."""
    g = []
    for sy in (-1, 1):
        y = sy * RAIL_Y
        g.append(f'<geom name="{p}truck{"lr"[sy > 0]}" type="box" pos="{f(0, y, 0.012)}" size="0.075 0.035 0.022" material="alu" contype="4" conaffinity="4" density="0"/>')
        g.append(f'<geom class="hw" type="cylinder" pos="{f(0.05, y - sy * 0.075, 0.035)}" size="0.03 0.05" material="servo"/>')
        g.append(f'<geom class="hw" type="box" pos="{f(0.05, y - sy * 0.075, 0.095)}" size="0.03 0.03 0.012" material="alu"/>')
        g.append(f'<geom class="hw" type="cylinder" pos="{f(0.05, y - sy * 0.045, 0.048)}" size="0.02 0.008" material="steel"/>')
    for sx in (-1, 1):
        g.append(f'<geom class="hw" type="box" pos="{f(sx * 0.037, 0, 0)}" size="0.0025 0.72 0.008" material="belt"/>')
    for sy in (-1, 1):
        g.append(f'<geom class="hw" type="cylinder" pos="{f(0, sy * 0.72, 0)}" euler="0 1.5708 0" size="0.016 0.04" material="steel"/>')
    g.append(f'<geom class="hw" type="cylinder" pos="0 0.66 -0.045" euler="1.5708 0 0" size="0.028 0.045" material="servo"/>')
    for k in range(-14, 15):
        g.append(f'<geom class="hw" type="box" pos="{f(0, k * 0.05, 0.036)}" size="0.022 0.021 0.011" material="chain"/>')
    return ''.join(g)


def room_xml(light=False):
    """Static kitchen room around the island: walls, ceiling, back counter run, sink, fridge, ceiling rail system.
    light=True: consumer rails (2040 extrusion on ceiling brackets + GT2 belt) instead of guide rail + gear rack."""
    L = RAIL_HALF_ROOM
    g = []
    box = lambda n, c, s, m, extra='': g.append(f'<geom name="{n}" type="box" pos="{f(*c)}" size="{f(*s)}" material="{m}" {extra}/>')
    box('room_floor', (0, -0.1, -0.01), (2.3, 1.95, 0.01), 'floor')
    box('room_ceiling', (0, -0.1, ROOM_CEIL + 0.02), (2.3, 1.95, 0.02), 'ceiling', 'contype="0" conaffinity="0"')
    box('wall_back', (0, 1.86, ROOM_CEIL / 2), (2.3, 0.02, ROOM_CEIL / 2), 'wall', 'contype="0" conaffinity="0"')
    box('wall_left', (-2.3, -0.1, ROOM_CEIL / 2), (0.02, 1.95, ROOM_CEIL / 2), 'wall', 'contype="0" conaffinity="0"')
    box('wall_right', (2.3, -0.1, ROOM_CEIL / 2), (0.02, 1.95, ROOM_CEIL / 2), 'wall', 'contype="0" conaffinity="0"')
    # island (holds the cooktop, pot and utensils)
    box('island', (0.05, 0.21, 0.435), (0.82, 0.5, 0.435), 'cabinet')
    box('island_top', (0.05, 0.21, 0.89), (0.85, 0.53, 0.02), 'quartz')
    for k in range(4):
        box(f'island_door{k}', (-0.57 + k * 0.41, -0.292, 0.45), (0.19, 0.004, 0.36), 'cabinet_door', 'contype="0" conaffinity="0"')
        box(f'island_pull{k}', (-0.57 + k * 0.41 + 0.13, -0.3, 0.72), (0.004, 0.006, 0.05), 'steel', 'contype="0" conaffinity="0"')
    # back run: base cabinets, worktop, sink, uppers, window
    box('back_base', (-0.35, 1.53, 0.435), (1.6, 0.31, 0.435), 'cabinet', 'contype="0" conaffinity="0"')
    box('back_top', (-0.35, 1.52, 0.89), (1.62, 0.33, 0.02), 'quartz', 'contype="0" conaffinity="0"')
    box('sink', (-0.5, 1.5, 0.905), (0.3, 0.2, 0.008), 'steel', 'contype="0" conaffinity="0"')
    g.append(f'<geom name="faucet" type="capsule" fromto="{f(-0.5, 1.75, 0.91, -0.5, 1.75, 1.2)}" size="0.012" material="steel" contype="0" conaffinity="0"/>')
    g.append(f'<geom name="faucet_spout" type="capsule" fromto="{f(-0.5, 1.75, 1.2, -0.5, 1.58, 1.16)}" size="0.01" material="steel" contype="0" conaffinity="0"/>')
    for k in range(7):
        box(f'back_door{k}', (-1.75 + k * 0.4, 1.218, 0.45), (0.185, 0.004, 0.36), 'cabinet_door', 'contype="0" conaffinity="0"')
    box('window', (-0.5, 1.835, 1.55), (0.55, 0.01, 0.38), 'window', 'contype="0" conaffinity="0"')
    for x in (-1.55, 0.55):
        box(f'upper{x:+.0f}', (x, 1.68, 1.85), (0.45, 0.17, 0.35), 'cabinet', 'contype="0" conaffinity="0"')
    box('fridge', (1.75, 1.42, 0.95), (0.42, 0.4, 0.95), 'steel', 'contype="0" conaffinity="0"')
    box('fridge_gap', (1.75, 1.015, 1.25), (0.42, 0.004, 0.004), 'chain', 'contype="0" conaffinity="0"')
    if light:
        g.append(light_rails_xml(L))
    # ceiling rail system: unistrut + hanger rods, extrusion, linear guide, gear rack, cable tray
    for sy in (() if light else (-1, 1)):
        y = sy * RAIL_Y
        box(f'strut{sy:+d}', (0, y, ROOM_CEIL - 0.02), (L + 0.05, 0.022, 0.02), 'strut', 'contype="0" conaffinity="0"')
        box(f'rail{sy:+d}', (0, y, RAIL_Z + 0.086), (L, 0.02, 0.04), 'alu', 'contype="0" conaffinity="0"')
        box(f'guide{sy:+d}', (0, y, RAIL_Z + 0.04), (L, 0.0075, 0.006), 'steel', 'contype="0" conaffinity="0"')
        box(f'rack{sy:+d}', (0, y - sy * 0.03, RAIL_Z + 0.06), (L, 0.006, 0.012), 'rack', 'contype="0" conaffinity="0"')
        for k in range(int(2 * L / 0.03)):
            box(f'tooth{sy:+d}_{k}', (-L + 0.015 + k * 0.03, y - sy * 0.037, RAIL_Z + 0.06), (0.005, 0.003, 0.011), 'rack', 'contype="0" conaffinity="0"')
        for k in range(6):
            x = -L + 0.1 + k * (2 * L - 0.2) / 5
            g.append(f'<geom name="rod{sy:+d}_{k}" type="cylinder" pos="{f(x, y, (RAIL_Z + 0.126 + ROOM_CEIL - 0.04) / 2)}" size="{f(0.008, (ROOM_CEIL - 0.04 - RAIL_Z - 0.126) / 2)}" material="steel" contype="0" conaffinity="0"/>')
        box(f'tray{sy:+d}', (0, y + sy * 0.11, ROOM_CEIL - 0.05), (L, 0.05, 0.012), 'strut', 'contype="0" conaffinity="0"')
        for k in range(30):
            box(f'tchain{sy:+d}_{k}', (-L + 0.1 + k * 0.1, y + sy * 0.11, ROOM_CEIL - 0.03), (0.045, 0.035, 0.012), 'chain', 'contype="0" conaffinity="0"')
        for k in range(3):
            g.append(f'<geom name="endstop{sy:+d}_{k}" type="box" pos="{f((k - 1) * L, y, RAIL_Z + 0.086)}" size="0.02 0.03 0.05" material="servo" contype="0" conaffinity="0"/>' if k != 1 else '')
    for x, y in ((-1.2, -0.9), (1.2, -0.9), (-1.2, 1.2), (1.2, 1.2), (0, -1.4)):
        g.append(f'<geom name="downlight{x:+.1f}{y:+.1f}" type="cylinder" pos="{f(x, y, ROOM_CEIL - 0.003)}" size="0.07 0.003" material="lamp" contype="0" conaffinity="0"/>')
    lights = ''.join(f'<light pos="{f(x, y, ROOM_CEIL - 0.1)}" dir="0 0 -1" diffuse="0.25 0.24 0.22" castshadow="false"/>'
                     for x, y in ((-1.2, -0.9), (1.2, -0.9), (-1.2, 1.2), (1.2, 1.2)))
    return lights + '\n    ' + '\n    '.join(x for x in g if x)


def light_rails_xml(L):
    """2040 aluminium extrusion rails hung from the ceiling on short drop brackets, GT2 belt along each, end idlers."""
    g = []
    for sy in (-1, 1):
        y = sy * RAIL_Y
        g.append(f'<geom name="xrail{sy:+d}" type="box" pos="{f(0, y, RAIL_Z + 0.05)}" size="{f(L, 0.01, 0.02)}" material="alu" contype="0" conaffinity="0"/>')
        g.append(f'<geom name="xslot{sy:+d}" type="box" pos="{f(0, y, RAIL_Z + 0.05)}" size="{f(L, 0.0105, 0.003)}" material="servo" contype="0" conaffinity="0"/>')
        g.append(f'<geom name="xbelt{sy:+d}" type="box" pos="{f(0, y - sy * 0.016, RAIL_Z + 0.05)}" size="{f(L - 0.03, 0.001, 0.003)}" material="belt" contype="0" conaffinity="0"/>')
        for k in range(5):
            x = -L + 0.1 + k * (2 * L - 0.2) / 4
            g.append(f'<geom name="bracket{sy:+d}_{k}" type="box" pos="{f(x, y, (RAIL_Z + 0.07 + ROOM_CEIL) / 2)}" size="{f(0.015, 0.012, (ROOM_CEIL - RAIL_Z - 0.07) / 2)}" material="alu" contype="0" conaffinity="0"/>')
            g.append(f'<geom name="bplate{sy:+d}_{k}" type="box" pos="{f(x, y, ROOM_CEIL - 0.004)}" size="0.04 0.03 0.004" material="alu" contype="0" conaffinity="0"/>')
        for sx in (-1, 1):
            g.append(f'<geom name="idler{sy:+d}{sx:+d}" type="cylinder" pos="{f(sx * (L - 0.02), y - sy * 0.016, RAIL_Z + 0.05)}" size="0.012 0.006" material="steel" contype="0" conaffinity="0"/>')
    return '\n    '.join(g)


ROOM_ASSETS = '''
    <material name="alu" rgba="0.70 0.72 0.75 1" specular="0.6" shininess="0.6"/>
    <material name="servo" rgba="0.12 0.12 0.14 1" specular="0.4"/>
    <material name="drum" rgba="0.55 0.57 0.6 1" specular="0.6"/>
    <material name="belt" rgba="0.08 0.08 0.08 1"/>
    <material name="chain" rgba="0.15 0.15 0.16 1"/>
    <material name="rack" rgba="0.45 0.46 0.48 1" specular="0.7"/>
    <material name="strut" rgba="0.55 0.58 0.6 1"/>
    <material name="floor" rgba="0.55 0.43 0.32 1"/>
    <material name="ceiling" rgba="0.93 0.93 0.92 1" emission="0.45"/>
    <material name="wall" rgba="0.86 0.85 0.81 1" emission="0.12"/>
    <material name="cabinet" rgba="0.24 0.32 0.38 1"/>
    <material name="cabinet_door" rgba="0.28 0.37 0.44 1"/>
    <material name="quartz" rgba="0.92 0.91 0.89 1" specular="0.5" shininess="0.6"/>
    <material name="window" rgba="0.75 0.88 1.0 1" emission="0.9"/>
    <material name="lamp" rgba="1 0.97 0.9 1" emission="1"/>'''


def build(room=False, hub=False):
    room = room or hub
    W = WORLD
    cz = W['counter_z']
    st = W['stove']
    sx, sy = st['pos']
    shx, shy, shz = st['half']
    top = cz + 2 * shz
    bx, by = sx + 0.13 * math.cos(st['yaw']) - (-0.10) * math.sin(st['yaw']), sy + 0.13 * math.sin(st['yaw']) + (-0.10) * math.cos(st['yaw'])
    cr = W['crock']['pos']
    sl = W['hub_salt'] if hub else W['salt']['pos']  # hub: away from the lid path and the jar's put-down spot
    lid_z = top + POT_H + 0.003
    arms = [hub_arm()] if hub else [arm(*a_[:3], rgba=a_[3], room=True) for a_ in ARMS_ROOM] if room else [arm()]
    OLD_FLOOR = f'''<geom name="floor" type="plane" size="3 3 0.05" class="hidden"/>
    <geom name="counter" type="box" pos="{f(-0.10, -0.05, cz / 2)}" euler="0 0 0.785" size="{f(0.62, 0.62, cz / 2)}" class="hidden"/>'''
    OLD_GANTRY = f'''<geom name="ceiling_l" type="box" pos="{f(0, -0.76, RAIL_Z + 0.02)}" size="0.95 0.025 0.02" class="rail"/>
    <geom name="ceiling_r" type="box" pos="{f(0, 0.76, RAIL_Z + 0.02)}" size="0.95 0.025 0.02" class="rail"/>
    <geom name="hanger1" type="cylinder" pos="{f(-0.8, -0.76, (RAIL_Z + CEIL) / 2 + 0.3)}" size="{f(0.012, (CEIL - RAIL_Z) / 2 + 0.3)}" class="rail"/>
    <geom name="hanger2" type="cylinder" pos="{f(0.8, -0.76, (RAIL_Z + CEIL) / 2 + 0.3)}" size="{f(0.012, (CEIL - RAIL_Z) / 2 + 0.3)}" class="rail"/>
    <geom name="hanger3" type="cylinder" pos="{f(-0.8, 0.76, (RAIL_Z + CEIL) / 2 + 0.3)}" size="{f(0.012, (CEIL - RAIL_Z) / 2 + 0.3)}" class="rail"/>
    <geom name="hanger4" type="cylinder" pos="{f(0.8, 0.76, (RAIL_Z + CEIL) / 2 + 0.3)}" size="{f(0.012, (CEIL - RAIL_Z) / 2 + 0.3)}" class="rail"/>'''
    J = lambda key: '\n    '.join(x[key] for x in arms)
    return f'''<mujoco model="kitchen tentacle">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5"/>
  <visual><global offwidth="1080" offheight="1920"/><quality shadowsize="4096"/>{'<headlight ambient="0.3 0.3 0.3" diffuse="0.35 0.35 0.35"/>' if room else ''}</visual>
  <default>
    <geom contype="1" conaffinity="1" friction="1.0 0.02 0.002" solref="0.004 1"/>
    <default class="tentacle"><geom type="capsule" contype="2" conaffinity="1" rgba="0.85 0.38 0.30 1" friction="1.0 0.02 0.002" condim="4"/></default>
    <default class="sucker"><geom type="sphere" contype="0" conaffinity="0" rgba="0.98 0.85 0.75 1" group="1"/></default>
    <default class="rail"><geom contype="0" conaffinity="0" rgba="0.62 0.64 0.68 1"/></default>
    <default class="hw"><geom contype="0" conaffinity="0" density="0" group="1"/></default>
    <default class="hidden"><geom group="3" rgba="0.5 0.5 0.5 0.3"/></default>
  </default>
  <asset>
    <material name="steel" rgba="0.72 0.74 0.77 1" specular="0.8" shininess="0.8"/>
    <material name="glass" rgba="0.12 0.12 0.13 1" specular="0.9" shininess="0.9"/>
    <material name="wood" rgba="0.66 0.47 0.28 1"/>
    <material name="crock" rgba="0.90 0.88 0.82 1"/>
{ROOM_ASSETS if room else ''}
  </asset>
  <worldbody>
    <light name="key" pos="0.3 -0.6 2.6" dir="-0.1 0.3 -1" diffuse="0.8 0.8 0.8" castshadow="true"/>
    <light name="fill" pos="-1 1 2.5" dir="0.4 -0.4 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>
    {room_xml(light=hub) if room else OLD_FLOOR}
    <geom name="mitt" type="box" pos="{f(*WORLD["lid_rest"], cz + 0.008)}" size="0.10 0.08 0.008" class="hidden"/>
    <!-- induction cooktop -->
    <body name="stove" pos="{f(sx, sy, cz + shz)}" euler="0 0 {st['yaw']}">
      <geom name="stove" type="box" size="{f(shx, shy, shz)}" material="glass"/>
      <geom name="stove_frame" type="box" size="{f(shx + 0.004, shy + 0.004, shz * 0.9)}" pos="0 0 -0.001" rgba="0.55 0.56 0.58 1" contype="0" conaffinity="0"/>
      <geom name="burner" type="cylinder" pos="{f(0, 0, shz + 0.0005)}" size="0.105 0.0008" rgba="0.35 0.35 0.37 1" contype="0" conaffinity="0"/>
      <geom name="button" type="cylinder" pos="{f(0.15, -0.105, shz + 0.001)}" size="0.018 0.0015" rgba="0.15 0.6 0.95 1" contype="0" conaffinity="0"/>
      <site name="button" pos="{f(0.15, -0.105, shz + 0.003)}" size="0.02"/>
    </body>
    <!-- pot (static) -->
    <body name="pot" pos="{f(sx, sy, top)}">
      {'<freejoint name="pot"/>' if hub else ''}
      <geom name="pot_base" type="cylinder" pos="0 0 0.004" size="{f(POT_R + POT_T, 0.004)}" material="steel"/>
      {ring('pot_w', POT_R, POT_H, 0, POT_T, 24, '0.72 0.74 0.77 1', 'material="steel"')}
      <geom name="pot_hl" type="capsule" fromto="{f(-POT_R - 0.01, 0, POT_H - 0.03, -POT_R - 0.045, 0, POT_H - 0.025)}" size="0.008" material="steel"/>
      <geom name="pot_hr" type="capsule" fromto="{f(POT_R + 0.01, 0, POT_H - 0.03, POT_R + 0.045, 0, POT_H - 0.025)}" size="0.008" material="steel"/>
      <geom name="soup" type="cylinder" pos="{f(0, 0, 0.06)}" size="{f(POT_R - 0.002, 0.0015)}" rgba="0.78 0.42 0.16 0.95" contype="0" conaffinity="0"/>
      <site name="pot_center" pos="{f(0, 0, POT_H)}" size="0.01"/>
      <site name="pot_hl" pos="{f(-POT_R - 0.03, 0, POT_H - 0.027)}" size="0.006"/>
      <site name="pot_hr" pos="{f(POT_R + 0.03, 0, POT_H - 0.027)}" size="0.006"/>
      {f'<geom name="soup_mass" type="cylinder" pos="0 0 0.035" size="{f(POT_R - 0.004, 0.03)}" mass="1.6" contype="0" conaffinity="0" group="3"/>' if hub else ''}
    </body>
    <body name="lid" pos="{f(sx, sy, lid_z)}" euler="0 0 1.5708">
      <freejoint name="lid"/>
      <geom name="lid_disk" type="cylinder" size="{f(LID_R, 0.003)}" mass="0.18" material="steel"/>
      <geom name="lid_lip" type="cylinder" pos="0 0 -0.008" size="{f(POT_R - 0.006, 0.005)}" mass="0.02" material="steel"/>
      <geom name="lid_post1" type="box" pos="{f(-0.035, 0, BAR_H / 2)}" size="{f(0.004, 0.006, BAR_H / 2)}" mass="0.01" rgba="0.2 0.2 0.2 1"/>
      <geom name="lid_post2" type="box" pos="{f(0.035, 0, BAR_H / 2)}" size="{f(0.004, 0.006, BAR_H / 2)}" mass="0.01" rgba="0.2 0.2 0.2 1"/>
      <geom name="lid_bar" type="capsule" fromto="{f(-0.039, 0, BAR_H, 0.039, 0, BAR_H)}" size="0.0075" mass="0.02" rgba="0.2 0.2 0.2 1"/>
      <site name="lid_bar" pos="{f(0, 0, BAR_H)}" size="0.006"/>
    </body>
    <!-- utensil crock + wooden spoon -->
    <body name="crock" pos="{f(cr[0], cr[1], cz)}">
      <geom name="crock_base" type="cylinder" pos="0 0 0.005" size="{f(CROCK_R + 0.006, 0.005)}" material="crock"/>
      {ring('crock_w', CROCK_R, CROCK_H, 0, 0.006, 16, '0.90 0.88 0.82 1', 'material="crock"')}
    </body>
    <body name="spoon" pos="{f(cr[0], cr[1], cz + 0.012 + SPOON_L / 2)}" euler="0.12 0 0">
      <freejoint name="spoon"/>
      <geom name="spoon_handle" type="capsule" fromto="{f(0, 0, -SPOON_L / 2 + 0.05, 0, 0, SPOON_L / 2)}" size="0.0115" mass="0.05" material="wood"/>
      <geom name="spoon_bowl" type="ellipsoid" pos="{f(0, 0, -SPOON_L / 2 + 0.03)}" size="0.026 0.009 0.03" mass="0.02" material="wood"/>
      <site name="spoon_grip" pos="{f(0, 0, SPOON_L / 2 - 0.04)}" size="0.006"/>
      <site name="spoon_bowl" pos="{f(0, 0, -SPOON_L / 2 + 0.03)}" size="0.006"/>
    </body>
    <body name="salt" pos="{f(sl[0], sl[1], cz + SALT_H / 2 + 0.001)}">
      <freejoint name="salt"/>
      <geom name="salt" type="cylinder" size="{f(SALT_R, SALT_H / 2)}" mass="0.12" rgba="0.93 0.93 0.95 1" condim="6" friction="0.9 0.02 0.01"/>
      <geom name="salt_cap" type="cylinder" pos="{f(0, 0, SALT_H / 2 + 0.008)}" size="{f(SALT_R * 0.95, 0.008)}" mass="0.01" rgba="0.75 0.76 0.8 1"/>
      <site name="salt_grip" pos="0 0 0.005" size="0.006"/>
      <site name="salt_cap" pos="{f(0, 0, SALT_H / 2 + 0.016)}" size="0.005"/>
    </body>
    {JAR_XML.format(pos=f(*W['jar']['pos'], cz + JAR_H / 2 + 0.001), r=JAR_R, h=JAR_H / 2, cap=f(*W['jar']['pos'], cz + JAR_H + 0.001 + CAP_H),
                    rc=JAR_R + 0.004, ch=CAP_H, rim=f(JAR_R + 0.004, 0, 0), ribs=cap_ribs()) if hub else ''}
    {f'<geom name="trivet" type="cylinder" pos="{f(*W["hub_trivet"], cz + 0.006)}" size="0.11 0.006" rgba="0.62 0.45 0.30 1"/>' if hub else ''}
    {'' if room else OLD_GANTRY}
    {J("body")}
  </worldbody>
  <tendon>
    {J("tendon")}
  </tendon>
  <contact>
    {J("contact")}
  </contact>
  <actuator>
    {J("act")}
  </actuator>
  <equality>
    {J("eq")}
  </equality>
  <sensor>
    <framepos name="tip_pos" objtype="site" objname="{'a_tip' if hub else 'tip'}"/>
  </sensor>
</mujoco>'''


def write(path=None, room=False, hub=False):
    path = path or os.path.join(ROOT, 'assets', 'hub.xml' if hub else 'room.xml' if room else 'scene.xml')
    open(path, 'w').write(build(room, hub))
    return path


if __name__ == '__main__':
    import mujoco
    import sys
    p = write(room='room' in sys.argv, hub='hub' in sys.argv)
    m = mujoco.MjModel.from_xml_path(p)
    print(p, 'nq', m.nq, 'nv', m.nv, 'nu', m.nu, 'nbody', m.nbody)

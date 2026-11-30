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


def tentacle():
    xml, close = [], []
    for i in range(N_LINKS):
        r = link_radius(i)
        pos = '0 0 0' if i == 0 else f(0, 0, -LINK_L)
        rng = 0.55 if i < 12 else 1.15
        stiff = 4.0 * (1 - i / N_LINKS) + 1.2
        s = f'<body name="link{i}" pos="{pos}">'
        if i == 12:
            s += '<site name="wrist" pos="0 0 0" size="0.012" rgba="1 1 0 0.0"/>'
        s += (f'<joint name="jx{i}" type="hinge" axis="1 0 0" range="{-rng} {rng}" stiffness="{stiff:.3f}" damping="0.06" armature="0.002"/>'
              f'<joint name="jy{i}" type="hinge" axis="0 1 0" range="{-rng} {rng}" stiffness="{stiff:.3f}" damping="0.06" armature="0.002"/>'
              f'<geom name="lg{i}" class="tentacle" fromto="0 0 0 0 0 {-LINK_L:.4f}" size="{r:.4f}" mass="{0.02 * (1 - i / N_LINKS) + 0.004:.4f}"/>')
        if i in SUCKER_LINKS:
            s += f'<geom class="sucker" pos="{f(0, r * 0.82, -LINK_L / 2)}" size="{r * 0.42:.4f}"/>'
        if i == N_LINKS - 1:
            s += f'<site name="tip" pos="{f(0, 0, -LINK_L - r)}" size="0.008" rgba="1 0 0 0"/>'
        xml.append(s)
        close.append('</body>')
    return '\n'.join(xml) + '\n' + '\n'.join(close)


def build():
    W = WORLD
    cz = W['counter_z']
    st = W['stove']
    sx, sy = st['pos']
    shx, shy, shz = st['half']
    top = cz + 2 * shz
    bx, by = sx + 0.13 * math.cos(st['yaw']) - (-0.10) * math.sin(st['yaw']), sy + 0.13 * math.sin(st['yaw']) + (-0.10) * math.cos(st['yaw'])
    cr = W['crock']['pos']
    sl = W['salt']['pos']
    lid_z = top + POT_H + 0.003
    tendons, acts = [], []
    for k, (a, b) in enumerate(SECTIONS):
        for ax in 'xy':
            tendons.append(f'<fixed name="s{k}{ax}">' + ''.join(f'<joint joint="j{ax}{i}" coef="1"/>' for i in range(a, b)) + '</fixed>')
            kp = [60, 40, 16, 12][k]
            lim = 0.55 * (b - a) if k < 2 else 1.15 * (b - a)
            acts.append(f'<position name="a_s{k}{ax}" tendon="s{k}{ax}" kp="{kp}" kv="{kp * 0.05:.2f}" ctrlrange="{-lim:.2f} {lim:.2f}" forcerange="-{kp * 1.2:.1f} {kp * 1.2:.1f}"/>')
    suck = '\n'.join(f'<adhesion name="suck{i}" body="link{i}" ctrlrange="0 1" gain="4"/>' for i in SUCKER_LINKS)
    return f'''<mujoco model="kitchen tentacle">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5"/>
  <visual><global offwidth="1080" offheight="1920"/><quality shadowsize="4096"/></visual>
  <default>
    <geom contype="1" conaffinity="1" friction="1.0 0.02 0.002" solref="0.004 1"/>
    <default class="tentacle"><geom type="capsule" contype="2" conaffinity="1" rgba="0.85 0.38 0.30 1" friction="1.0 0.02 0.002" condim="4"/></default>
    <default class="sucker"><geom type="sphere" contype="0" conaffinity="0" rgba="0.98 0.85 0.75 1" group="1"/></default>
    <default class="rail"><geom contype="0" conaffinity="0" rgba="0.62 0.64 0.68 1"/></default>
    <default class="hidden"><geom group="3" rgba="0.5 0.5 0.5 0.3"/></default>
  </default>
  <asset>
    <material name="steel" rgba="0.72 0.74 0.77 1" specular="0.8" shininess="0.8"/>
    <material name="glass" rgba="0.12 0.12 0.13 1" specular="0.9" shininess="0.9"/>
    <material name="wood" rgba="0.66 0.47 0.28 1"/>
    <material name="crock" rgba="0.90 0.88 0.82 1"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.3 -0.6 2.6" dir="-0.1 0.3 -1" diffuse="0.8 0.8 0.8" castshadow="true"/>
    <light name="fill" pos="-1 1 2.5" dir="0.4 -0.4 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <geom name="floor" type="plane" size="3 3 0.05" class="hidden"/>
    <geom name="counter" type="box" pos="{f(-0.10, -0.05, cz / 2)}" euler="0 0 0.785" size="{f(0.62, 0.62, cz / 2)}" class="hidden"/>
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
      <geom name="pot_base" type="cylinder" pos="0 0 0.004" size="{f(POT_R + POT_T, 0.004)}" material="steel"/>
      {ring('pot_w', POT_R, POT_H, 0, POT_T, 24, '0.72 0.74 0.77 1', 'material="steel"')}
      <geom name="pot_hl" type="capsule" fromto="{f(-POT_R - 0.01, 0, POT_H - 0.03, -POT_R - 0.045, 0, POT_H - 0.025)}" size="0.008" material="steel"/>
      <geom name="pot_hr" type="capsule" fromto="{f(POT_R + 0.01, 0, POT_H - 0.03, POT_R + 0.045, 0, POT_H - 0.025)}" size="0.008" material="steel"/>
      <geom name="soup" type="cylinder" pos="{f(0, 0, 0.06)}" size="{f(POT_R - 0.002, 0.0015)}" rgba="0.78 0.42 0.16 0.95" contype="0" conaffinity="0"/>
      <site name="pot_center" pos="{f(0, 0, POT_H)}" size="0.01"/>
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
    <!-- ceiling gantry -->
    <geom name="ceiling_l" type="box" pos="{f(0, -0.76, RAIL_Z + 0.02)}" size="0.95 0.025 0.02" class="rail"/>
    <geom name="ceiling_r" type="box" pos="{f(0, 0.76, RAIL_Z + 0.02)}" size="0.95 0.025 0.02" class="rail"/>
    <geom name="hanger1" type="cylinder" pos="{f(-0.8, -0.76, (RAIL_Z + CEIL) / 2 + 0.3)}" size="{f(0.012, (CEIL - RAIL_Z) / 2 + 0.3)}" class="rail"/>
    <geom name="hanger2" type="cylinder" pos="{f(0.8, -0.76, (RAIL_Z + CEIL) / 2 + 0.3)}" size="{f(0.012, (CEIL - RAIL_Z) / 2 + 0.3)}" class="rail"/>
    <geom name="hanger3" type="cylinder" pos="{f(-0.8, 0.76, (RAIL_Z + CEIL) / 2 + 0.3)}" size="{f(0.012, (CEIL - RAIL_Z) / 2 + 0.3)}" class="rail"/>
    <geom name="hanger4" type="cylinder" pos="{f(0.8, 0.76, (RAIL_Z + CEIL) / 2 + 0.3)}" size="{f(0.012, (CEIL - RAIL_Z) / 2 + 0.3)}" class="rail"/>
    <body name="bridge" pos="{f(0, 0, RAIL_Z)}">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.9 0.9" damping="40" armature="2"/>
      <geom type="box" size="0.035 0.80 0.025" class="rail" mass="4" rgba="0.25 0.27 0.3 1"/>
      <body name="carriage" pos="0 0 -0.05">
        <joint name="gy" type="slide" axis="0 1 0" range="-0.7 0.7" damping="30" armature="1"/>
        <geom type="box" size="0.07 0.07 0.03" class="rail" mass="2" rgba="0.92 0.55 0.15 1"/>
        <geom type="cylinder" pos="0 0 -0.035" size="0.03 0.012" class="rail" mass="0.2" rgba="0.2 0.2 0.22 1"/>
        <site name="spool" pos="0 0 -0.045" size="0.005"/>
        <body name="hub" pos="0 0 -0.09">
          <joint name="drop" type="slide" axis="0 0 -1" range="0 0.85" damping="25" armature="1"/>
          <joint name="twist" type="hinge" axis="0 0 1" range="-6.3 6.3" damping="0.6" armature="0.02"/>
          <geom type="cylinder" size="0.045 0.022" class="rail" mass="0.4" rgba="0.92 0.55 0.15 1"/>
          <site name="hub_top" pos="0 0 0.022" size="0.005"/>
          <body name="tentacle" pos="0 0 -0.024">
{tentacle()}
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="cable" width="0.004" rgba="0.1 0.1 0.1 1"><site site="spool"/><site site="hub_top"/></spatial>
    {chr(10).join(tendons)}
  </tendon>
  <contact>
    <exclude body1="hub" body2="link0"/>
  </contact>
  <actuator>
    <position name="a_gx" joint="gx" kp="3000" kv="300" ctrlrange="-0.9 0.9"/>
    <position name="a_gy" joint="gy" kp="2000" kv="200" ctrlrange="-0.7 0.7"/>
    <position name="a_drop" joint="drop" kp="2500" kv="250" ctrlrange="0 0.85"/>
    <position name="a_twist" joint="twist" kp="40" kv="4" ctrlrange="-6.3 6.3"/>
    {chr(10).join(acts)}
    {suck}
  </actuator>
  <equality>
    <weld name="grip_lid" body1="link15" body2="lid" active="false" solref="0.01 1"/>
    <weld name="grip_salt" body1="link15" body2="salt" active="false" solref="0.01 1"/>
    <weld name="grip_spoon" body1="link15" body2="spoon" active="false" solref="0.01 1"/>
  </equality>
  <sensor>
    <framepos name="tip_pos" objtype="site" objname="tip"/>
  </sensor>
</mujoco>'''


def write(path=os.path.join(ROOT, 'assets', 'scene.xml')):
    open(path, 'w').write(build())
    return path


if __name__ == '__main__':
    import mujoco
    p = write()
    m = mujoco.MjModel.from_xml_path(p)
    print(p, 'nq', m.nq, 'nv', m.nv, 'nu', m.nu, 'nbody', m.nbody)

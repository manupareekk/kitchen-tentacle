"""Blender Cycles render of a recorded hub run (tools/mj_export.py): brushed aluminium extrusion, rubber belts,
steel hub, silicone tentacles with translucent suckers, in the synthetic room.

    blender -b -P tools/blender_render.py -- poses.npz outdir [--frames 0:2673:1] [--scale 0.5] [--samples 48] [--gpu]
"""
import json, math, os, re, sys
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index('--') + 1:]
src, out = a[0], a[1]
opt = lambda k, v: type(v)(a[a.index(k) + 1]) if k in a else v
f0, f1, fs = (int(x) for x in opt('--frames', '0:-1:1').split(':'))
scale, samples = opt('--scale', 0.5), opt('--samples', 48)
D = dict(np.load(src, allow_pickle=False))  # decompress once, not per frame access; SHOTS = json.loads(str(D['shots']))
os.makedirs(out, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'; sc.cycles.samples = samples
if '--gpu' in a:
    pr = bpy.context.preferences.addons['cycles'].preferences
    for kind in ('CUDA', 'OPTIX', 'HIP', 'METAL', 'ONEAPI'):  # CUDA ships prebuilt kernels; OptiX compiles on first use
        try:
            pr.compute_device_type = kind; pr.get_devices(); break
        except TypeError: pass
    for dev in pr.devices: dev.use = dev.type != 'CPU'
    sc.cycles.device = 'GPU'; print('GPU', pr.compute_device_type, [d.name for d in pr.devices if d.use], flush=True)
sc.cycles.use_denoising = True; sc.cycles.max_bounces = 6
sc.render.resolution_x, sc.render.resolution_y = int(1080 * scale), int(1920 * scale)
sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.75, 0.82, 0.95, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.25


def mat(name, base, rough=0.5, metal=0.0, aniso=0.0, trans=0.0, sss=0.0, emit=0.0, ior=1.45, coat=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; p = m.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*base[:3], 1); p.inputs['Roughness'].default_value = rough
    p.inputs['Metallic'].default_value = metal; p.inputs['Anisotropic'].default_value = aniso
    p.inputs['Transmission Weight'].default_value = trans; p.inputs['IOR'].default_value = ior
    p.inputs['Subsurface Weight'].default_value = sss; p.inputs['Subsurface Radius'].default_value = (0.4, 0.15, 0.1)
    p.inputs['Subsurface Scale'].default_value = 0.01; p.inputs['Coat Weight'].default_value = coat
    if emit: p.inputs['Emission Color'].default_value = (*base[:3], 1); p.inputs['Emission Strength'].default_value = emit
    return m


srgb = lambda c: tuple(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c[:3])
M = {'alu': mat('brushed aluminium', (0.80, 0.80, 0.82), 0.28, 1.0, 0.6),
     'anod': mat('black anodised', (0.03, 0.03, 0.035), 0.35, 1.0, 0.4),
     'belt': mat('GT2 rubber belt', (0.02, 0.02, 0.02), 0.7),
     'steel': mat('steel', (0.75, 0.75, 0.76), 0.18, 1.0, 0.3),
     'stain': mat('stainless', (0.82, 0.82, 0.83), 0.22, 1.0, 0.2),
     'skin': mat('silicone skin', (0.86, 0.38, 0.18), 0.45, 0.0, sss=0.35, coat=0.15),
     'cup': mat('translucent sucker', (0.95, 0.78, 0.62), 0.25, 0.0, trans=0.7, sss=0.3, ior=1.41),
     'glass': mat('glass', (0.95, 0.97, 0.98), 0.03, 0.0, trans=1.0, ior=1.5),
     'ceramic': mat('black glass cooktop', (0.01, 0.01, 0.012), 0.08, 0.0, coat=1.0),
     'light': mat('downlight', (1.0, 0.95, 0.85), emit=30.0),
     'sky': mat('window', (0.85, 0.92, 1.0), emit=2.5)}
M.update({'quartz': mat('quartz', (0.80, 0.79, 0.76), 0.25, coat=0.3), 'wood': mat('oak', (0.42, 0.25, 0.12), 0.5),
          'floor': mat('oak floor', (0.30, 0.19, 0.11), 0.4, coat=0.2), 'chain': mat('rubber', (0.02, 0.02, 0.02), 0.8)})
BY_GEOM = [(r'^[abc]_lg', None), (r'^<[abc]_link', 'cup'), (r'^(jar|salt)$', 'glass')]
BY_MAT = {'alu': 'alu', 'servo': 'anod', 'belt': 'belt', 'steel': 'stain', 'drum': 'steel', 'glass': 'ceramic',
          'lamp': 'light', 'window': 'sky', 'quartz': 'quartz', 'wood': 'wood', 'floor': 'floor', 'chain': 'chain'}
SATIN = {'cabinet': 0.45, 'cabinet_door': 0.4, 'wall': 0.85, 'ceiling': 0.9, 'crock': 0.3}
own = {}


def pick(n, body, rgba, mname):
    key = n or f'<{body}>'
    for pat, k in BY_GEOM:
        if re.search(pat, key):
            if k: return M[k]
            c = tuple(np.round(rgba[:3], 2))  # each arm keeps its own silicone tint
            if c not in own: own[c] = mat(f'silicone {c}', srgb(c), 0.45, sss=0.35, coat=0.15)
            return own[c]
    if mname in BY_MAT: return M[BY_MAT[mname]]
    c = (tuple(np.round(rgba[:3], 2)), mname)
    if c not in own: own[c] = mat(f'paint {mname} {c[0]}', srgb(c[0]), SATIN.get(mname, 0.55), coat=0.05)
    return own[c]


def capsule(r, h):
    bm = bmesh.new(); seg, ring = 24, 8
    verts = []
    for k in range(-ring, ring + 1):
        ph = k / ring * math.pi / 2; z = r * math.sin(ph) + (h if k > 0 else -h if k < 0 else 0); rr = r * math.cos(ph)
        rows = [(rr * math.cos(t), rr * math.sin(t), z) for t in (2 * math.pi * j / seg for j in range(seg))]
        verts.append([bm.verts.new(v) for v in rows])
        if k == 0: verts.append([bm.verts.new((v[0], v[1], -v[2] + h)) for v in rows]); verts[-2] = [bm.verts.new((v[0], v[1], -h)) for v in rows]
    for A, B in zip(verts, verts[1:]):
        for j in range(seg): bm.faces.new((A[j], A[(j + 1) % seg], B[(j + 1) % seg], B[j]))
    me = bpy.data.meshes.new('cap'); bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    return me


def prim(t, s):
    bm = bmesh.new()
    if t == 2: bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=s[0])
    elif t == 4: bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=1); bmesh.ops.scale(bm, vec=s[:3], verts=bm.verts)
    elif t == 5: bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=s[0], radius2=s[0], depth=2 * s[1])
    elif t == 6: bmesh.ops.create_cube(bm, size=2); bmesh.ops.scale(bm, vec=s[:3], verts=bm.verts)
    else: bm.free(); return capsule(s[0], s[1])
    me = bpy.data.meshes.new('g'); bm.to_mesh(me); bm.free()
    if t in (2, 4, 5):
        for p in me.polygons: p.use_smooth = True
    return me


objs = []
for i, (t, s, rgba, n, b, mn) in enumerate(zip(D['type'], D['size'], D['rgba'], D['name'], D['body'], D['matname'])):
    o = bpy.data.objects.new(f'{i}_{n or b}', prim(int(t), s)); sc.collection.objects.link(o)
    o.data.materials.append(pick(str(n), str(b), rgba, str(mn)))
    if t == 6 and min(s[:3]) > 0.004:
        bv = o.modifiers.new('bevel', 'BEVEL'); bv.width = min(0.004, 0.4 * min(s[:3])); bv.segments = 2
    objs.append(o)
for i, (n, o) in enumerate(zip(D['name'], objs)):
    if str(n).startswith('downlight'):
        L = bpy.data.lights.new(f'L{i}', 'AREA'); L.energy = 60; L.size = 0.12; L.color = (1, 0.93, 0.82)
        lo = bpy.data.objects.new(f'L{i}', L); sc.collection.objects.link(lo); lo.location = Vector(D['pos'][0][i]) - Vector((0, 0, 0.03))
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sc.collection.objects.link(sun)
sun.data.energy = 2.5; sun.data.angle = 0.1; sun.rotation_euler = (math.radians(55), 0, math.radians(-30))
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.sensor_fit = 'VERTICAL'

n = len(D['pos']); f1 = n if f1 < 0 else min(f1, n)
for f in range(f0, f1, fs):
    for o, p, R in zip(objs, D['pos'][f], D['mat'][f]):
        r = R.reshape(3, 3); o.matrix_world = Matrix(((*r[0], p[0]), (*r[1], p[1]), (*r[2], p[2]), (0, 0, 0, 1)))
    P, T, fov = SHOTS[str(D['shot'][f])]
    d = Vector(T) - Vector(P); cam.location = P; cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    cam.data.angle = math.radians(fov)
    sc.render.filepath = os.path.join(out, f'f{f:05d}.png'); bpy.ops.render.render(write_still=True)
    print('rendered', f, flush=True)

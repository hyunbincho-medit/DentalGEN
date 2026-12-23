"""Batch RGB-D renderer (Blender 3.6, headless). One Blender process renders many scenes.

Same conventions as blender_script.py: camera distance 1.2, lens 35 / sensor 32, planar depth mapped from [0.3, 2.1] to
[0, 1], elevation 90 deg occlusal view, six surrounding views at 40 deg (mirrored for upper teeth), uniform light.
Difference: image-up is fixed (buccal in occlusal views, occlusal in surrounding views) instead of rolling with azimuth.
Usage: blender -b --factory-startup -P render/render_rgbd.py -- --scenes data/scene --out data/render [--shard 0/1]
"""
import argparse, json, math, os, sys, time
import bpy
import numpy as np
from mathutils import Matrix, Vector

ap = argparse.ArgumentParser()
ap.add_argument('--scenes', required=True); ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--shard', default='0/1'); ap.add_argument('--samples', type=int, default=16); ap.add_argument('--device', default='CUDA')
a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])

for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene; r = sc.render; r.engine = 'CYCLES'
pr = bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type = a.device; pr.get_devices()
for d in pr.devices: d.use = d.type == a.device
assert any(d.use for d in pr.devices), 'no GPU render device'
cy = sc.cycles; cy.device = 'GPU'; cy.samples = a.samples; cy.diffuse_bounces = 1; cy.glossy_bounces = 1; cy.transmission_bounces = 3
cy.transparent_max_bounces = 3; cy.filter_width = 0.01; cy.use_denoising = False; cy.seed = 0
r.use_persistent_data = True; r.film_transparent = True; r.resolution_percentage = 100
r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGB'
cam_d = bpy.data.cameras.new('Camera'); cam_d.lens = 35; cam_d.sensor_width = 32
cam = bpy.data.objects.new('Camera', cam_d); sc.collection.objects.link(cam); sc.camera = cam
sc.world = sc.world or bpy.data.worlds.new('World'); sc.world.use_nodes = True
bg = sc.world.node_tree.nodes['Background']; bg.inputs['Color'].default_value = (1, 1, .8, 1); bg.inputs['Strength'].default_value = 1
bpy.context.view_layer.use_pass_z = True; sc.use_nodes = True; T = sc.node_tree
mr = T.nodes.new('CompositorNodeMapRange'); fo = T.nodes.new('CompositorNodeOutputFile'); fo.base_path = ''
fo.format.file_format = 'OPEN_EXR'; fo.format.color_depth = '32'
for i, v in enumerate((0.3, 2.1, 0, 1), 1): mr.inputs[i].default_value = v
mr.use_clamp = True; T.links.new(T.nodes['Render Layers'].outputs['Depth'], mr.inputs[0]); T.links.new(mr.outputs[0], fo.inputs[0])
# Colour: emission shaded by the angle to the occlusal direction. The paper renders textured teeth under uniform light;
# our scans carry no texture, so that would be flat grey. This shading shows cusps and fissures, is view-independent
# (required for warping between views) and symmetric under left-right mirroring.
mat = bpy.data.materials.new('tooth'); mat.use_nodes = True; N = mat.node_tree; N.nodes.clear()
geo = N.nodes.new('ShaderNodeNewGeometry'); dot = N.nodes.new('ShaderNodeVectorMath'); dot.operation = 'DOT_PRODUCT'
ramp = N.nodes.new('ShaderNodeMapRange'); ramp.inputs['From Min'].default_value = -1; ramp.inputs['To Min'].default_value = .15
pw = N.nodes.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 3.0
mix = N.nodes.new('ShaderNodeVectorMath'); mix.operation = 'SCALE'; mix.inputs[0].default_value = (1., .95, .84)
em = N.nodes.new('ShaderNodeEmission'); mo = N.nodes.new('ShaderNodeOutputMaterial'); K_ = N.links.new
K_(geo.outputs['Normal'], dot.inputs[0]); K_(dot.outputs['Value'], ramp.inputs['Value']); K_(ramp.outputs['Result'], pw.inputs[0])
K_(pw.outputs[0], mix.inputs['Scale']); K_(mix.outputs[0], em.inputs['Color']); K_(em.outputs[0], mo.inputs['Surface'])
sc.view_settings.view_transform = 'Standard'


def look(pos, upv):
    """Look at the origin from 1.2*pos with image-up closest to upv. Returns the OpenCV world-to-camera 3x4."""
    p = np.array(pos) * 1.2; z = p / np.linalg.norm(p); x = np.cross(upv, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    M = np.eye(4); M[:3, :3] = np.stack([x, y, z], 1); M[:3, 3] = p; cam.matrix_world = Matrix(M.tolist())
    bpy.context.view_layer.update(); R = M[:3, :3].T; F = np.diag([1., -1., -1.])
    return np.concatenate([F @ R, (F @ (-R @ p))[:, None]], 1)


def pos(az, el): return (math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el))


def shot(stem, res):
    r.resolution_x = r.resolution_y = res; r.filepath = stem + '_rgb.png'; fo.file_slots[0].path = stem + '_depth_'
    bpy.ops.render.render(write_still=True)


S = sorted(d for d in os.listdir(a.scenes) if os.path.exists(f'{a.scenes}/{d}/meta.json')); S = S[:a.limit] if a.limit else S
k, n = map(int, a.shard.split('/')); S = S[k::n]; t0 = time.time(); H = math.pi / 2
for i, s in enumerate(S):
    out = f'{a.out}/{s}'
    if os.path.exists(out + '/cam.json'): continue
    os.makedirs(out, exist_ok=True); fdi = json.load(open(f'{a.scenes}/{s}/meta.json'))['fdi']; up = 1 if fdi // 10 in (3, 4) else -1
    occ, sur = pos(H, up * H), [pos(j / 6 * 2 * math.pi, up * 2 * math.pi / 9) for j in range(6)]; E = {}
    for name in ('crown', 'adjacent_margin', 'opposite', 'adjacent', 'margin'):
        bpy.ops.import_mesh.ply(filepath=f'{a.scenes}/{s}/{name}.ply'); o = bpy.context.selected_objects[0]
        o.data.materials.clear(); o.data.materials.append(mat); dot.inputs[1].default_value = (0, -up if name == 'opposite' else up, 0); o.data.polygons.foreach_set('use_smooth', [True] * len(o.data.polygons))
        if name in ('crown', 'adjacent_margin'): E['0'] = look(occ, (0, 0, 1)).tolist(); shot(f'{out}/{name}_0', 512)
        if name == 'opposite': look(tuple(-x for x in occ), (0, 0, 1)); shot(f'{out}/{name}_0', 512)
        if name in ('crown', 'adjacent', 'margin'):
            for j, p in enumerate(sur, 1): E[str(j)] = look(p, (0, up, 0)).tolist(); shot(f'{out}/{name}_{j}', 128)
        me = o.data; bpy.data.objects.remove(o, do_unlink=True); bpy.data.meshes.remove(me)
    json.dump(dict(E=E, f_over_w=35 / 32, near=.3, far=2.1), open(out + '/cam.json', 'w'))
    print(f'[{i+1}/{len(S)}] {s} {(time.time()-t0)/(i+1):.1f}s/case', flush=True)

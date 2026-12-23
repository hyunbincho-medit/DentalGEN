"""Blender script to render images of 3D models.

This script is used to render images of 3D models. It takes in a list of paths
to .glb files and renders images of each model. The images are from rotating the
object around the origin. The images are saved to the output directory.

Example usage:
    blender -b -P blender_script.py -- \
        --object_path my_object.glb \
        --output_dir ./views \
        --engine CYCLES \
        --scale 0.8 \
        --num_images 12 \
        --camera_dist 1.5

Here, input_model_paths.json is a json file containing a list of paths to .glb.
"""

# /Applications/Blender.app/Contents/MacOS/Blender -b -P blender_debug.py -- --object_path /Users/jamin/Documents/Datasets/Crown_Design/train_data_ply/patient_1/36/36_opposite.ply --six_teeth_path /Users/jamin/Documents/Datasets/Crown_Design/train_data_ply/patient_1/36/36_six_teeth.ply  --output_dir ./views/patient_1/36/36_opposite --engine CYCLES --scale 0.8 --device METAL

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.request
import uuid
from typing import Tuple
from mathutils import Vector, Matrix
import numpy as np

import bpy
from mathutils import Vector
import pickle

def read_pickle(pkl_path):
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)

def save_pickle(data, pkl_path):
    # os.system('mkdir -p {}'.format(os.path.dirname(pkl_path)))
    with open(pkl_path, 'wb') as f:
        pickle.dump(data, f)


def prepare_depth_outputs():
    tree = bpy.context.scene.node_tree
    links = tree.links
    render_node = tree.nodes['Render Layers']
    depth_out_node = tree.nodes.new(type="CompositorNodeOutputFile")
    depth_map_node = tree.nodes.new(type="CompositorNodeMapRange")
    depth_out_node.base_path = ''
    depth_out_node.format.file_format = 'OPEN_EXR'
    depth_out_node.format.color_depth = '32'

    # the object is inside the unit cube (length=1,center=0)
    # the camera is located on an unit sphere with radius of 1.5 and looking at the origin
    # so the max depth is 1.5+sqrt(3)/2 = 2.3660
    # so the min depth is 1.5-sqrt(3)/2 = 0.6339
    # valid depth value would be [0.63,2.37]
    # if the depth value in [0.6,0.63] [2.37,2.4], then the depth value is invalid.

    depth_map_node.inputs[1].default_value = 0.3
    depth_map_node.inputs[2].default_value = 2.1     # distance = 1.2
    depth_map_node.inputs[3].default_value = 0
    depth_map_node.inputs[4].default_value = 1
    depth_map_node.use_clamp = True
    links.new(render_node.outputs[2],depth_map_node.inputs[0])
    links.new(depth_map_node.outputs[0], depth_out_node.inputs[0])
    return depth_out_node


parser = argparse.ArgumentParser()
parser.add_argument(
    "--object_path",
    type=str,
    required=True,
    help="Path to the object file",
)
parser.add_argument("--six_teeth_path", type=str, required=True, help="Path to the six teeth file path")
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--engine", type=str, default="CYCLES", choices=["CYCLES", "BLENDER_EEVEE"])
parser.add_argument("--camera_type", type=str, default='fix')
parser.add_argument("--scale", type=float, default=0.8)
parser.add_argument("--begin_elevation", type=float, default=10)
parser.add_argument("--gen_meta_info", action='store_true', default=True, dest='gen_meta_info')
parser.add_argument("--device", type=str, default='CUDA')
parser.add_argument("--subsurface", type=float, default=0.3)

argv = sys.argv[sys.argv.index("--") + 1 :]
args = parser.parse_args(argv)

print('===================', args.engine, '===================')

context = bpy.context
scene = context.scene
render = scene.render

cam = scene.objects["Camera"]
cam.location = (0, 1.2, 0)
cam.data.lens = 35
cam.data.sensor_width = 32

cam_constraint = cam.constraints.new(type="TRACK_TO")
cam_constraint.track_axis = "TRACK_NEGATIVE_Z"
cam_constraint.up_axis = "UP_Y"

render.engine = args.engine
render.image_settings.file_format = "PNG"
# render.image_settings.color_mode = "RGBA"
render.image_settings.color_mode = "RGB"
render.resolution_x = 512   # 256
render.resolution_y = 512
render.resolution_percentage = 100

scene.cycles.device = "GPU"
scene.cycles.samples = 128
scene.cycles.diffuse_bounces = 1
scene.cycles.glossy_bounces = 1
scene.cycles.transparent_max_bounces = 3
scene.cycles.transmission_bounces = 3
scene.cycles.filter_width = 0.01
scene.cycles.use_denoising = True
scene.render.film_transparent = True

bpy.context.preferences.addons["cycles"].preferences.get_devices()
# Set the device_type
bpy.context.preferences.addons["cycles"].preferences.compute_device_type = args.device # or "OPENCL"
bpy.context.scene.cycles.tile_size = 8192

if 'View Layer' in bpy.context.scene.view_layers:
    bpy.context.scene.view_layers['View Layer'].use_pass_z = True
    bpy.context.scene.view_layers['View Layer'].use_pass_object_index = True
else:
    bpy.context.scene.view_layers['ViewLayer'].use_pass_z = True
    bpy.context.scene.view_layers['ViewLayer'].use_pass_object_index = True
bpy.context.scene.use_nodes = True
depth_out_node = prepare_depth_outputs()

def sample_sphere(num_samples, begin_elevation = 0):
    """ sample angles from the sphere
    reference: https://zhuanlan.zhihu.com/p/25988652?group_id=828963677192491008
    """
    ratio = (begin_elevation + 90) / 180
    num_points = int(num_samples // (1 - ratio))
    phi = (np.sqrt(5) - 1.0) / 2.
    azimuths = []
    elevations = []
    for n in range(num_points - num_samples, num_points):
        z = 2. * n / num_points - 1.
        azimuths.append(2 * np.pi * n * phi % (2 * np.pi))
        elevations.append(np.arcsin(z))
    return np.array(azimuths), np.array(elevations)

def az_el_to_points(azimuths, elevations):
    x = np.cos(azimuths)*np.cos(elevations)
    y = np.sin(azimuths)*np.cos(elevations)
    z = np.sin(elevations)
    return np.stack([x,y,z],-1) #

# for teeth data
def az_el_to_xyz(azimuth, elevation):
    x = np.cos(azimuth)*np.cos(elevation)
    y = np.sin(elevation)
    z = np.sin(azimuth)*np.cos(elevation)
    return [x,y,z]

def set_camera_location(cam_pt):
    # from https://blender.stackexchange.com/questions/18530/
    x, y, z = cam_pt # sample_spherical(radius_min=1.5, radius_max=2.2, maxz=2.2, minz=-2.2)
    camera = bpy.data.objects["Camera"]
    camera.location = x, y, z

    # direction = - camera.location
    # rot_quat = direction.to_track_quat('-Z', 'Y')
    # camera.rotation_euler = rot_quat.to_euler()
    return camera

def get_calibration_matrix_K_from_blender(camera):
    f_in_mm = camera.data.lens
    scene = bpy.context.scene
    resolution_x_in_px = scene.render.resolution_x
    resolution_y_in_px = scene.render.resolution_y
    scale = scene.render.resolution_percentage / 100
    sensor_width_in_mm = camera.data.sensor_width
    sensor_height_in_mm = camera.data.sensor_height
    pixel_aspect_ratio = scene.render.pixel_aspect_x / scene.render.pixel_aspect_y

    if camera.data.sensor_fit == 'VERTICAL':
        # the sensor height is fixed (sensor fit is horizontal),
        # the sensor width is effectively changed with the pixel aspect ratio
        s_u = resolution_x_in_px * scale / sensor_width_in_mm / pixel_aspect_ratio
        s_v = resolution_y_in_px * scale / sensor_height_in_mm
    else:  # 'HORIZONTAL' and 'AUTO'
        # the sensor width is fixed (sensor fit is horizontal),
        # the sensor height is effectively changed with the pixel aspect ratio
        s_u = resolution_x_in_px * scale / sensor_width_in_mm
        s_v = resolution_y_in_px * scale * pixel_aspect_ratio / sensor_height_in_mm

    # Parameters of intrinsic calibration matrix K
    alpha_u = f_in_mm * s_u
    alpha_v = f_in_mm * s_u
    u_0 = resolution_x_in_px * scale / 2
    v_0 = resolution_y_in_px * scale / 2
    skew = 0  # only use rectangular pixels

    K = np.asarray(((alpha_u, skew, u_0),
                    (0, alpha_v, v_0),
                    (0, 0, 1)),np.float32)
    return K


def reset_scene() -> None:
    """Resets the scene to a clean state."""
    # delete everything that isn't part of a camera or a light
    for obj in bpy.data.objects:
        if obj.type not in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    # delete all the materials
    for material in bpy.data.materials:
        bpy.data.materials.remove(material, do_unlink=True)
    # delete all the textures
    for texture in bpy.data.textures:
        bpy.data.textures.remove(texture, do_unlink=True)
    # delete all the images
    for image in bpy.data.images:
        bpy.data.images.remove(image, do_unlink=True)


# load the glb model
def load_object(object_path: str) -> None:
    """Loads a glb model into the scene."""
    if object_path.endswith(".glb"):
        bpy.ops.import_scene.gltf(filepath=object_path, merge_vertices=True)
    elif object_path.endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=object_path)
    elif object_path.endswith(".ply"):
        bpy.ops.import_mesh.ply(filepath=object_path)
    elif object_path.endswith(".stl"):
        bpy.ops.import_mesh.stl(filepath=object_path)
    elif object_path.endswith(".off"):
        bpy.ops.import_mesh.off(filepath=object_path)
    else:
        raise ValueError(f"Unsupported file type: {object_path}")


def scene_bbox(single_obj=None, ignore_matrix=False):
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    for obj in scene_meshes() if single_obj is None else [single_obj]:
        found = True
        for coord in obj.bound_box:
            coord = Vector(coord)
            if not ignore_matrix:
                coord = obj.matrix_world @ coord
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no objects in scene to compute bounding box for")
    return Vector(bbox_min), Vector(bbox_max)


def scene_root_objects():
    for obj in bpy.context.scene.objects.values():
        if not obj.parent:
            yield obj


def scene_meshes():
    for obj in bpy.context.scene.objects.values():
        if isinstance(obj.data, (bpy.types.Mesh)):
            yield obj

# function from https://github.com/panmari/stanford-shapenet-renderer/blob/master/render_blender.py
def get_3x4_RT_matrix_from_blender(cam):
    bpy.context.view_layer.update()
    location, rotation = cam.matrix_world.decompose()[0:2]
    R = np.asarray(rotation.to_matrix())
    t = np.asarray(location)

    cam_rec = np.asarray([[1, 0, 0], [0, -1, 0], [0, 0, -1]], np.float32)
    R = R.T
    t = -R @ t
    R_world2cv = cam_rec @ R
    t_world2cv = cam_rec @ t

    RT = np.concatenate([R_world2cv,t_world2cv[:,None]],1)
    return RT

def normalize_scene():
    bbox_min, bbox_max = scene_bbox()
    scale = 1 / max(bbox_max - bbox_min)
    for obj in scene_root_objects():
        obj.scale = obj.scale * scale
    # Apply scale to matrix_world.
    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    for obj in scene_root_objects():
        obj.matrix_world.translation += offset
    bpy.ops.object.select_all(action="DESELECT")


def add_shader_on_ply_object(obj, subsurface):
    bpy.ops.material.new()
    material = list(bpy.data.materials)[0]

    material.use_nodes = True
    material.node_tree.links.clear()

    mat_out = material.node_tree.nodes['Material Output']
    BSDF_node = material.node_tree.nodes['Principled BSDF']

    vert_color_node = material.node_tree.nodes.new(type="ShaderNodeVertexColor")
    vert_color_node.layer_name = "Col"
    material.node_tree.links.new(vert_color_node.outputs["Color"], BSDF_node.inputs["Base Color"])
    material.node_tree.links.new(BSDF_node.outputs['BSDF'], mat_out.inputs['Surface'])
    # tune the color using subsurface scattering
    # BSDF_node.inputs["Subsurface"].default_value = subsurface     # 0.45  modify

    BSDF_node.inputs["Subsurface"].default_value = 0.3  # modify
    BSDF_node.inputs["Subsurface Color"].default_value = (0.8, 0.8, 0.5, 1)

    # # BSDF_node.inputs["Roughness"].default_value = 0.2
    # BSDF_node.inputs["Specular"].default_value = 0

    obj.data.materials.append(material)
    return material


def get_camera_prams(tooth_id, data_type):
    camera_seq = []
    azimuth_list = []
    elevation_list = []
    upper_ids = list(range(11, 19)) + list(range(21, 29))
    lower_ids = list(range(31, 39)) + list(range(41, 49))

    # set camera above lower teeth
    if tooth_id in lower_ids:
        if data_type == "opposite":
            start_azimuth = np.pi / 2
            start_elevation = -np.pi / 2
            start_xyz = az_el_to_xyz(start_azimuth, start_elevation)
            camera_seq.append(start_xyz)
            azimuth_list.append(start_azimuth)
            elevation_list.append(start_elevation)
        else:
            start_azimuth = np.pi / 2
            start_elevation = np.pi / 2
            start_xyz = az_el_to_xyz(start_azimuth, start_elevation)
            camera_seq.append(start_xyz)
            azimuth_list.append(start_azimuth)
            elevation_list.append(start_elevation)

            # if render in surrounding views
            azimuths = (np.arange(6) / 6 * np.pi * 2).astype(np.float32)  # 6 azimuths
            # elevations = np.asarray(
            #     [np.pi / 2 - np.pi / 9, np.pi / 2 - 2 * np.pi / 9, np.pi / 2 - 3 * np.pi / 9])  # 3 elevations
            elevations = np.asarray([2 * np.pi / 9]).astype(np.float32)
            # angle between +x in xz plane
            for elevation in elevations:
                for azimuth in azimuths:
                    azimuth_list.append(azimuth)
                    elevation_list.append(elevation)
                    cam_xyz = az_el_to_xyz(azimuth, elevation)
                    camera_seq.append(cam_xyz)
    # set camera below upper teeth
    elif tooth_id in upper_ids:
        if data_type == "opposite":
            start_azimuth = np.pi / 2
            start_elevation = np.pi / 2
            start_xyz = az_el_to_xyz(start_azimuth, start_elevation)
            camera_seq.append(start_xyz)
            azimuth_list.append(start_azimuth)
            elevation_list.append(start_elevation)
        else:
            start_azimuth = np.pi / 2
            start_elevation = -np.pi / 2
            start_xyz = az_el_to_xyz(start_azimuth, start_elevation)
            camera_seq.append(start_xyz)
            azimuth_list.append(start_azimuth)
            elevation_list.append(start_elevation)

            # if render in surrounding views
            # if data_type != "row":
            azimuths = (np.arange(6) / 6 * np.pi * 2).astype(np.float32)  # 6 azimuths
            # elevations = np.asarray(
            #     [-np.pi / 2 + np.pi / 9, -np.pi / 2 + 2 * np.pi / 9, -np.pi / 2 + 3 * np.pi / 9]).astype(
            #     np.float32)  # 3 elevations
            elevations = np.asarray([-2 * np.pi / 9]).astype(np.float32)
            # angle between +x in xz plane
            for elevation in elevations:
                for azimuth in azimuths:
                    azimuth_list.append(azimuth)
                    elevation_list.append(elevation)
                    cam_xyz = az_el_to_xyz(azimuth, elevation)
                    camera_seq.append(cam_xyz)
    return camera_seq, azimuth_list, elevation_list


def save_images(object_file: str, whole_file: str, subsurface: float) -> None:
    object_name = os.path.basename(object_file).split(".")[0]
    tooth_id = int(object_name.split("_")[0])
    data_type = os.path.basename(args.output_dir).split(".")[0].split("_")[-1]
    six_teeth_name = os.path.basename(whole_file).split(".")[0]

    camera_seq, azimuth_list, elevation_list = get_camera_prams(tooth_id, data_type)
    num_images = len(camera_seq)

    skip=True
    for i in range(num_images):
        render_path = os.path.join(args.output_dir, f"{i:03d}-rgb.png")
        if not os.path.exists(render_path):
            skip=False
            break
    if skip: return

    """Saves rendered images of the object in the scene."""
    os.makedirs(args.output_dir, exist_ok=True)

    reset_scene()

    # load the object
    load_object(whole_file)
    load_object(object_file)

    # if mesh
    mesh_object = bpy.data.objects[object_name]
    material = add_shader_on_ply_object(mesh_object, subsurface)

    normalize_scene()

    if data_type == "margin":
        bpy.data.objects[object_name].select_set(True)
        bpy.context.view_layer.objects.active = bpy.data.objects[object_name]
        bpy.ops.object.convert(target='CURVE')
        bpy.context.object.data.resolution_u = 64
        bpy.context.object.data.render_resolution_u = 64
        bpy.context.object.data.bevel_resolution = 32
        bpy.context.object.data.bevel_depth = 0.15

    # remove the whole teeth file
    bpy.data.objects.remove(bpy.data.objects[six_teeth_name], do_unlink=True)


    # create an empty object to track
    empty = bpy.data.objects.new("Empty", None)
    scene.collection.objects.link(empty)
    cam_constraint.target = empty

    world_tree = bpy.context.scene.world.node_tree
    back_node = world_tree.nodes['Background']
    # env_light = 0.8  # modify
    # back_node.inputs['Color'].default_value = Vector([env_light, env_light, 0.6, 1.0])

    env_light = 1.0
    back_node.inputs['Color'].default_value = Vector([env_light, env_light, 0.8, 1.0])

    back_node.inputs['Strength'].default_value = 1

    distances = np.asarray([1.2 for k in range(num_images)])    # modify
    camera_seq = camera_seq * distances[:, None]

    # tune the light
    lamp = bpy.data.objects["Light"]
    bpy.data.objects.remove(lamp, do_unlink=True)
    # lamp.location = (0, 1, 0)
    # lamp.data.energy = 1.0

    cam_poses = []
    for i in range(num_images):

        # set camera
        camera = set_camera_location(camera_seq[i])

        if args.gen_meta_info:
            # save camera RT matrix
            RT = get_3x4_RT_matrix_from_blender(camera)
            cam_poses.append(RT)

        # render the image
        render_path = os.path.join(args.output_dir, f"{i:03d}-rgb.png")
        if os.path.exists(render_path): continue
        scene.render.filepath = render_path
        depth_out_node.file_slots[0].path = os.path.join(args.output_dir, f"{i:03d}") + '-depth'
        bpy.ops.render.render(write_still=True)


    if args.gen_meta_info:
        K = get_calibration_matrix_K_from_blender(camera)
        cam_poses = np.stack(cam_poses, 0)
        save_pickle([K, azimuth_list, elevation_list, distances, cam_poses], f'{args.output_dir}/meta-{args.camera_type}-{num_images}.pkl')


def download_object(object_url: str) -> str:
    """Download the object and return the path."""
    # uid = uuid.uuid4()
    uid = object_url.split("/")[-1].split(".")[0]
    tmp_local_path = os.path.join("tmp-objects", f"{uid}.glb" + ".tmp")
    local_path = os.path.join("tmp-objects", f"{uid}.glb")
    # wget the file and put it in local_path
    os.makedirs(os.path.dirname(tmp_local_path), exist_ok=True)
    urllib.request.urlretrieve(object_url, tmp_local_path)
    os.rename(tmp_local_path, local_path)
    # get the absolute path
    local_path = os.path.abspath(local_path)
    return local_path


if __name__ == "__main__":
    try:
        start_i = time.time()
        if args.object_path.startswith("http"):
            local_path = download_object(args.object_path)
        else:
            local_path = args.object_path
            whole_path = args.six_teeth_path
            subsurface = args.subsurface
        save_images(local_path, whole_path, subsurface)
        end_i = time.time()
        print("Finished", local_path, "in", end_i - start_i, "seconds")
        # delete the object if it was downloaded
        if args.object_path.startswith("http"):
            os.remove(local_path)
    except Exception as e:
        print("Failed to render", args.object_path)
        print(e)

import os
import numpy as np
import glob
from PIL import Image
from scipy import stats
import OpenEXR
import Imath
from tqdm import tqdm
import subprocess
import random
from multiprocessing.pool import ThreadPool


# configs
# Windows:
blender_path = r'C:/Program Files/Blender Foundation/Blender 3.6/blender.exe'
# Linux:
# blender_path = "/home/user/Downloads/blender-3.6.0-linux-x64/blender"
blender_script = "blender_script.py"
engine = "CYCLES"
scale = 1
has_color = False

ply_data_dir = "D:/datasets/DentalGen/all_orient_crown_design_3D"
render_image_dir = "D:/datasets/DentalGen/all_render_imgs"

data_types = ["crown", "adjacent", "opposite", "margin", "row"]
file_type = ".ply"


def exr_to_png(exr_path):
    depth_path = exr_path.replace('0001.exr', '.png')
    exr_image = OpenEXR.InputFile(exr_path)
    dw = exr_image.header()['dataWindow']
    (width, height) = (dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1)

    def read_exr(s, width, height):
        mat = np.fromstring(s, dtype=np.float32)
        mat = mat.reshape(height, width)
        return mat

    dmap, _, _ = [read_exr(s, width, height) for s in exr_image.channels('BGR', Imath.PixelType(Imath.PixelType.FLOAT))]
    # dmap_min = dmap.min()
    # dmap_max = dmap[dmap != 1].max()
    dmap = np.clip(np.asarray(dmap, np.float64), a_max=1.0, a_min=0.0) * 65535
    dmap = Image.fromarray(dmap.astype(np.uint16))

    dmap.save(depth_path)
    exr_image.close()
    os.remove(exr_path)
    # return dmap_min, dmap_max


def az_el_to_xyz(azimuth, elevation):
    x = np.cos(azimuth)*np.cos(elevation)
    y = np.sin(elevation)
    z = np.sin(azimuth)*np.cos(elevation)
    return [x,y,z]


def tooth_render(tooth_dir):
    tooth_id = tooth_dir.split("\\")[-1]  # windows
    patient_id = tooth_dir.split("\\")[-2]
    # subsurface = random.uniform(0.3, 0.4)
    subsurface = 0.25
    # print("subsurface", subsurface)
    for data_type in data_types:
        if data_type != "margin":
            object_name = tooth_id + "_" + data_type
            object_path = os.path.join(tooth_dir, object_name + file_type)
            output_dir = os.path.join(render_image_dir, patient_id, tooth_id, object_name)
        else:
            object_path = os.path.join(tooth_dir, tooth_id + "_crown" + file_type)
            output_dir = os.path.join(render_image_dir, patient_id, tooth_id, tooth_id + "_margin")

        six_teeth_path = os.path.join(tooth_dir, tooth_id + "_six_teeth" + file_type)

        cmd = ('"{}" -b -P {} -- --object_path "{}" --six_teeth_path "{}" --output_dir "{}" --engine {} --scale {} '
               '--subsurface {}'.format(blender_path, blender_script, object_path, six_teeth_path, output_dir,
                                        engine, scale, subsurface))

        subprocess.run(cmd)

        depth_paths = glob.glob(os.path.join(output_dir, '*.exr'))
        for depth_path in sorted(depth_paths):
            exr_to_png(depth_path)


pool_size=8

patient_dirs = sorted(glob.glob(os.path.join(ply_data_dir, "*")))
for patient_id, patient_dir in enumerate(tqdm(patient_dirs)):
    tooth_dirs = sorted(glob.glob(os.path.join(patient_dir, "*")))
    pool = ThreadPool(pool_size)
    pool.map(tooth_render, tooth_dirs)
    pool.close()
    pool.join()

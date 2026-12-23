import os
import open3d as o3d
import numpy as np
import torch
from tqdm import tqdm

import diffusers
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel, DPMSolverMultistepScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel, compute_snr
from ConLDM3DPipeline import ConLDM3DPipeline
from PIL import Image
import cv2
import glob
import copy
import pickle
from rembg import remove
import torch.nn.functional as F
import shutil


def read_pickle(pkl_path):
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)


def pil_to_tensor(image, unsqueeze=True):
    image = np.asarray(image, np.float32)
    if len(image.shape) == 2:
        image = image / (2 ** 16 - 1)
        image = torch.from_numpy(image)[None, ...]
    elif len(image.shape) == 3 and image.shape[2] == 3:
        image = image / 255
        image = image.transpose(2, 0, 1)
        image = torch.from_numpy(image)
    if unsqueeze:
        image = image.unsqueeze(0)
    return image.float()


checkpoint_name = "checkpoint-best"
occlusal_unet = UNet2DConditionModel.from_pretrained("./checkpoints/all_orient_occlusal/"+checkpoint_name,
                                                     subfolder="unet_ema",
                                                     revision=None)
occlusal_pipeline = ConLDM3DPipeline.from_pretrained("../../ldm3d-4c",
                                                     unet=occlusal_unet,
                                                     safety_checker=None,
                                                     torch_dtype=torch.float32)
occlusal_pipeline.to("cuda")

# occlusal_pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
#     occlusal_pipeline.scheduler.config,
#     use_karras_sigmas=True,
#     algorithm_type='sde-dpmsolver++',
#     )

rgb_loss = 0.0
depth_loss = 0.0
depth_mse_loss = 0.0

test_dirs = sorted(glob.glob(os.path.join("datasets/all_crown_views/occlusal_images_norm", "*", "*", "*")))
output_dir = os.path.join("results", checkpoint_name)
for test_dir in tqdm(test_dirs):
    source_name = test_dir.split("\\")[-3]
    patient_id = test_dir.split("\\")[-2]
    tooth_id = test_dir.split("\\")[-1]

    crown_rgb_path = os.path.join(test_dir, tooth_id + "_crown", "000-rgb.png")
    crown_depth_path = os.path.join(test_dir, tooth_id + "_crown", "000-depth.png")
    crown_rgb = Image.open(crown_rgb_path)
    crown_depth = Image.open(crown_depth_path)
    adjacent_margin_rgb = Image.open(os.path.join(test_dir, tooth_id + "_adjacent_margin", "000-rgb.png"))
    adjacent_margin_depth = Image.open(os.path.join(test_dir, tooth_id + "_adjacent_margin", "000-depth.png"))
    opposite_rgb = Image.open(os.path.join(test_dir, tooth_id + "_opposite", "000-rgb.png"))
    opposite_depth = Image.open(os.path.join(test_dir, tooth_id + "_opposite", "000-depth.png"))

    crown_rgb_pt = pil_to_tensor(crown_rgb, unsqueeze=False)
    crown_depth_pt = pil_to_tensor(crown_depth, unsqueeze=False)
    adjacent_margin_rgb_pt = pil_to_tensor(adjacent_margin_rgb, unsqueeze=False)
    adjacent_margin_depth_pt = pil_to_tensor(adjacent_margin_depth, unsqueeze=False)
    adjacent_margin_rgbd_pt = torch.cat((adjacent_margin_rgb_pt, adjacent_margin_depth_pt), dim=0)[None, ...]
    opposite_rgb_pt = pil_to_tensor(opposite_rgb, unsqueeze=False)
    opposite_depth_pt = pil_to_tensor(opposite_depth, unsqueeze=False)
    opposite_rgbd_pt = torch.cat((opposite_rgb_pt, opposite_depth_pt), dim=0)[None, ...]

    validation_prompt = "tooth " + tooth_id

    # images = []
    with torch.autocast("cuda"):
        output = occlusal_pipeline(
            prompt=validation_prompt,
            adjacent_image=adjacent_margin_rgbd_pt,
            opposite_image=opposite_rgbd_pt,
            output_type="np"
        )
    rgb_np, depth_np = output.rgb[0], output.depth[0]

    # remove background
    depth_bg = np.repeat(depth_np * 255, 3, axis=-1).astype(np.uint8)
    mask = remove(depth_bg)
    rgb_np[mask[..., 3] == 0] = 0
    depth_np[mask[..., 3] == 0] = 0

    rgb_image = Image.fromarray((rgb_np * 255).astype(np.uint8))
    depth_image = Image.fromarray((depth_np[..., 0] * 65535).astype(np.uint16))
    output_path = os.path.join(output_dir, source_name, patient_id, tooth_id)
    os.makedirs(output_path, exist_ok=True)
    rgb_image.save(os.path.join(output_path, "000-rgb.png"))
    depth_image.save(os.path.join(output_path, "000-depth.png"))
    norm_path = os.path.join(test_dir, "occlusal_norm.txt")
    # shutil.copy(norm_path, os.path.join(output_path, "occlusal_norm.txt"))

    pre_rgb_pt = pil_to_tensor(rgb_image, unsqueeze=False)
    pre_depth_pt = pil_to_tensor(depth_image, unsqueeze=False)
    rgb_loss += F.l1_loss(pre_rgb_pt, crown_rgb_pt, reduction="mean")
    depth_loss += F.l1_loss(pre_depth_pt, crown_depth_pt, reduction="mean")
    depth_mse_loss += F.mse_loss(pre_depth_pt, crown_depth_pt, reduction="mean")

rgb_loss = rgb_loss / len(test_dirs)
depth_loss = depth_loss / len(test_dirs)
depth_mse_loss = depth_mse_loss / len(test_dirs)
print("rgb_loss:", rgb_loss)
print("depth_loss:", depth_loss)
print("depth_mse_loss:", depth_mse_loss)

# del occlusal_pipeline
# torch.cuda.empty_cache()
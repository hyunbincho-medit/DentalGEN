import os
import glob
import pickle
import cv2
from PIL import Image
import numpy as np
import open3d as o3d
import torch
import copy
import tqdm


def read_pickle(pkl_path):
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)


def path_to_tensor(img_path, unsqueeze=True):
    image = np.asarray(Image.open(img_path), np.float32)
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

def get_screen_pixel_coord(h, w):
    '''
    get normalized pixel coordinates on the screen
    x to left, y to down

    e.g.
    [0,0][1,0][2,0]
    [0,1][1,1][2,1]
    output:
        pixel_coord: [1,h,w,2]
    '''
    x = torch.arange(w)  # [w]
    y = torch.arange(h)  # [h]
    x = (x + 0.5)
    y = (y + 0.5)

    x = x[None, ..., None].repeat(h, 1, 1)  # [h,w,1]
    y = y[..., None, None].repeat(1, w, 1)  # [h,w,1]
    pixel_coord = torch.cat([x, y], dim=-1)  # [h,w,2]
    return pixel_coord


def lift_to_homo(coord):
    '''
    return the homo version of coord
    input: coord [..., k]
    output: homo_coord [...,k+1]
    '''
    ones = torch.ones_like(coord[..., -1:])
    return torch.cat([coord, ones], dim=-1)


def rgbd_to_pcd_world(depth, rgb, cam_int, cam_ext):
    _, h, w = depth.size()

    # get 2D pixel coordinates
    pixel_2d = get_screen_pixel_coord(h, w)  # [h,w,2]
    pixel_2d_homo = lift_to_homo(pixel_2d)  # [h,w,3]

    # project pixels to 3D space
    depth = depth.permute(1, 2, 0)  # [h,w,1]
    depth = depth * 1.8 + 0.3

    cam_int_inv = torch.inverse(cam_int)  # [3,3]
    # [1,1,3,3] x [h,w,3,1] = [h,w,3,1]
    pixel_3d = torch.matmul(cam_int_inv[None, None, :, :], pixel_2d_homo[..., None]).squeeze(-1)  # [h,w,3]
    pixel_3d = pixel_3d * depth  # [h,w,3]
    points = pixel_3d.reshape(h * w, 3)  # [h*w,3]
    rgb = rgb.permute(1, 2, 0)
    rgb = rgb.reshape(h * w, 3)  # [h*w, 3]
    rgb = rgb[points[:, 2] < 2.1]
    points = points[points[:, 2] < 2.1]

    points = points.numpy()
    pcd_o3d = o3d.geometry.PointCloud()
    pcd_o3d.points = o3d.utility.Vector3dVector(points)
    pcd_o3d.colors = o3d.utility.Vector3dVector(rgb)
    # red = np.asarray([[255, 0, 0]])
    # green = np.asarray([[0, 255, 0]])
    # num_pcd = len(points)
    # pcd_o3d.colors = o3d.utility.Vector3dVector(np.repeat(red, num_pcd, 0))
    cam_ext_homo = np.eye(4)
    cam_ext_homo[:3, :] = cam_ext
    cam_ext_homo_inv = np.linalg.inv(cam_ext_homo)
    pcd_o3d.transform(cam_ext_homo_inv)

    # o3d.visualization.draw_geometries([pcd_o3d])
    return pcd_o3d


def pcd_world_to_rgbd(pcd, cam_int, cam_ext):   # 512 -> 128
    depth_img = np.ones((128, 128))
    rgb_img = np.zeros((128, 128, 3))
    cam_ext_homo = np.eye(4)
    cam_ext_homo[:3, :] = cam_ext
    width, height = (128, 128)

    pcd.transform(cam_ext_homo)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    # [1,3,3] x [n,3,1] = [n,3,1]
    pcd_depth = np.matmul(cam_int[None, ...].numpy(), points[..., None]).squeeze(-1) / points[:, 2][..., None]
    cols = pcd_depth[:, 0].astype(int).clip(0, width - 1)
    rows = pcd_depth[:, 1].astype(int).clip(0, height - 1)
    # depth_img[rows, cols] = (points[:, 2] - 0.3) / (2.1 - 0.3)    # modify
    for i in range(points.shape[0]):
        r = rows[i]
        c = cols[i]
        z = (points[i, 2] - 0.3) / (2.1 - 0.3)
        if z < depth_img[r, c]:
            depth_img[r, c] = z
            rgb_img[r, c] = colors[i, ...]

    return depth_img, rgb_img


def erode_rgbd(depth, rgb, iters):
    # find threshold
    mask = (depth < 1).astype("uint8")
    kernel = np.ones((3, 3), np.int8)
    mask = cv2.erode(mask, kernel, iterations=iters)
    depth[mask == 0] = 1    # modify
    rgb[mask == 0] = 0
    return depth, rgb


def erode_rgb(rgb, iters=1):
    mask = (rgb > 0).astype("uint8")
    kernel = np.ones((3, 3), np.int8)
    mask = cv2.erode(mask, kernel, iterations=iters)
    rgb[mask == 0] = 0
    return rgb


crown_dirs = glob.glob("D:/datasets/all_render_imgs/warp_images/*/*/*/*crown")
for crown_dir in tqdm.tqdm(crown_dirs):
    # patient_name = crown_depth_dir.split("\\")[-3]
    # tooth_name = crown_depth_dir.split("\\")[-2]
    crown_512_dir = crown_dir.replace("all_render_imgs/warp_images", "all_render_imgs/occlusal_images")
    meta_data_512 = read_pickle(os.path.join(crown_512_dir, "meta-fix-1.pkl"))
    cam_int_512 = torch.from_numpy(meta_data_512[0])  # [3,3]
    cam_ext_list_512 = torch.from_numpy(meta_data_512[4])  # [7,3,4]

    meta_data = read_pickle(os.path.join(crown_dir, "meta-fix-7.pkl"))
    cam_int = torch.from_numpy(meta_data[0])    # [3,3]
    cam_ext_list = torch.from_numpy(meta_data[4])    # [7,3,4]
    depth_img_list = sorted(glob.glob(os.path.join(crown_dir, "*depth.png")))
    whole_pcd = o3d.geometry.PointCloud()
    warp_rgb, warp_depth = None, None
    # for depth_img, cam_ext in zip(depth_img_list, cam_ext_list):
    for i in range(0, len(depth_img_list)-1):
        # erode
        if i == 0:
            crown_depth_path = depth_img_list[i].replace("all_render_imgs/warp_images", "all_render_imgs/occlusal_images")
            crown_rgb_path = crown_depth_path.replace("depth", "rgb")
            crown_depth = np.array(Image.open(crown_depth_path), dtype=np.float64) / 65535
            crown_rgb = np.array(Image.open(crown_rgb_path), dtype=np.uint8) / 255
            crown_depth, crown_rgb = erode_rgbd(crown_depth, crown_rgb, iters=3)
            crown_depth = torch.from_numpy(crown_depth)[None, ...]
            crown_rgb = torch.from_numpy(crown_rgb.transpose(2, 0, 1))
            curr_pcd = rgbd_to_pcd_world(crown_depth, crown_rgb, cam_int_512, cam_ext_list_512[i])
        else:
            crown_depth = np.array(Image.open(depth_img_list[i]), dtype=np.float64) / 65535
            crown_rgb = np.array(Image.open(depth_img_list[i].replace("depth", "rgb")), dtype=np.uint8) / 255
            crown_depth, crown_rgb = erode_rgbd(crown_depth, crown_rgb, iters=1)
            crown_depth = torch.from_numpy(crown_depth)[None, ...]
            crown_rgb = torch.from_numpy(crown_rgb.transpose(2, 0, 1))

            # mask = warp_rgb > 0
            # crown_rgb[mask] = warp_rgb[mask]
            curr_pcd = rgbd_to_pcd_world(crown_depth, crown_rgb, cam_int, cam_ext_list[i])

        whole_pcd = whole_pcd + curr_pcd
        # o3d.visualization.draw_geometries([whole_pcd])
        # o3d.io.write_point_cloud(os.path.join(crown_dir, f"{i:03d}-pcd.ply"), whole_pcd)

        warp_depth, warp_rgb = pcd_world_to_rgbd(copy.copy(whole_pcd), cam_int, cam_ext_list[i + 1])
        warp_depth = np.clip(warp_depth, a_max=1.0, a_min=0.0).astype(np.float32)
        warp_rgb = np.clip(warp_rgb, a_max=1.0, a_min=0.0).astype(np.float32)
        warp_rgb[warp_depth == 1] = 0
        warp_depth[warp_rgb[..., 0] == 0] = 1
        warp_rgb = cv2.medianBlur(warp_rgb, 3)
        # warp_depth, warp_rgb = erode_rgbd(warp_depth, warp_rgb, iters=1)

        # warp_rgb = erode_rgb(warp_rgb, iters=1)
        warp_rgb_img = Image.fromarray((warp_rgb * 255).astype(np.uint8))
        warp_depth_img = Image.fromarray((warp_depth * 65535).astype(np.uint16))

        # output_dir = os.path.join(warp_depth_dir, patient_name, tooth_name)
        # if not os.path.exists(output_dir):
        #     os.makedirs(output_dir)
        warp_rgb_img.save(os.path.join(crown_dir, f"{i + 1:03d}-rgb-warp.png"))
        warp_depth_img.save(os.path.join(crown_dir, f"{i + 1:03d}-depth-warp.png"))


import torch.utils.data as data
from torchvision import transforms
from PIL import Image
import os
import torch
import numpy as np
import json
import cv2

from .util.mask import (bbox2mask, brush_stroke_mask, get_irregular_mask, random_bbox, random_cropping_bbox)

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)

def make_dataset(dir):
    if os.path.isfile(dir):
        images = [i for i in np.genfromtxt(dir, dtype=np.str_, encoding='utf-8')]
    else:
        images = []
        assert os.path.isdir(dir), '%s is not a valid directory' % dir
        for root, _, fnames in sorted(os.walk(dir)):
            for fname in sorted(fnames):
                if is_image_file(fname):
                    path = os.path.join(root, fname)
                    images.append(path)

    return images

def pil_loader(path):
    return Image.open(path).convert('RGB')

class InpaintDataset(data.Dataset):
    def __init__(self, data_root, mask_config={}, data_len=-1, image_size=[256, 256], loader=pil_loader):
        imgs = make_dataset(data_root)
        if data_len > 0:
            self.imgs = imgs[:int(data_len)]
        else:
            self.imgs = imgs
        self.tfs = transforms.Compose([
                transforms.Resize((image_size[0], image_size[1])),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5,0.5, 0.5])
        ])
        self.loader = loader
        self.mask_config = mask_config
        self.mask_mode = self.mask_config['mask_mode']
        self.image_size = image_size

    def __getitem__(self, index):
        ret = {}
        path = self.imgs[index]
        img = self.tfs(self.loader(path))
        mask = self.get_mask()
        cond_image = img*(1. - mask) + mask*torch.randn_like(img)
        mask_img = img*(1. - mask) + mask

        ret['gt_image'] = img
        ret['cond_image'] = cond_image
        ret['mask_image'] = mask_img
        ret['mask'] = mask
        ret['path'] = path.rsplit("/")[-1].rsplit("\\")[-1]
        return ret

    def __len__(self):
        return len(self.imgs)

    def get_mask(self):
        if self.mask_mode == 'bbox':
            mask = bbox2mask(self.image_size, random_bbox())
        elif self.mask_mode == 'center':
            h, w = self.image_size
            mask = bbox2mask(self.image_size, (h//4, w//4, h//2, w//2))
        elif self.mask_mode == 'irregular':
            mask = get_irregular_mask(self.image_size)
        elif self.mask_mode == 'free_form':
            mask = brush_stroke_mask(self.image_size)
        elif self.mask_mode == 'hybrid':
            regular_mask = bbox2mask(self.image_size, random_bbox())
            irregular_mask = brush_stroke_mask(self.image_size, )
            mask = regular_mask | irregular_mask
        elif self.mask_mode == 'file':
            pass
        else:
            raise NotImplementedError(
                f'Mask mode {self.mask_mode} has not been implemented.')
        return torch.from_numpy(mask).permute(2,0,1)


def path_to_tensor(img_path, unsqueeze=True, resize=True):
    if resize:
        image = np.asarray(Image.open(img_path).resize((256, 256), Image.LANCZOS), np.float32)
    else:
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



class Img2imgWarpAdjRGBDDataset(data.Dataset):
    def __init__(self, data_root):
        self.data = []
        # metadata_path = "D:/datasets/render_images/train_image/metadata_occlusal_rgbd.jsonl"
        with open(data_root, 'rt') as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ret = {}
        item = self.data[idx]

        crown_depth_file = item["crown_depth"]
        crown_rgb_file = item["crown_rgb"]
        warp_margin_depth_file = item["warp_merge_depth"]
        warp_rgb_file = item["warp_merge_rgb"]
        adjacent_depth_file = item["adjacent_depth"]
        adjacent_rgb_file = item["adjacent_rgb"]

        label = item["text"].split(",")[0][-2:]
        quadrants = np.zeros(4)
        tooth_id = np.zeros(7)
        quadrants[int(label[0]) - 1] = 1
        tooth_id[int(label[1]) - 1] = 1
        label = torch.from_numpy(np.concatenate([quadrants, tooth_id])).float()

        # PIL
        crown_depth = path_to_tensor(crown_depth_file, unsqueeze=False, resize=True)
        crown_rgb = path_to_tensor(crown_rgb_file, unsqueeze=False, resize=True)
        warp_margin_depth = path_to_tensor(warp_margin_depth_file, unsqueeze=False, resize=True)
        warp_rgb = path_to_tensor(warp_rgb_file, unsqueeze=False, resize=True)
        adjacent_depth = path_to_tensor(adjacent_depth_file, unsqueeze=False, resize=True)
        adjacent_rgb = path_to_tensor(adjacent_rgb_file, unsqueeze=False, resize=True)

        # concat to rgbd data
        crown_rgbd = torch.cat((crown_rgb, crown_depth), dim=0)
        warp_margin_rgbd = torch.cat((warp_rgb, warp_margin_depth), dim=0)
        adjacent_rgbd = torch.cat((adjacent_rgb, adjacent_depth), dim=0)

        # Normalize target images to [-1, 1].
        crown_rgbd = (crown_rgbd - 0.5) / 0.5
        warp_margin_rgbd = (warp_margin_rgbd - 0.5) / 0.5
        adjacent_rgbd = (adjacent_rgbd - 0.5) / 0.5
        cond_rgbd = torch.cat((warp_margin_rgbd, adjacent_rgbd), dim=0)

        gt_depth_path = crown_depth_file.rsplit("\\")
        ret['gt_image'] = crown_rgbd
        ret['cond_image'] = cond_rgbd
        ret['label'] = label
        ret['path'] = gt_depth_path[-4] + "-" + gt_depth_path[-3] + "-" + gt_depth_path[-2] + "-" + gt_depth_path[-1]

        return ret


class Img2imgWarpDepthDataset(data.Dataset):
    def __init__(self, data_root):
        self.data = []
        with open(data_root, 'rt') as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ret = {}
        item = self.data[idx]

        crown_depth_file = item["crown_depth"]
        warp_margin_depth_file = item["warp_merge_depth"]

        # PIL
        crown_depth = path_to_tensor(crown_depth_file, unsqueeze=False)
        warp_margin_depth = path_to_tensor(warp_margin_depth_file, unsqueeze=False)

        # crop
        mask = torch.where(warp_margin_depth > 0)
        center_y = ((mask[1].max() + mask[1].min()) / 2).round().int()
        center_x = ((mask[2].max() + mask[2].min()) / 2).round().int()
        crown_depth = crown_depth[:, center_y-128:center_y+128, center_x-128:center_x+128]
        warp_margin_depth = warp_margin_depth[:, center_y-128:center_y+128, center_x-128:center_x+128]

        # Normalize target images to [-1, 1].
        crown_depth = (crown_depth - 0.5) / 0.5
        warp_margin_depth = (warp_margin_depth - 0.5) / 0.5

        # cond_image = warp_margin_rgbd * (1. - inpaint_mask) + inpaint_mask * torch.randn_like(warp_margin_rgbd)
        # mask_image = warp_margin_rgbd * (1. - inpaint_mask) + inpaint_mask

        gt_depth_path = crown_depth_file.rsplit("\\")
        ret['gt_image'] = crown_depth
        ret['cond_image'] = warp_margin_depth
        ret['path'] = gt_depth_path[-4] + "-" + gt_depth_path[-3] + "-" + gt_depth_path[-2] + "-" + gt_depth_path[-1]

        return ret


class WarpAugAdj128RGBDDataset(data.Dataset):
    def __init__(self, data_root, data_len=-1, stride=1):
        self.data = []
        # metadata_path = "D:/datasets/render_images/train_image/metadata_occlusal_rgbd.jsonl"
        with open(data_root, 'rt') as f:
            for line in f:
                self.data.append(json.loads(line))
        self.data = self.data[::stride]
        if data_len > 0:
            self.data = self.data[:data_len]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ret = {}
        item = self.data[idx]

        crown_depth_file = item["crown_depth"]
        crown_rgb_file = item["crown_rgb"]
        warp_margin_depth_file = item["warp_merge_depth"]
        warp_rgb_file = item["warp_rgb"]

        # label = item["text"].split(",")[0][-2:]
        # quadrants = np.zeros(4)
        # tooth_id = np.zeros(7)
        # quadrants[int(label[0]) - 1] = 1
        # tooth_id[int(label[1]) - 1] = 1
        # label = torch.from_numpy(np.concatenate([quadrants, tooth_id])).float()

        # PIL
        crown_depth = path_to_tensor(crown_depth_file, unsqueeze=False, resize=False)
        crown_rgb = path_to_tensor(crown_rgb_file, unsqueeze=False, resize=False)
        warp_margin_depth = path_to_tensor(warp_margin_depth_file, unsqueeze=False, resize=False)
        # warp_rgb = path_to_tensor(warp_rgb_file, unsqueeze=False, resize=False)

        # if augment
        warp_rgb = np.asarray(Image.open(warp_rgb_file), np.float32) / 255
        warp_rgb = cv2.GaussianBlur(warp_rgb, (5, 5), 0, 0)
        warp_rgb = warp_rgb.transpose(2, 0, 1)
        warp_rgb = torch.from_numpy(warp_rgb)

        # if import adjacent teeth
        adjacent_depth_file = item["adjacent_depth"]
        adjacent_rgb_file = item["adjacent_rgb"]
        adjacent_depth = path_to_tensor(adjacent_depth_file, unsqueeze=False, resize=False)
        adjacent_rgb = path_to_tensor(adjacent_rgb_file, unsqueeze=False, resize=False)

        # concat to rgbd data
        crown_rgbd = torch.cat((crown_rgb, crown_depth), dim=0)
        warp_margin_rgbd = torch.cat((warp_rgb, warp_margin_depth), dim=0)
        adjacent_rgbd = torch.cat((adjacent_rgb, adjacent_depth), dim=0)

        # Normalize target images to [-1, 1].
        crown_rgbd = (crown_rgbd - 0.5) / 0.5
        warp_margin_rgbd = (warp_margin_rgbd - 0.5) / 0.5
        adjacent_rgbd = (adjacent_rgbd - 0.5) / 0.5
        cond_rgbd = torch.cat((warp_margin_rgbd, adjacent_rgbd), dim=0)

        gt_depth_path = crown_depth_file.rsplit("/")
        ret['gt_image'] = crown_rgbd
        # ret['cond_image'] = warp_margin_rgbd
        ret['cond_image'] = cond_rgbd
        # ret['label'] = label
        ret['path'] = gt_depth_path[-4] + "-" + gt_depth_path[-3] + "-" + gt_depth_path[-2] + "-" + gt_depth_path[-1]

        return ret

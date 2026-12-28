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


class WarpCorruptAdj128RGBDDataset(WarpAugAdj128RGBDDataset):
    """Same data, but the partial crown is made inaccurate, as it is when the occlusal view comes from a model.

    The target stays the true crown and all disturbances are zero-mean, so the model learns to rely less on the partial
    crown, not to shift it. The margin is a given input at test time, so it is taken out before and merged back after.
    """
    MM = 1 / (1.8 * 28)     # depth units per mm

    def __init__(self, data_root, render_root='../data/render', clean=0.2, smooth_mm=0.6, shift_px=2.0, noise_mm=0.15, holes=0.1, **kw):
        super().__init__(data_root, **kw)
        self.render_root, self.clean, self.amp = render_root, clean, (smooth_mm, shift_px, noise_mm, holes)

    def margin_depth(self, item):
        import glob
        import OpenEXR, Imath
        j = item['view']; j = (3 - (j - 1)) % 6 + 1 if item['mirrored'] else j     # 04_build_dataset.py
        f = OpenEXR.InputFile(glob.glob(f"{self.render_root}/{item['key']}/margin_{j}_depth_*.exr")[0]); c = list(f.header()['channels'])
        d = np.frombuffer(f.channel('R' if 'R' in c else c[0], Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(128, 128).clip(0, 1)
        return d[:, ::-1] if item['mirrored'] else d

    def corrupt(self, rgb, dep, md, r):
        s = r.uniform(0.1, 1); smooth, shift, noise, holes = self.amp; w = dep.shape[0]
        mar = (md < 1) & (np.abs(dep - md) < 2e-4); fg = (dep < 1) & ~mar; k3 = np.ones((3, 3), np.uint8)
        if fg.sum() < 50: return rgb, dep
        def field():
            f = cv2.resize(r.standard_normal((r.integers(3, 7),) * 2).astype(np.float32), (w, w), interpolation=cv2.INTER_CUBIC); f = f - f[fg].mean(); return f / (f[fg].std() + 1e-6)
        # crown behind the margin line: filled from its neighbours
        near = mar & (cv2.dilate(fg.astype(np.uint8), k3, iterations=2) > 0)
        fill = cv2.erode(np.where(fg, dep, 1).astype(np.float32), k3, iterations=2); frgb = cv2.dilate(rgb * fg[..., None], k3, iterations=2)
        d = np.where(fg, dep, np.where(near, fill, 1)).astype(np.float32); c = np.where(fg[..., None], rgb, np.where(near[..., None], frgb, 0)).astype(np.float32)
        v, u = np.mgrid[:w, :w].astype(np.float32); a = s * shift / 2; mu, mv = u + a * field(), v + a * field()
        d = cv2.remap(d, mu, mv, cv2.INTER_NEAREST, borderValue=1); c = cv2.remap(c, mu, mv, cv2.INTER_NEAREST); m = d < 1
        d = d + (field() * s * smooth + r.standard_normal((w, w)) * s * noise) * self.MM
        c = c * (1 + s * r.uniform(-.12, .12)) + r.standard_normal(c.shape) * s * .04
        m &= r.random((w, w)) > s * holes * r.random()
        d = np.where(m, d.clip(0, .999), 1); c = np.where(m[..., None], c, 0).clip(0, 1); f = (md < d) & (md < 1)
        return np.where(f[..., None], np.where(mar[..., None], rgb, c), c).astype(np.float32), np.where(f, md, d).astype(np.float32)

    def __getitem__(self, idx):
        ret = super().__getitem__(idx); item = self.data[idx]
        r = np.random.default_rng(int(torch.randint(2 ** 31, (1,))))
        if item['source'] == 'crownfusion' or r.random() < self.clean: return ret     # no margin renders were kept for CrownFusion
        rgb = np.asarray(Image.open(item['warp_rgb']), np.float32) / 255; dep = np.asarray(Image.open(item['warp_merge_depth']), np.float32) / 65535
        rgb, dep = self.corrupt(rgb, dep, self.margin_depth(item), r)
        ret['cond_image'][:3] = torch.from_numpy(cv2.GaussianBlur(rgb, (5, 5), 0, 0).transpose(2, 0, 1)) * 2 - 1
        ret['cond_image'][3] = torch.from_numpy(dep) * 2 - 1
        return ret

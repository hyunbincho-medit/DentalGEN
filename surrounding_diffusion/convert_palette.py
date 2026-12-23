"""Palette (6->3 channels) checkpoint -> 12->4 channel initialisation for the surrounding model.

Input order is [warp RGBD, adjacent RGBD, noisy RGBD]. Palette's condition RGB maps to warp RGB and its noisy RGB to our
noisy RGB. The new channels get random filters with matching scale: initialising the noisy depth from the RGB mean leaves
it indistinguishable from RGB noise and training stalls (depth loss 0.76 vs 0.15 after 170 steps on the pilot data).
Train the two resized layers with a higher learning rate (in_out_lr in the config).
"""
import os, sys, torch
src, dst = sys.argv[1:3]; sd = torch.load(src, map_location='cpu')
sd = {k: v for k, v in sd.items() if k.startswith('denoise_fn.')}
ki = 'denoise_fn.input_blocks.0.0.weight'; w = sd[ki]; assert w.shape[1] == 6, w.shape
torch.manual_seed(0); n = torch.zeros(w.shape[0], 12, *w.shape[2:]); n[:, 0:3] = w[:, :3]; n[:, 8:11] = w[:, 3:]
n[:, 3:8] = torch.randn_like(n[:, 3:8]) * w[:, :3].std() * .5; n[:, 11] = torch.randn_like(n[:, 11]) * w[:, 3:].std(); sd[ki] = n
ko = [k for k in sd if k.startswith('denoise_fn.out.') and sd[k].shape[0] == 3]
for k in ko: sd[k] = torch.cat([sd[k], torch.randn_like(sd[k][:1]) * sd[k].std() * .5], 0)
os.makedirs(dst, exist_ok=True)
for s in ('0_Network.pth', '0_Network_ema.pth'): torch.save(sd, os.path.join(dst, s))
print('converted', len(sd), 'tensors; output keys', ko)

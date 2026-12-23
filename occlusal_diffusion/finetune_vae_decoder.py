"""Fine-tune only the LDM3D VAE decoder on our crown images. The encoder, and with it the latent space, stays unchanged,
so a U-Net trained with the original VAE keeps working and simply decodes to more accurate depth.

python finetune_vae_decoder.py --vae DIR --data DIR_WITH_JSONL --out DIR
"""
import argparse, copy, json, os, time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
MM = 1.8 * 28   # depth unit in mm


class Crowns(torch.utils.data.Dataset):
    def __init__(s, path): s.r = [json.loads(l) for l in open(path)]
    def __len__(s): return len(s.r)
    def __getitem__(s, i):
        c = cv2.imread(s.r[i]['crown_rgb'])[..., ::-1] / 255.; d = cv2.imread(s.r[i]['crown_depth'], -1) / 65535.
        return torch.from_numpy(np.dstack([c, d]).transpose(2, 0, 1).astype(np.float32)) * 2 - 1


def measure(vae, ds, dev):
    R = []
    for i in range(len(ds)):
        x = ds[i][None].to(dev)
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16): y = vae.decode(vae.encode(x).latent_dist.mean).sample.float()
        y = y / 2 + .5; x = x / 2 + .5; fg = x[0, 3] < .8; core = F.avg_pool2d(fg[None, None].float(), 7, 1, 3)[0, 0] > .999; e = (y[0, 3] - x[0, 3]) * MM; p = y[0, 3] < .8
        R.append([e[core].abs().mean().item(), e[core].mean().item(), e[core].abs().quantile(.95).item(), ((fg & p).sum() / (fg | p).sum()).item(), (y[0, :3] - x[0, :3]).abs().mean().item()])
    r = np.array(R); return dict(depth_mm=r[:, 0].mean(), bias_mm=r[:, 1].mean(), bias_sd=r[:, 1].std(), p95_mm=r[:, 2].mean(), iou=r[:, 3].mean(), rgb_l1=r[:, 4].mean())


def main():
    p = argparse.ArgumentParser(); A = p.add_argument; A('--vae', required=True); A('--data', required=True); A('--out', required=True); A('--steps', type=int, default=8000); A('--bs', type=int, default=2); A('--lr', type=float, default=5e-5); A('--noise', type=float, default=.05); a = p.parse_args()
    torch.manual_seed(0); dev = 'cuda'; vae = AutoencoderKL.from_pretrained(a.vae).to(dev); vae.requires_grad_(False); P = list(vae.decoder.parameters()) + list(vae.post_quant_conv.parameters()); [q.requires_grad_(True) for q in P]; vae.decoder.gradient_checkpointing = True; vae.decoder.train()
    tr, va = Crowns(a.data + '/occlusal_train.jsonl'), Crowns(a.data + '/occlusal_val.jsonl'); dl = torch.utils.data.DataLoader(tr, a.bs, shuffle=True, num_workers=4, drop_last=True); opt = torch.optim.AdamW(P, a.lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * (.05 + .95 * .5 * (1 + np.cos(np.pi * s / a.steps))))
    ema = copy.deepcopy(vae).eval(); f = lambda m: ' '.join(f'{k}={v:.4f}' for k, v in m.items()); print('step 0', f(measure(ema, va, dev)), flush=True); s, best, t0 = 0, 1e9, time.time()
    while s < a.steps:
        for x in dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast('cuda', torch.bfloat16):
                with torch.no_grad(): z = vae.encode(x).latent_dist.sample(); z = z + a.noise * torch.randn_like(z) * z.std()   # generated latents are never exact
                y = vae.decode(z).sample
            y = y.float(); fg = (x[:, 3:] < .6).float(); d, g = y[:, 3:], x[:, 3:]; w = fg / fg.mean().clamp(min=.01); inner = -F.max_pool2d(-fg, 3, 1, 1)
            gx = ((d[..., 1:] - d[..., :-1]) - (g[..., 1:] - g[..., :-1])).abs() * inner[..., 1:] + 0; gy = ((d[..., 1:, :] - d[..., :-1, :]) - (g[..., 1:, :] - g[..., :-1, :])).abs() * inner[..., 1:, :]
            loss = (y[:, :3] - x[:, :3]).abs().mean() + (d - g).abs().mean() + 2 * ((d - g).abs() * w).mean() + 20 * (gx.mean() + gy.mean()) / inner.mean().clamp(min=.01)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(P, 1.); opt.step(); sch.step(); s += 1
            with torch.no_grad(): k = min(.999, (1 + s) / (10 + s)); [e.lerp_(q, 1 - k) for e, q in zip(ema.decoder.parameters(), vae.decoder.parameters())]; [e.lerp_(q, 1 - k) for e, q in zip(ema.post_quant_conv.parameters(), vae.post_quant_conv.parameters())]
            if s % 1000 == 0 or s == 200:
                m = measure(ema, va, dev); print('step', s, f'loss={loss.item():.4f}', f(m), f'{(time.time() - t0) / s:.2f}s/it', flush=True)
                if m['depth_mm'] < best: best = m['depth_mm']; ema.save_pretrained(a.out); json.dump(dict(m, step=s), open(a.out + '/metrics.json', 'w'))
            if s >= a.steps: break
    print('done', best)


if __name__ == '__main__': main()

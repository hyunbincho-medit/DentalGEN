# Server 47: how much fine occlusal relief survives? Compares the depth of the true view, its VAE round trip and generated views (val only).
# Fine relief = depth minus its Gaussian blur (sigma ~0.6 mm), inside the crown eroded by 1.2 mm. ratio 1 = as deep as the truth.
import sys, os, json, argparse, importlib.util, numpy as np, torch, cv2
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); s = importlib.util.spec_from_file_location('inf', R + '/pipeline/06_infer.py'); I = importlib.util.module_from_spec(s); sys.modules['inf'] = I; s.loader.exec_module(I)
A = argparse.ArgumentParser(); A.add_argument('--unet', nargs='+', required=True); A.add_argument('--vae', required=True); A.add_argument('--split', default='val'); A.add_argument('--steps', type=int, nargs='+', default=[50]); A.add_argument('--limit', type=int, default=40); A.add_argument('--out', required=True); a = A.parse_args()
base = R + '/weights/ldm3d-4c'; it = [x for x in map(json.loads, open(f'{R}/data/train/occlusal_{a.split}.jsonl')) if not x['mirrored']][:a.limit]
gt = [I.png(x['crown_depth']) for x in it]; rgb = [I.png(x['crown_rgb']) for x in it]; MM = 1.8 * 28
def fine(d, m, px):
    w = m.astype(np.float32); g = lambda x: cv2.GaussianBlur(x, (0, 0), .6 / px); return (d - g(d * w) / np.maximum(g(w), 1e-6)) * MM
def report(name, D):
    r = []
    for d, g in zip(D, gt):
        m = (d < .8) & (g < .8); px = 28 * 1.0 / 512; e = cv2.erode(m.astype(np.uint8), np.ones((3, 3)), iterations=int(1.2 / px)) > 0
        if e.sum() < 500: continue
        p, q = fine(d, m, px)[e], fine(g, m, px)[e]; r.append((p.std(), q.std(), p.std() / q.std(), np.corrcoef(p, q)[0, 1], abs(p - q).mean()))
    r = np.mean(r, 0); o = dict(name=name, relief_mm=r[0], truth_mm=r[1], ratio=r[2], corr=r[3], abs_err_mm=r[4]); print({k: v if k == 'name' else round(float(v), 4) for k, v in o.items()}, flush=True); return {k: v if k == 'name' else float(v) for k, v in o.items()}
out = []; from diffusers import AutoencoderKL
for name, v in (('VAE round trip, base decoder', AutoencoderKL.from_pretrained(base, subfolder='vae')), ('VAE round trip, dental decoder', AutoencoderKL.from_pretrained(a.vae))):
    v = v.to('cuda').eval(); D = []
    with torch.no_grad():
        for c, d in zip(rgb, gt):
            x = torch.from_numpy(np.dstack([c, d])).permute(2, 0, 1)[None].float().cuda() * 2 - 1; D.append((v.decode(v.encode(x).latent_dist.mode()).sample[0, 3].cpu().numpy() / 2 + .5).clip(0, 1))
    out.append(report(name, D)); del v; torch.cuda.empty_cache()
for u in a.unet:
    for st in a.steps:
        o = I.Occlusal(u, base, st, 1.0, 0, a.vae); out.append(report(f'{u} steps={st}', [y[1] for y in o(it)])); del o; torch.cuda.empty_cache()
json.dump(out, open(a.out, 'w'), indent=1)

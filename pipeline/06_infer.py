"""Container, GPU. Occlusal model -> warp -> six surrounding views -> outer-surface mesh -> Chamfer / Hausdorff in mm.

--mode gt      meshes from the rendered ground-truth images: the error floor of rendering + reconstruction
--mode gtocc   ground-truth occlusal view, generated surrounding views: isolates the surrounding model
--mode full    everything generated (the number that matters)
Meshes are written in the canonical frame in mm (origin = margin centroid).
"""
import argparse, glob, importlib.util, json, os, sys, time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import torch
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + '/occlusal_diffusion', R + '/surrounding_diffusion']
_s = importlib.util.spec_from_file_location('b4', R + '/pipeline/04_build_dataset.py'); B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
SIZE, FG = 28.0, 0.8


def png(p):
    x = cv2.imread(p, cv2.IMREAD_UNCHANGED); return (x[..., ::-1] / 255.).astype(np.float32) if x.ndim == 3 else (x / 65535.).astype(np.float32)


def clean(rgb, dep):
    """Keep the largest foreground component; everything else is background."""
    m = (dep < FG).astype(np.uint8); n, l, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    if n < 2: return rgb * 0, dep * 0 + 1
    m = l == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); return np.where(m[..., None], rgb.clip(0, 1), 0).astype(np.float32), np.where(m, dep.clip(0, 1), 1).astype(np.float32)


class Occlusal:
    def __init__(s, unet, base, steps, guidance, seed, vae=None):
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from ConLDM3DPipeline import ConLDM3DPipeline
        import train_occlusal as T
        u = UNet2DConditionModel.from_pretrained(unet); sch = DDPMScheduler.from_pretrained(base, subfolder='scheduler')
        sch = DDPMScheduler.from_config(sch.config, trained_betas=T.zero_snr_betas(sch).tolist(), prediction_type='v_prediction')
        s.p = ConLDM3DPipeline.from_pretrained(base, unet=u, safety_checker=None, torch_dtype=torch.float32); s.p.scheduler = T.sampling_scheduler(sch)
        if vae:   # decoder fine-tuned on crowns (finetune_vae_decoder.py); latents are encoded exactly as before
            from diffusers import AutoencoderKL
            s.p.vae = AutoencoderKL.from_pretrained(vae)
        s.p = s.p.to('cuda'); s.p.vae.enable_slicing(); s.p.set_progress_bar_config(disable=True); s.a = (steps, guidance, seed)

    def __call__(s, items, bs=8):
        out = []; t = lambda it, n: torch.from_numpy(np.dstack([png(it[n + '_rgb']), png(it[n + '_depth'])])).permute(2, 0, 1)
        for i in range(0, len(items), bs):
            b = items[i:i + bs]; g = [torch.Generator('cuda').manual_seed(s.a[2] * 100003 + i + k) for k in range(len(b))]
            with torch.autocast('cuda'): o = s.p(prompt=[x['text'] for x in b], adjacent_image=torch.stack([t(x, 'adjacent_margin') for x in b]), opposite_image=torch.stack([t(x, 'opposite') for x in b]),
                                                 num_inference_steps=s.a[0], guidance_scale=s.a[1], generator=g, output_type='np')
            r, d = np.asarray(o.rgb), np.asarray(o.depth).reshape(len(b), 512, 512); out += [clean(r[k], d[k]) for k in range(len(b))]
        return out


class Surround:
    def __init__(s, pth, cfg, steps, eta, seed):
        from models.network import Network
        import core.praser as P
        o = json.loads('\n'.join(l.split('//')[0] for l in open(cfg)))['model']['which_networks'][0]['args']
        s.n = Network(**{k: v for k, v in o.items() if k != 'init_type'}); s.n.load_state_dict(torch.load(pth, map_location='cpu'), strict=False)
        s.n = s.n.cuda().eval(); s.n.set_new_noise_schedule(phase='test'); s.steps, s.eta = steps, eta; s.g = torch.Generator('cuda').manual_seed(seed)

    @torch.no_grad()
    def __call__(s, cond, bs=64):
        """DDIM over the Palette noise levels; eta=1 is ancestral sampling."""
        out = []
        for i in range(0, len(cond), bs):
            c = torch.from_numpy(np.stack(cond[i:i + bs])).cuda().float() * 2 - 1; G = s.n.gammas; T = torch.linspace(len(G) - 1, 0, s.steps).round().long()
            y = torch.randn((len(c), 4, 128, 128), generator=s.g, device='cuda')
            for k, t in enumerate(T):
                g = G[t]; gp = G[T[k + 1]] if k + 1 < len(T) else torch.tensor(1., device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16): e = s.n.denoise_fn(torch.cat([c, y], 1), g.expand(len(c), 1), None).float()
                x0 = (g.sqrt() * y - (1 - g).sqrt() * e if s.n.prediction == 'v' else (y - (1 - g).sqrt() * e) / g.sqrt()).clamp(-1, 1); e = (y - g.sqrt() * x0) / (1 - g).sqrt()
                sg = s.eta * ((1 - gp) / (1 - g) * (1 - g / gp)).clamp(min=0).sqrt(); y = gp.sqrt() * x0 + (1 - gp - sg ** 2).clamp(min=0).sqrt() * e + sg * torch.randn(y.shape, generator=s.g, device='cuda')
            out.append((y.clamp(-1, 1) / 2 + .5).cpu().numpy())
        return np.concatenate(out)


def view_points(dep, E, it):
    """Points and outward normals of one depth map; pixels seen at a grazing angle or on a depth edge are dropped."""
    w = dep.shape[1]; z = dep * (B.FAR - B.NEAR) + B.NEAR; v, u = np.mgrid[:w, :w]; q = (np.linalg.inv(B.K(w)) @ np.stack([(u + .5).ravel(), (v + .5).ravel(), np.ones(w * w)])).T.reshape(w, w, 3) * z[..., None]
    q = cv2.bilateralFilter(q.astype(np.float32), 5, .02, 1.5) if w > 128 else q.astype(np.float32)
    n = np.cross(np.gradient(q, axis=1), np.gradient(q, axis=0)); n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12; ray = q / np.linalg.norm(q, axis=2, keepdims=True); c = (n * ray).sum(2); n = np.where(c[..., None] > 0, -n, n)
    m = (cv2.erode((dep < FG).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=it) > 0) & (np.abs(c) > .25); Rm, t = np.array(E)[:, :3], np.array(E)[:, 3]
    return (q[m] - t) @ Rm, n[m] @ Rm


def reconstruct(views, E, loop=None):
    """Seven depth maps + the given margin loop (mm) -> open outer-surface mesh in mm.

    The area under the height of contour is invisible from every view. The margin line is a model input, so it closes the
    surface: the loop gets wall points, a fan over the loop gets downward points, and the fan is cut away afterwards."""
    import open3d as o3d, trimesh
    from scipy.spatial import cKDTree
    P, N = zip(*[view_points(d, E[j], 2 if j == 0 else 1) for j, d in views.items()]); P, N = np.vstack(P) * SIZE, np.vstack(N)
    if len(P) < 500: return None
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); pc.normals = o3d.utility.Vector3dVector(N); pc = pc.voxel_down_sample(.12)
    pc, _ = pc.remove_statistical_outlier(20, 2.5); p, n = np.asarray(pc.points), np.asarray(pc.normals)
    if loop is not None:
        c = loop.mean(0); up = np.array([0, np.sign(np.median(p[:, 1] - c[1])), 0]); t = np.roll(loop, -2, 0) - np.roll(loop, 2, 0); o = np.cross(t, up); o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-9
        o *= np.sign(((loop - c) * o).sum(1).mean()); f = np.concatenate([c + r * (loop - c) for r in np.linspace(.03, .97, 32)]); e = np.roll(loop - c, -1, 0); fn = np.cross(loop - c, e); fn *= -np.sign(fn @ up)[:, None]; fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-9
        p = np.vstack([p, loop, f]); n = np.vstack([n, o, np.tile(fn, (32, 1))]); pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)); pc.normals = o3d.utility.Vector3dVector(n)
    m, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=7, scale=1.1, linear_fit=True, n_threads=1); v = np.asarray(m.vertices)
    if loop is None: drop = cKDTree(p).query(v)[0] > .45
    else:   # drop the fan side: closer to the fan than to the loop or the seen surface, or below the margin
        df, i = cKDTree(f).query(v); k = i % len(loop); drop = (df < .25) & (((v - f[i]) * fn[k]).sum(1) > -.08) & (cKDTree(loop).query(v)[0] > .12); q = cKDTree(loop).query(v)[1]; drop |= ((v - loop[q]) @ up < -.1) & (cKDTree(loop).query(v)[0] < 1.5) & (cKDTree(p[:-len(f)]).query(v)[0] > .2)
    m.remove_vertices_by_mask(drop); m = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.triangles), process=False); c = m.split(only_watertight=False); return max(c, key=lambda x: x.area) if len(c) else None


def score(pred, gt, n=30000):
    from scipy.spatial import cKDTree
    import trimesh
    np.random.seed(0); a, b = trimesh.sample.sample_surface(pred, n)[0], trimesh.sample.sample_surface(gt, n)[0]; x, y = cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]
    s = dict(chamfer=(x.mean() + y.mean()) / 2, hausdorff=max(x.max(), y.max()), hd95=max(np.percentile(x, 95), np.percentile(y, 95)))
    up = np.sign(gt.vertices[np.abs(gt.vertices[:, 1]).argmax(), 1]); h = b[:, 1] * up; s['occlusal_gt2pred'] = y[h > np.percentile(h, 60)].mean(); return {k: round(float(v), 4) for k, v in s.items()}


def finish(job):
    import trimesh
    key, views, E, out, sc = job; gt = trimesh.load(f'{sc}/{key}/crown.ply', process=False); gt.apply_scale(SIZE); loop = np.asarray(trimesh.load(f'{sc}/{key}/margin.ply', process=False).vertices).reshape(-1, 8, 3).mean(1) * SIZE; m = reconstruct(views, E, loop)
    if m is None: return key, None
    # collapsed: the mesh does not reach the given margin. Uses inputs only, no ground truth. Such cases stay in the means.
    from scipy.spatial import cKDTree
    off = float((cKDTree(trimesh.sample.sample_surface(m, 20000, seed=0)[0]).query(loop)[0] > .5).mean())
    m.export(f'{out}/{key}.ply'); return key, dict(score(m, gt), margin_off=round(off, 3), collapsed=off > .2)


def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('--split', default='test'); A('--mode', default='full', choices=['gt', 'gtocc', 'full']); A('--unet'); A('--vae'); A('--sur'); A('--out', required=True); A('--limit', type=int, default=0)
    A('--base', default=R + '/weights/ldm3d-4c'); A('--cfg', default=R + '/surrounding_diffusion/config/surround_128.json'); A('--render', default=R + '/data/render'); A('--scenes', default=R + '/data/scene'); A('--train', default=R + '/data/train')
    A('--steps', type=int, default=50); A('--guidance', type=float, default=1.0); A('--sur_steps', type=int, default=100); A('--eta', type=float, default=1.0); A('--seed', type=int, default=0); A('--workers', type=int, default=10); a = ap.parse_args()
    it = [json.loads(l) for l in open(f'{a.train}/occlusal_{a.split}.jsonl')]; it = [x for x in it if not x['mirrored']]; it = it[:a.limit] if a.limit else it; keys = [x['key'] for x in it]; os.makedirs(a.out, exist_ok=True); t0 = time.time()
    img = lambda k, n, j: (png(f'{a.train}/images/{k}/{n}-{j}-rgb.png'), png(f'{a.train}/images/{k}/{n}-{j}-depth.png')); E = {k: {int(j): np.array(v) for j, v in json.load(open(f'{a.render}/{k}/cam.json'))['E'].items()} for k in keys}
    occ = Occlusal(a.unet, a.base, a.steps, a.guidance, a.seed, a.vae)(it) if a.mode == 'full' else [img(k, 'crown', 0) for k in keys]; V = {k: {0: o[1]} for k, o in zip(keys, occ)}; print('occlusal', round(time.time() - t0), 's', flush=True)
    if a.mode == 'gt': [V[k].update({j: img(k, 'crown', j)[1] for j in range(1, 7)}) for k in keys]
    else:
        torch.cuda.empty_cache(); S = Surround(a.sur, a.cfg, a.sur_steps, a.eta, a.seed); PC = {k: B.lift(*o, E[k][0], 3) for k, o in zip(keys, occ)}; pan = {k: [] for k in keys[:12]}
        def margin(k, j):
            d = B.exr(glob.glob(f'{a.render}/{k}/margin_{j}_depth_*.exr')[0]); r = png(f'{a.render}/{k}/margin_{j}_rgb.png'); r[d >= 1] = 0; return r, d
        for j in range(1, 7):
            cond = []
            for k in keys:
                r, d = B.warp_view(*PC[k], E[k][j], margin(k, j)); cond.append(np.dstack([cv2.GaussianBlur(r.astype(np.float32), (5, 5), 0, 0), d, *img(k, 'adjacent', j)]).transpose(2, 0, 1))
            for k, y, c in zip(keys, S(cond), cond):
                r, d = clean(y[:3].transpose(1, 2, 0), y[3]); V[k][j] = d; p, q = B.lift(r, d, E[k][j], 1); PC[k] = np.vstack([PC[k][0], p]), np.vstack([PC[k][1], q])
                if k in pan: pan[k].append(np.vstack([c[:3].transpose(1, 2, 0), r, img(k, 'crown', j)[0]]))
        big = lambda x: cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA); rows = [np.hstack([np.vstack([big(img(k, 'adjacent_margin', 0)[0]), big(occ[i][0]), big(img(k, 'crown', 0)[0])])] + pan[k]) for i, k in enumerate(pan)]
        for q in range(0, len(rows), 4): cv2.imwrite(f'{a.out}/panel_{q // 4}.png', (np.vstack(rows[q:q + 4])[..., ::-1] * 255).clip(0, 255).astype(np.uint8))   # rows: condition | predicted | truth
        print('surround', round(time.time() - t0), 's', flush=True)
    with ProcessPoolExecutor(a.workers, multiprocessing.get_context('spawn')) as ex: S_ = dict(ex.map(finish, [(k, V[k], E[k], a.out, a.scenes) for k in keys]))
    meta = {x['key']: x for x in it}; ok = {k: v for k, v in S_.items() if v}; json.dump(dict(args=vars(a), cases={k: dict(v or {}, fdi=meta[k]['fdi'], source=meta[k]['source'], failed=v is None) for k, v in S_.items()}), open(f'{a.out}/metrics.json', 'w'), indent=0)
    def show(name, ks):
        if ks: print(f'{name:16s} n={len(ks):3d} ' + ' '.join(f'{m}={np.mean([ok[k][m] for k in ks]):.3f}(med {np.median([ok[k][m] for k in ks]):.3f})' for m in ('chamfer', 'hd95', 'hausdorff', 'occlusal_gt2pred')))
    print('failed', [k for k, v in S_.items() if not v], 'collapsed (kept in the means)', [k for k in ok if ok[k]['collapsed']]); show(a.mode, list(ok)); [show(s, [k for k in ok if meta[k]['source'] == s]) for s in sorted({m['source'] for m in meta.values()})]
    [show(n, [k for k in ok if meta[k]['fdi'] % 10 in r]) for n, r in (('premolar', (4, 5)), ('molar', (6, 7, 8)))]; print('total', round(time.time() - t0), 's')


if __name__ == '__main__': main()

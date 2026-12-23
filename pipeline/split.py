"""HOST. Patient-level 80/10/10 split over usable scenes. Existing assignments are never changed when data is added."""
import collections, json, os, random
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'); p = R + '/split.json'
rep = json.load(open(R + '/scene_report.json')); ok = [k for k, s in rep.items() if s == 'ok']
M = {k: json.load(open(f'{R}/scene/{k}/meta.json')) for k in ok}; old = json.load(open(p)) if os.path.exists(p) else {}
g = collections.defaultdict(list); [g[M[k]['group']].append(k) for k in ok]; fixed = {}
for x, ks in g.items():
    for k in ks:
        if k in old: fixed[x] = old[k]
rng = random.Random(20261223)
for src in sorted({m['source'] for m in M.values()}):
    new = sorted(x for x, ks in g.items() if x not in fixed and M[ks[0]]['source'] == src); rng.shuffle(new); n = len(new)
    for i, x in enumerate(new): fixed[x] = 'val' if i < round(.1 * n) else 'test' if i < round(.2 * n) else 'train'
s = {k: fixed[x] for x, ks in g.items() for k in ks}; json.dump(s, open(p, 'w'), indent=0, sort_keys=True)
print(collections.Counter(s.values()), 'groups', len(g)); print({q: dict(sorted(collections.Counter(M[k]['fdi'] for k in s if s[k] == q).items())) for q in ('val', 'test')})

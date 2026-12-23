"""HOST ONLY. Re-derive patient groups in the private mapping (IDs never change) and copy them into every meta.json.

Prints counts only. Similar-name pairs are merged as well: a wrong merge only costs a little split balance, a missed one
leaks a patient from train to test. The pair list for a human check stays in ~/.dentalgen_private/.
"""
import collections, csv, difflib, glob, importlib.util, json, os, re, unicodedata
H = os.path.dirname(os.path.abspath(__file__)); _s = importlib.util.spec_from_file_location('anon', H + '/01_anonymize.py'); A = importlib.util.module_from_spec(_s); _s.loader.exec_module(A)
DROP = {'remake', 're', 'copy', 'redo', 'new', 'final', 'crown', 'cr', 'bridge', 'inlay', 'case', 'mr', 'ms', 'mrs', 'dr', 'test', 'order', 'scan', 'design', 'tooth', 'zir', 'zirconia', 'upper', 'lower'}


def key(folder):
    t = re.findall(r'[^\W\d_]+', unicodedata.normalize('NFC', folder).lower()); t = sorted(x for x in t if x not in DROP and len(x) > 1)
    return ' '.join(t)


def main():
    path = os.path.join(A.PRIV, 'mapping.csv'); rows = list(csv.DictReader(open(path, encoding='utf-8'))); parent = {}
    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a: a = parent[a]
        return a
    # Start from the first grouping every time, so a rule change here can also undo merges.
    first_g = {c['id']: c['group'] for c in json.load(open(A.OUT + '/report_0000_638.json'))}; base = max(int(g[1:]) for g in first_g.values()); extra = {}; K = {}
    for r in rows:   # folders of the additional set are a fixed phrase plus a serial number: the number is the identity
        r['group'] = first_g.get(r['id']) or extra.setdefault(re.sub(r'_[^_]*$', '', r['folder']).strip().lower(), f'G{base + len(extra) + 1:04d}')
    before = len({r['group'] for r in rows})
    for r in rows:
        ks = ['g:' + r['group']]; k = key(r['folder']) if r['id'] in first_g else ''; K[r['id']] = k
        if len(k) >= 4: ks.append('n:' + k)
        for x in ks: parent[find(x)] = find('i:' + r['id'])
    # identical geometry (same crown or same jaw scan) in two cases is the same patient
    sig = collections.defaultdict(set)
    for p in glob.glob(A.REPO + '/data/anon/C*/*/seg.npz'):
        d = os.path.dirname(p)
        for n in ('crown_full', 'jaw_prep', 'jaw_opposite'):
            head = open(f'{d}/{n}.ply', 'rb').read(600).split(b'end_header')[0]; nv, nf = re.findall(rb'element (?:vertex|face) (\d+)', head)[:2]
            sig[n, nv, nf].add(d.split('/')[-2])
    geo = 0
    for (n, nv, nf), ids in sig.items():
        ids = sorted(ids)
        for b in ids[1:]:
            if find('i:' + ids[0]) != find('i:' + b): geo += 1; parent[find('i:' + ids[0])] = find('i:' + b)
    names = sorted({k for k in K.values() if len(k) >= 6}); near = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if abs(len(a) - len(b)) <= 2 and difflib.SequenceMatcher(None, a, b).ratio() >= .9: near.append((a, b)); parent[find('n:' + a)] = find('n:' + b)
    first = {}
    for r in sorted(rows, key=lambda r: r['id']): first.setdefault(find('i:' + r['id']), r['group'])
    for r in rows: r['group'] = first[find('i:' + r['id'])]
    tmp = path + '.tmp'
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, ['id', 'group', 'set', 'folder']); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)
    q = os.path.join(A.PRIV, 'similar_names.csv')
    with open(os.open(q, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', encoding='utf-8') as f: csv.writer(f).writerows(near)
    g = {r['id']: r['group'] for r in rows}; n = 0
    for p in glob.glob(A.REPO + '/data/anon*/C*/*/meta.json') + glob.glob(A.REPO + '/data/scene/*/meta.json'):
        m = json.load(open(p)); i = m.get('id') or m['key'].split('_')[0]
        if m['group'] != g[i]: m['group'] = g[i]; json.dump(m, open(p, 'w')); n += 1
    c = collections.Counter(collections.Counter(r['group'] for r in rows).values())
    print('cases', len(rows), 'groups', before, '->', len(set(g.values())), 'group sizes', dict(sorted(c.items())), '| empty name keys', sum(len(K[i]) < 4 for i in first_g),
          '| merged by geometry', geo, '| similar-name pairs', len(near), '| meta updated', n)


if __name__ == '__main__':
    try: main()
    except Exception as e: raise SystemExit('regroup failed: ' + type(e).__name__)   # messages may contain names

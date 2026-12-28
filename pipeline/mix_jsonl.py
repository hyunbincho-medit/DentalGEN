"""Server. Occlusal training list = all CrownFusion rows (with mirrored copies) + our training rows repeated, so our teeth stay about a fifth of it."""
import json, sys
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4; F = 'data/crownfusion/train/'
a = open(F + 'occlusal_train.jsonl').read().splitlines(); b = open('data/train/occlusal_train.jsonl').read().splitlines()
open(F + 'occlusal_mix.jsonl', 'w').write('\n'.join(a + b * n) + '\n'); print(len(a), len(b), 'x', n, len(a) + n * len(b), set(json.loads(x)['source'] for x in a + b))

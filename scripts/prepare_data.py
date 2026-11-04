"""Prepare pinned GSM8K/SVAMP data. Usage: python3 scripts/prepare_data.py /tmp/m1-data"""
import hashlib
import json
import random
import re
import sys
import tarfile
import unicodedata
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
versions = {'gsm8k': ('openai/grade-school-math', '3101c7d5072418e28b9008a6636bde82a006892c'), 'svamp': ('arkilpatel/SVAMP', '78e727689e1c1bebfc4be39c446898e8e10b0518')}
manifest = {'seed': 5300, 'sources': {}, 'removed_train_test_overlap': 0}
def fetch(dataset, path):
    repo, revision = versions[dataset]
    url = f'https://raw.githubusercontent.com/{repo}/{revision}/{path}'
    raw = urlopen(url, timeout=90).read()
    manifest['sources'][dataset + '/' + path] = {'url': url, 'revision': revision, 'sha256': hashlib.sha256(raw).hexdigest()}
    return raw.decode('utf-8')
def key(row):
    return ' '.join(unicodedata.normalize('NFKC', row['question']).casefold().split())
def number(value):
    value = str(value).replace(',', '').strip()
    assert Decimal(value).is_finite(), value
    return value
rows = {}
for split in ('train', 'test'):
    raw = fetch('gsm8k', f'grade_school_math/data/{split}.jsonl')
    rows[split] = [{'id': f'gsm8k-{split}-{i:05d}', 'source': 'gsm8k', 'question': r['question'], 'answer': number(r['answer'].rsplit('####', 1)[1])} for i, r in enumerate(map(json.loads, raw.splitlines()))]
test_keys = {key(r) for r in rows['test']}
groups = {}
for row in rows['train']:
    if key(row) in test_keys:
        manifest['removed_train_test_overlap'] += 1
    else:
        groups.setdefault(key(row), []).append(row)
keys = sorted(groups)
random.Random(5300).shuffle(keys)
dev_keys = set(keys[:round(len(keys) * .1)])
train = [r for k in keys if k not in dev_keys for r in groups[k]]
dev = [r for k in keys if k in dev_keys for r in groups[k]]
svamp = json.loads(fetch('svamp', 'SVAMP.json'))
transfer = [{'id': 'svamp-' + str(r['ID']), 'source': 'svamp', 'question': (r['Body'].strip() + ' ' + r['Question'].strip()), 'answer': number(r['Answer'])} for r in svamp]
splits = {'train': train, 'dev': dev, 'test': rows['test'], 'transfer': transfer}
for name, data in splits.items():
    assert len({r['id'] for r in data}) == len(data)
    for r in data:
        assert r['question'].strip()
        number(r['answer'])
    (out / (name + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in data))
for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
    assert not ({key(r) for r in splits[a]} & {key(r) for r in splits[b]})
manifest['counts'] = {k: len(v) for k, v in splits.items()}
manifest['transfer_overlap'] = {k: len({key(r) for r in transfer} & {key(r) for r in v}) for k, v in splits.items() if k != 'transfer'}
manifest['within_split_duplicate_questions'] = {k: len(v) - len({key(r) for r in v}) for k, v in splits.items()}
for dataset in versions:
    (out / (dataset + '-LICENSE')).write_text(fetch(dataset, 'LICENSE'))
manifest['files'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.name != 'manifest.json'}
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
with tarfile.open(out.parent / 'data.tar.gz', 'w:gz') as archive:
    archive.add(out, arcname='data')
print(json.dumps(manifest, indent=2))

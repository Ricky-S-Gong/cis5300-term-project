"""Collect GSM8K and SVAMP, create fixed splits, and package the data.

Run from the repository root:
    python3 src/data/prepare_data.py /tmp/cis5300-m1/data
"""

import hashlib
import json
import random
import sys
import tarfile
import unicodedata
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

# Pin source versions so rerunning the script uses the same original examples.
versions = {
    'gsm8k': (
        'openai/grade-school-math',
        '3101c7d5072418e28b9008a6636bde82a006892c',
    ),
    'svamp': (
        'arkilpatel/SVAMP',
        '78e727689e1c1bebfc4be39c446898e8e10b0518',
    ),
}
manifest = {'seed': 5300, 'sources': {}, 'removed_train_test_overlap': 0}


def fetch(dataset, path):
    """Download a source file and record its version and content checksum."""
    repo, revision = versions[dataset]
    url = f'https://raw.githubusercontent.com/{repo}/{revision}/{path}'
    raw = urlopen(url, timeout=90).read()
    manifest['sources'][dataset + '/' + path] = {
        'url': url,
        'revision': revision,
        'sha256': hashlib.sha256(raw).hexdigest(),
    }
    return raw.decode('utf-8')


def key(row):
    """Normalize question text for grouping and overlap checks."""
    return ' '.join(
        unicodedata.normalize('NFKC', row['question']).casefold().split()
    )


def number(value):
    """Validate a numeric answer while keeping its decimal text representation."""
    value = str(value).replace(',', '').strip()
    assert Decimal(value).is_finite(), value
    return value


# 1. Read GSM8K's official splits and extract the final answer after ####.
rows = {}
for split in ('train', 'test'):
    raw = fetch('gsm8k', f'grade_school_math/data/{split}.jsonl')
    rows[split] = [
        {
            'id': f'gsm8k-{split}-{i:05d}',
            'source': 'gsm8k',
            'question': r['question'],
            'answer': number(r['answer'].rsplit('####', 1)[1]),
        }
        for i, r in enumerate(map(json.loads, raw.splitlines()))
    ]

# 2. Keep official test membership intact; exclude any matching training questions.
test_keys = {key(r) for r in rows['test']}
groups = {}
for row in rows['train']:
    if key(row) in test_keys:
        manifest['removed_train_test_overlap'] += 1
    else:
        groups.setdefault(key(row), []).append(row)

# Split question groups so matching questions cannot land in both train and dev.
keys = sorted(groups)
random.Random(5300).shuffle(keys)
dev_keys = set(keys[:round(len(keys) * .1)])
train = [r for k in keys if k not in dev_keys for r in groups[k]]
dev = [r for k in keys if k in dev_keys for r in groups[k]]

# 3. Convert all SVAMP examples into a separate transfer evaluation set.
svamp = json.loads(fetch('svamp', 'SVAMP.json'))
transfer = [
    {
        'id': 'svamp-' + str(r['ID']),
        'source': 'svamp',
        'question': r['Body'].strip() + ' ' + r['Question'].strip(),
        'answer': number(r['Answer']),
    }
    for r in svamp
]
splits = {
    'train': train,
    'dev': dev,
    'test': rows['test'],
    'transfer': transfer,
}

# 4. Validate the records and save one JSON object per line for each split.
for name, data in splits.items():
    assert len({r['id'] for r in data}) == len(data)
    for r in data:
        assert r['question'].strip()
        number(r['answer'])
    (out / (name + '.jsonl')).write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in data)
    )

# Fail if GSM8K splits overlap; record transfer overlap and duplicates for review.
for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
    assert not ({key(r) for r in splits[a]} & {key(r) for r in splits[b]})

manifest['counts'] = {k: len(v) for k, v in splits.items()}
manifest['transfer_overlap'] = {
    k: len({key(r) for r in transfer} & {key(r) for r in v})
    for k, v in splits.items()
    if k != 'transfer'
}
manifest['within_split_duplicate_questions'] = {
    k: len(v) - len({key(r) for r in v})
    for k, v in splits.items()
}

# 5. Include source licenses and checksums so the collection can be audited.
for dataset in versions:
    (out / (dataset + '-LICENSE')).write_text(fetch(dataset, 'LICENSE'))

manifest['files'] = {
    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(out.iterdir())
    if p.is_file() and p.name != 'manifest.json'
}
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

# Package the data directory in the gzipped tar format required for Milestone 1.
with tarfile.open(out.parent / 'data.tar.gz', 'w:gz') as archive:
    archive.add(out, arcname='data')

print(json.dumps(manifest, indent=2))

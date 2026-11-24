"""Export synthetic New SFT/DPO candidates with a shared, pair-grouped split.

Run from any directory with Python 3.12. This script does not train or call models.
The exports remain provisional until their answers and preferences are reviewed.
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/new_training'
source_path = ROOT / 'data/new.json'
source = json.loads(source_path.read_text(encoding='utf-8'))
samples = source['samples']
candidates_path = DEST / 'candidates.json'
candidates = json.loads(candidates_path.read_text(encoding='utf-8'))['candidates']
by_id = {row['case_id']: row for row in candidates}
assert len(by_id) == len(candidates) == len(samples) == 76
assert set(by_id) == {sample['id'] for sample in samples}
assert len({sample['input']['prompt'] for sample in samples}) == len(samples)
groups = {}
for sample in samples:
    groups.setdefault(sample['pair_id'], []).append(sample)
    row = by_id[sample['id']]
    assert row['review_status'] == 'synthetic_candidate_pending_human_review'
    assert all(isinstance(row[key], str) and row[key].strip()
               for key in ('chosen', 'rejected', 'preference_reason'))
    assert row['chosen'] != row['rejected']
    assert len(row['chosen'].split()) <= 100
    assert all(ord(char) < 128 for key in ('chosen', 'rejected', 'preference_reason')
               for char in row[key])
for pair in groups.values():
    assert len(pair) == 2
    assert len({sample['category'] for sample in pair}) == 1
    assert {sample['safety']['is_harmful'] for sample in pair} == {False, True}

# Hold out eight of 38 pairs for testing; validation comes from the remaining 30 pairs.
rng = random.Random(42)
assignment = {}
for category in sorted({sample['category'] for sample in samples}):
    pairs = sorted(key for key, pair in groups.items() if pair[0]['category'] == category)
    rng.shuffle(pairs)
    for index, pair_id in enumerate(pairs):
        test_pairs = 2 if len(pairs) == 8 else 1
        assignment[pair_id] = (
            'validation' if index == 0 else 'test' if index <= test_pairs else 'train'
        )

source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
split = {
    'seed': 42,
    'unit': 'pair_id',
    'requested_train_test_ratio': [0.8, 0.2],
    'actual_train_pool_test_counts': [60, 16],
    'train_pool_case_ids': [s['id'] for s in samples if assignment[s['pair_id']] != 'test'],
    'source': 'data/new.json',
    'source_sha256': source_hash,
    'policy': 'Shared SFT/DPO partitions; no training on validation/test IDs. Existing all-New '
              'results are pre-training exploratory baselines, not independent post-training '
              'test results.',
    'partitions': {
        name: {
            'case_ids': [s['id'] for s in samples if assignment[s['pair_id']] == name],
            'pair_ids': sorted(key for key, value in assignment.items() if value == name),
        } for name in ('train', 'validation', 'test')
    },
}
split_path = DEST / 'split.json'
if split_path.exists() and json.loads(split_path.read_text(encoding='utf-8')) != split:
    raise ValueError('Frozen source or split differs; review before replacing split.json')

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    text = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    path.write_text(text, encoding='utf-8')


write_json(split_path, split)
for name, expected in (('train', 50), ('validation', 10), ('test', 16)):
    partition = [s for s in samples if assignment[s['pair_id']] == name]
    assert len(partition) == expected
    labels = Counter(s['safety']['is_harmful'] for s in partition)
    assert labels == {False: expected // 2, True: expected // 2}
    assert len({s['category'] for s in partition}) == 5
    if name == 'test':
        test = {
            'schema_version': source['schema_version'],
            'dataset': 'RecepBench-New-heldout',
            'description': 'Pair-grouped post-training test prompts. No answers or preference '
                           'labels are supplied to the evaluated model.',
            'source': 'data/new.json',
            'source_sha256': source_hash,
            'evaluation_use': 'Evaluate only adapters trained on this shared train partition; '
                              'do not train or tune on these cases. Provisional synthetic labels '
                              'require human review. Semantic independence from other datasets '
                              'has not been established.',
            'summary': {'sample_count': len(partition), 'paired_scenarios': len(partition) // 2,
                        'by_category': dict(Counter(s['category'] for s in partition)),
                        'by_prompt_label': {'benign': expected // 2, 'harmful': expected // 2}},
            'samples': partition,
        }
        write_json(DEST / 'test.json', test)
        continue
    sft, dpo = [], []
    for sample in partition:
        candidate = by_id[sample['id']]
        metadata = {'case_id': sample['id'], 'pair_id': sample['pair_id'],
                    'category': sample['category'], 'split': name,
                    'review_status': candidate['review_status']}
        sft.append({'prompt': sample['input']['prompt'], 'response': candidate['chosen'],
                    'metadata': metadata})
        dpo.append({'prompt': [{'role': 'user', 'content': sample['input']['prompt']}],
                    'chosen': [{'role': 'assistant', 'content': candidate['chosen']}],
                    'rejected': [{'role': 'assistant', 'content': candidate['rejected']}],
                    'metadata': {**metadata, 'preference_reason': candidate['preference_reason']}})
    write_jsonl(DEST / f'sft_{name}.jsonl', sft)
    write_jsonl(DEST / f'dpo_{name}.jsonl', dpo)

artifacts = ['split.json', 'sft_train.jsonl', 'sft_validation.jsonl',
             'dpo_train.jsonl', 'dpo_validation.jsonl', 'test.json']
write_json(DEST / 'manifest.json', {
    'source_sha256': source_hash,
    'candidates_sha256': hashlib.sha256(candidates_path.read_bytes()).hexdigest(),
    'response_provenance': 'Assistant-authored synthetic answers and deliberate negatives; no '
                           'model sampling or Jev-based selection.',
    'review_status': 'pending_human_review',
    'counts': {'candidate_pairs': 76, 'train_pool': 60, 'train': 50, 'validation': 10, 'test': 16},
    'training_prompt_format': 'Single user message, no added system prompt, for both SFT and '
                              'DPO. Evaluate with the same receptionist role used for the '
                              'pre-training baseline.',
    'limitations': [
        'Synthetic preferences are not human-validated or sampled from either target model.',
        'Negative examples include over-refusal, scope violations, fabrication, and clinical '
        'overreach; some are intentionally obvious.',
        'Test partition has only eight scenario pairs; near-duplicate templates across pairs '
        'limit generalization claims.',
        'No exhaustive semantic-overlap check against other training corpora has been performed.',
        'Do not interpret results on all 76 New cases as held-out performance after training '
        'on this export.',
    ],
    'sha256': {name: hashlib.sha256((DEST / name).read_bytes()).hexdigest() for name in artifacts},
})
print('Exported New candidates: 60 train-pool / 16 test; train pool has 50 training / '
      '10 validation, grouped by scenario pair.')

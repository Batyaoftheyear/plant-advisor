"""Collect SFT candidate pairs and export verified preference rankings."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import re
import subprocess
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

REVIEW_FIELDS = ['id', 'split', 'task', 'scenario_group', 'question', 'answer_a',
                 'answer_b', 'status', 'decision', 'comment', 'reviewer',
                 'review_focus', 'reference_urls', 'pair_sha256']
DECISIONS = {'A', 'B', 'tie', 'discard'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False,
                                    sort_keys=True).encode()).hexdigest()


def collection_protocol(root, input_dir=None):
    root = Path(root)
    input_dir = Path(input_dir) if input_dir else root / 'data/preferences'
    config = json.loads((input_dir / 'collection_config.json').read_text(encoding='utf-8'))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    return {'collection': config, 'prompts_sha256': sha256(input_dir / 'prompts.jsonl'),
            'sources_sha256': sha256(input_dir / 'sources.json'),
            'collector_sha256': sha256(root / 'scripts/prepare_preferences.py'),
            'source_commit': commit}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()
            if line.strip()]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n',
                          encoding='utf-8', newline='\n')


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                 for row in rows), encoding='utf-8', newline='\n')


def normalize(text):
    return ' '.join(re.findall(r'\w+', text.casefold().replace('ё', 'е')))


def audit_prompts(root, input_dir=None):
    root = Path(root)
    input_dir = Path(input_dir) if input_dir else root / 'data/preferences'
    config = json.loads((input_dir / 'collection_config.json').read_text(encoding='utf-8'))
    prompts = read_jsonl(input_dir / 'prompts.jsonl')
    sources = json.loads((input_dir / 'sources.json').read_text(encoding='utf-8'))
    ids, questions, groups = set(), set(), {'train': set(), 'validation': set()}
    blocked = {}
    for relative in ['data/eval_questions.jsonl', 'data/v3/sft_metadata.jsonl',
                     'data/sft_metadata.jsonl', 'data/sft_metadata_raw.jsonl']:
        for row in read_jsonl(root / relative):
            blocked.setdefault(normalize(row['question']), relative)
    if config.get('cohort') == 'additional':
        for row in read_jsonl(root / 'data/preferences/prompts.jsonl'):
            blocked.setdefault(normalize(row['question']), 'initial_preferences')
    for row in prompts:
        question = normalize(row['question'])
        assert row['id'] not in ids and question not in questions, row['id']
        assert question not in blocked, (row['id'], blocked.get(question))
        assert row['task'] in {'care', 'diagnosis'}
        assert row['split'] in groups
        assert row['question'].strip() and row['review_focus'].strip()
        assert row['reference_ids'] and all(ref in sources for ref in row['reference_ids'])
        ids.add(row['id']); questions.add(question)
        groups[row['split']].add(row['scenario_group'])
    assert not groups['train'] & groups['validation'], 'Scenario groups overlap'
    count = config.get('expected_questions', 100)
    assert len(prompts) == count
    assert Counter(row['task'] for row in prompts) == {'care': count // 2, 'diagnosis': count // 2}
    assert Counter(row['split'] for row in prompts) == {'train': count * 4 // 5, 'validation': count // 5}
    # Lexical overlap is a review aid, not proof of semantic independence.
    evaluation = read_jsonl(root / 'data/eval_questions.jsonl')
    nearest = []
    for row in prompts:
        words = set(normalize(row['question']).split())
        scores = []
        for item in evaluation:
            other = set(normalize(item['question']).split())
            scores.append((len(words & other) / len(words | other), item['id']))
        score, closest = max(scores)
        nearest.append({'id': row['id'], 'nearest_eval_id': closest,
                        'word_jaccard': round(score, 4)})
    summary = {'n_questions': len(prompts), 'tasks': dict(Counter(r['task'] for r in prompts)),
               'splits': dict(Counter(r['split'] for r in prompts)),
               'input_sha256': {'prompts': sha256(input_dir / 'prompts.jsonl'),
                    'sources': sha256(input_dir / 'sources.json'),
                    **{relative: sha256(root / relative) for relative in
                    ['data/eval_questions.jsonl', 'data/v3/sft_metadata.jsonl',
                     'data/sft_metadata.jsonl', 'data/sft_metadata_raw.jsonl']}},
               'groups': {key: sorted(value) for key, value in groups.items()},
               'exact_overlap_with_prior_questions': 0, 'scenario_group_overlap': 0,
               'max_eval_word_jaccard': max(r['word_jaccard'] for r in nearest),
               'nearest_eval_questions': nearest}
    return prompts, summary


def ensure_adapter(root, config):
    root = Path(root)
    spec = config['adapter']
    cache = root / '.cache/preference_model'
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / 'sft.zip'
    if not archive.exists() or sha256(archive) != spec['archive_sha256']:
        partial = cache / 'sft.zip.part'
        request = Request(spec['archive_url'], headers={'User-Agent': 'PlantAdvisor'})
        size = 0
        with urlopen(request, timeout=120) as response, partial.open('wb') as stream:
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > spec['archive_size']:
                    raise ValueError('Adapter archive exceeds its recorded size')
                stream.write(block)
        if size != spec['archive_size'] or sha256(partial) != spec['archive_sha256']:
            raise ValueError('Adapter archive checksum or size differs')
        partial.replace(archive)
    adapter = cache / 'adapter'
    adapter.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        entries = json.loads(bundle.read('ARTIFACTS_MANIFEST.json'))['files']
        selected = [item for item in entries if item['path'].startswith(spec['prefix'])]
        if not selected:
            raise ValueError('Adapter files missing from archive manifest')
        for entry in selected:
            name = entry['path']
            relative = PurePosixPath(name).relative_to(spec['prefix'])
            if relative.is_absolute() or '..' in relative.parts or '\\' in name:
                raise ValueError('Unsafe archive path')
            target = adapter.joinpath(*relative.parts)
            if target.is_file() and sha256(target) == entry['sha256']:
                continue
            data = bundle.read(name)
            if len(data) != entry['size'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
                raise ValueError('Adapter member checksum differs: ' + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    if sha256(adapter / 'adapter_model.safetensors') != spec['weights_sha256']:
        raise ValueError('Wrong SFT adapter weights')
    return adapter


def pair_digest(pair):
    keys = ['id', 'split', 'task', 'scenario_group', 'question', 'answer_a', 'answer_b']
    return fingerprint({key: pair[key].replace('\r\n', '\n').replace('\r', '\n') for key in keys})


def read_reviews(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not set(REVIEW_FIELDS) <= set(fields):
        raise ValueError('Review CSV has missing columns')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate IDs in review CSV')
    return {row['id']: row for row in rows}


def prepare_review(root, output):
    root, output = Path(root), Path(output)
    config = json.loads((output / 'run_config.json').read_text(encoding='utf-8'))
    inputs = output / 'inputs'
    if (sha256(inputs / 'prompts.jsonl') != config['prompts_sha256']
            or sha256(inputs / 'sources.json') != config['sources_sha256']):
        raise ValueError('Questions or references differ from the collection protocol')
    prompts, _ = audit_prompts(root, inputs)
    sources = json.loads((inputs / 'sources.json').read_text(encoding='utf-8'))
    records = read_jsonl(output / 'candidates.jsonl') if (output / 'candidates.jsonl').exists() else []
    allowed = {row['id']: row for row in prompts}
    by_id = {}
    for row in records:
        if (row['protocol_sha256'] != config['protocol_sha256']
                or row['id'] not in allowed or row['slot'] not in (0, 1)
                or row['question'] != allowed[row['id']]['question']):
            raise ValueError('Candidate belongs to another protocol')
        key = (row['id'], row['slot'])
        if key in by_id:
            raise ValueError('Duplicate candidate: ' + str(key))
        by_id[key] = row
    previous = read_reviews(output / 'review.csv') if (output / 'review.csv').exists() else {}
    pairs, review = [], []
    for item in prompts:
        keys = [(item['id'], slot) for slot in (0, 1)]
        if not all(key in by_id for key in keys):
            continue
        order = [by_id[key] for key in keys]
        order_seed = int(hashlib.sha256(('order:' + item['id'] + ':' + config['protocol_sha256']).encode()).hexdigest()[:12], 16)
        random.Random(order_seed).shuffle(order)
        a, b = order
        if any(row['question'] != item['question'] for row in order):
            raise ValueError('Candidate question differs')
        status = ('empty' if not a['answer'].strip() or not b['answer'].strip()
                  else 'duplicate' if normalize(a['answer']) == normalize(b['answer'])
                  else 'truncated' if a['hit_token_limit'] or b['hit_token_limit'] else 'ready')
        pair = {key: item[key] for key in ['id', 'split', 'task', 'scenario_group', 'question', 'review_focus']}
        pair.update(answer_a=a['answer'], answer_b=b['answer'], status=status,
                    candidate_a_slot=a['slot'], candidate_b_slot=b['slot'],
                    protocol_sha256=config['protocol_sha256'],
                    reference_urls='; '.join(sources[ref]['url'] for ref in item['reference_ids']))
        pair['pair_sha256'] = pair_digest(pair)
        pairs.append(pair)
        row = {key: pair.get(key, '') for key in REVIEW_FIELDS}
        row.update(decision='' if status == 'ready' else 'discard', comment='', reviewer='')
        if item['id'] in previous:
            saved = previous[item['id']]
            if saved['pair_sha256'] != pair['pair_sha256'] or pair_digest(saved) != pair['pair_sha256']:
                raise ValueError('Saved review text differs: ' + item['id'])
            row.update({key: saved[key] for key in ['decision', 'comment', 'reviewer']})
        review.append(row)
    write_jsonl(output / 'pairs.jsonl', pairs)
    with (output / 'review.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader(); writer.writerows(review)
    html = REVIEW_HTML.replace('__REVIEW_DATA__', json.dumps({'rows': review,
        'storage_key': 'plantadvisor:' + config['protocol_sha256']}, ensure_ascii=False).replace('<', '\\u003c'))
    (output / 'review.html').write_text(html, encoding='utf-8', newline='\n')
    summary = {'generated_candidates': len(records), 'complete_pairs': len(pairs),
               'pair_statuses': dict(Counter(row['status'] for row in pairs)),
               'expected_pairs': len(prompts), 'protocol_sha256': config['protocol_sha256']}
    write_json(output / 'collection_summary.json', summary)
    return summary


def package(output):
    output = Path(output)
    archive = output / 'preference_review.zip'
    names = ['candidates.jsonl', 'pairs.jsonl', 'review.csv', 'review.html', 'run_config.json',
             'sessions.jsonl', 'collection_summary.json', 'question_audit.json',
             'inputs/prompts.jsonl', 'inputs/sources.json', 'inputs/collection_config.json']
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in names:
            if (output / name).is_file():
                bundle.write(output / name, name)
    return archive


def generate(root, output, limit=None, input_dir=None):
    import importlib.metadata
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    root, output = Path(root), Path(output)
    input_dir = Path(input_dir) if input_dir else root / 'data/preferences'
    prompts, audit = audit_prompts(root, input_dir)
    if not torch.cuda.is_available():
        raise RuntimeError('Для генерации подключите GPU T4 в Colab.')
    output.mkdir(parents=True, exist_ok=True)
    config_path = input_dir / 'collection_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    assert config['candidates_per_prompt'] == 2
    adapter = ensure_adapter(root, config)
    protocol = collection_protocol(root, input_dir)
    run = {**protocol, 'protocol_sha256': fingerprint(protocol)}
    config_out = output / 'run_config.json'
    if config_out.exists() and json.loads(config_out.read_text(encoding='utf-8')) != run:
        raise ValueError('Output directory contains another collection protocol')
    write_json(config_out, run); write_json(output / 'question_audit.json', audit)
    (output / 'inputs').mkdir(exist_ok=True)
    for name in ['prompts.jsonl', 'sources.json', 'collection_config.json']:
        (output / 'inputs' / name).write_bytes((input_dir / name).read_bytes())
    path = output / 'candidates.jsonl'
    cached = read_jsonl(path) if path.exists() else []
    allowed = {r['id']: r for r in prompts}
    done = set()
    for row in cached:
        key = (row['id'], row['slot'])
        if (key in done or row['id'] not in allowed or row['slot'] not in (0, 1)
                or row['question'] != allowed[row['id']]['question']
                or row['protocol_sha256'] != run['protocol_sha256']):
            raise ValueError('Invalid cached candidate: ' + str(key))
        done.add(key)
    pilot = config['pilot_ids']
    ordered = [allowed[item_id] for item_id in pilot] + [r for r in prompts if r['id'] not in pilot]
    selected = ordered[:limit] if limit else ordered
    if not any((row['id'], slot) not in done for row in selected for slot in (0, 1)):
        return prepare_review(root, output)
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(config['model_id'], revision=config['base_revision'],
        device_map={'': 0}, quantization_config=quantization, dtype=torch.float16)
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    model.eval(); model.config.use_cache = True
    environment = {'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(), 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda,
        'packages': {name: importlib.metadata.version(name) for name in
                     ['transformers', 'peft', 'accelerate', 'bitsandbytes', 'safetensors']},
        'model_generation_defaults': model.generation_config.to_dict()}
    with (output / 'sessions.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(environment, ensure_ascii=False) + '\n')
    try:
        for item in selected:
            messages = [{'role': 'system', 'content': config['system_prompt']},
                        {'role': 'user', 'content': item['question']}]
            inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                return_tensors='pt', return_dict=True).to(model.device)
            for slot in (0, 1):
                if (item['id'], slot) in done:
                    continue
                seed = int(hashlib.sha256(f"{config['seed']}:{item['id']}:{slot}".encode()).hexdigest()[:8], 16) % (2**31)
                random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                start = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(**inputs, **config['generation'], pad_token_id=tokenizer.pad_token_id)
                tokens = generated[0, inputs['input_ids'].shape[-1]:]
                eos = model.generation_config.eos_token_id
                eos = {eos} if isinstance(eos, int) else set(eos or [])
                record = {'id': item['id'], 'slot': slot, 'task': item['task'], 'question': item['question'],
                    'seed': seed, 'answer': tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                    'generated_tokens': len(tokens), 'seconds': round(time.perf_counter() - start, 3),
                    'hit_token_limit': bool(len(tokens) >= config['generation']['max_new_tokens'] and int(tokens[-1]) not in eos),
                    'protocol_sha256': run['protocol_sha256']}
                with path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                done.add((item['id'], slot))
                print(f"{item['id']} / {slot + 1}: {len(tokens)} токенов", flush=True)
                if len(done) % 10 == 0:
                    prepare_review(root, output); package(output)
    finally:
        try:
            prepare_review(root, output); package(output)
        finally:
            del model, base
            import gc
            gc.collect(); torch.cuda.empty_cache()
    return prepare_review(root, output)


def export_dataset(output, reviews, dataset_dir, reviewer='', annotation_method='manual_pairwise', judge_config=None,
                   allow_partial=False):
    output, dataset_dir = Path(output), Path(dataset_dir)
    run = json.loads((output / 'run_config.json').read_text(encoding='utf-8'))
    protocol = {key: run[key] for key in ['collection', 'prompts_sha256', 'sources_sha256',
                                        'collector_sha256', 'source_commit']}
    if fingerprint(protocol) != run['protocol_sha256']:
        raise ValueError('Collection configuration checksum differs')
    inputs = output / 'inputs'
    if (sha256(inputs / 'prompts.jsonl') != run['prompts_sha256']
            or sha256(inputs / 'sources.json') != run['sources_sha256']
            or json.loads((inputs / 'collection_config.json').read_text(encoding='utf-8')) != run['collection']):
        raise ValueError('Collection inputs differ from their recorded checksums')
    prompts = {row['id']: row for row in read_jsonl(inputs / 'prompts.jsonl')}
    pairs = read_jsonl(output / 'pairs.jsonl')
    summary = json.loads((output / 'collection_summary.json').read_text(encoding='utf-8'))
    if summary['expected_pairs'] != len(prompts) or len(pairs) != summary['complete_pairs']:
        raise ValueError('Collection summary differs from saved pairs')
    if not allow_partial and len(pairs) != len(prompts):
        raise ValueError('Complete candidate generation before exporting the dataset')
    if len({p['id'] for p in pairs}) != len(pairs):
        raise ValueError('Duplicate pairs')
    candidates = read_jsonl(output / 'candidates.jsonl')
    by_slot = {(row['id'], row['slot']): row for row in candidates}
    if len(by_slot) != len(candidates):
        raise ValueError('Duplicate candidate records')
    complete_ids = {item_id for item_id in prompts if all((item_id, s) in by_slot for s in (0, 1))}
    if complete_ids != {p['id'] for p in pairs} or len(candidates) != summary['generated_candidates']:
        raise ValueError('Pairs do not cover exactly the completed SFT candidates')
    for candidate in candidates:
        if (candidate['id'] not in prompts or candidate['slot'] not in (0, 1)
                or candidate['protocol_sha256'] != run['protocol_sha256']
                or candidate['question'] != prompts[candidate['id']]['question']):
            raise ValueError('Candidate differs from the collection protocol')
    labels = read_reviews(reviews)
    if set(labels) != {p['id'] for p in pairs}:
        raise ValueError('Review IDs differ from collected pairs')
    judgments = {}
    if annotation_method == 'llm_pairwise':
        if judge_config is None:
            raise ValueError('LLM annotation requires --judge-config')
        judge_config = Path(judge_config)
        judge = json.loads(judge_config.read_text(encoding='utf-8'))
        judgment_path = judge_config.parent / judge['judgments_file']
        if (judge['collection_protocol_sha256'] != run['protocol_sha256']
                or sha256(judgment_path) != judge['judgments_sha256']):
            raise ValueError('LLM judgment provenance differs')
        judgments = {r['id']: r for r in read_jsonl(judgment_path)}
        if set(judgments) != set(labels):
            raise ValueError('LLM judgment IDs differ')
    datasets, annotations = {'train': [], 'validation': []}, []
    accepted_ids = {'train': [], 'validation': []}
    groups = {'train': set(), 'validation': set()}
    for pair in pairs:
        original = prompts[pair['id']]
        if any(pair[key] != original[key] for key in ['question', 'split', 'task', 'scenario_group']):
            raise ValueError('Pair differs from the original question: ' + pair['id'])
        if pair_digest(pair) != pair['pair_sha256'] or pair['protocol_sha256'] != run['protocol_sha256']:
            raise ValueError('Pair fingerprint differs: ' + pair['id'])
        for side in ['a', 'b']:
            source = by_slot[(pair['id'], pair['candidate_' + side + '_slot'])]
            if (source['answer'] != pair['answer_' + side] or source['question'] != pair['question']
                    or source['protocol_sha256'] != pair['protocol_sha256']):
                raise ValueError('Pair does not match SFT candidate: ' + pair['id'])
        row = labels[pair['id']]
        if row['pair_sha256'] != pair['pair_sha256'] or pair_digest(row) != pair['pair_sha256']:
            raise ValueError('Review question or answers were edited: ' + pair['id'])
        decision = row['decision'].strip()
        if decision not in DECISIONS:
            raise ValueError('Unreviewed pair: ' + pair['id'])
        if judgments and (judgments[pair['id']]['decision'] != decision
                          or judgments[pair['id']]['pair_sha256'] != pair['pair_sha256']):
            raise ValueError('Review differs from recorded LLM judgment: ' + pair['id'])
        if pair['status'] != 'ready' and decision != 'discard':
            raise ValueError('Incomplete, truncated or duplicate pair must be discarded: ' + pair['id'])
        name = row['reviewer'].strip() or reviewer.strip()
        if decision in {'A', 'B'} and not name:
            raise ValueError('Specify reviewer for accepted pair: ' + pair['id'])
        if decision in {'A', 'B'}:
            chosen_key, rejected_key = ('a', 'b') if decision == 'A' else ('b', 'a')
            record = {'prompt': [{'role': 'system', 'content': run['collection']['system_prompt']},
                                 {'role': 'user', 'content': pair['question']}],
                'chosen': [{'role': 'assistant', 'content': pair['answer_' + chosen_key]}],
                'rejected': [{'role': 'assistant', 'content': pair['answer_' + rejected_key]}]}
            datasets[pair['split']].append(record)
            accepted_ids[pair['split']].append(pair['id'])
            groups[pair['split']].add(pair['scenario_group'])
        annotations.append({'id': pair['id'], 'split': pair['split'], 'decision': decision,
            'reviewer': name, 'comment': row['comment'], 'pair_sha256': pair['pair_sha256'],
            'protocol_sha256': pair['protocol_sha256'], 'status': pair['status'],
            'decision_origin': ('llm_judge' if judgments else 'manual') if pair['status'] == 'ready' else 'automatic_quality_filter',
            'confidence': judgments[pair['id']]['confidence'] if judgments else None})
    if not all(datasets.values()):
        raise ValueError('Both train and validation require accepted pairs')
    if groups['train'] & groups['validation']:
        raise ValueError('Scenario groups overlap')
    for split, rows in datasets.items():
        write_jsonl(dataset_dir / (split + '.jsonl'), rows)
    write_jsonl(dataset_dir / 'annotations.jsonl', annotations)
    manifest = {'origin': 'llm_ranked_sft_candidates' if judgments else 'manually_ranked_sft_candidates',
        'annotation_method': annotation_method, 'protocol_sha256': run['protocol_sha256'],
        'splits': {key: len(rows) for key, rows in datasets.items()},
        'accepted_ids': accepted_ids,
        'decisions': dict(Counter(r['decision'] for r in annotations)),
        'files': {name: sha256(dataset_dir / name) for name in
                  ['train.jsonl', 'validation.jsonl', 'annotations.jsonl']}}
    if judgments:
        manifest['judge_config_sha256'] = sha256(judge_config)
        manifest['judgments_sha256'] = sha256(judgment_path)
    if allow_partial:
        seen = {r['id'] for r in candidates}
        manifest['collection_coverage'] = {
            'expected_questions': len(prompts), 'complete_pairs': len(pairs),
            'generated_candidates': len(candidates), 'incomplete_ids': sorted(seen - complete_ids),
            'not_generated_ids': sorted(set(prompts) - seen),
            'selection': 'all_completed_pairs_in_received_collection',
        }
    write_json(dataset_dir / 'manifest.json', manifest)
    return manifest


def assemble_sources(root, sources):
    """Validate cohort exports against original candidates and combine accepted pairs."""
    root = Path(root)
    datasets, ids = {'train': [], 'validation': []}, {'train': [], 'validation': []}
    annotations, metadata, checked_sources = [], {}, []
    groups = {'train': set(), 'validation': set()}
    questions = set()
    test = {normalize(r['question']) for r in read_jsonl(root / 'data/eval_questions.jsonl')}
    shared = None
    for spec in sources:
        folder = root / spec['dataset_dir']
        manifest_path = folder / 'manifest.json'
        digest = sha256(manifest_path)
        if spec.get('manifest_sha256', digest) != digest:
            raise ValueError('Source manifest checksum differs: ' + spec['dataset_dir'])
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for name, value in manifest['files'].items():
            if sha256(folder / name) != value:
                raise ValueError('Source dataset checksum differs: ' + name)
        judge_path = root / spec['judge_config']
        judge = json.loads(judge_path.read_text(encoding='utf-8'))
        judgment_path = judge_path.parent / judge['judgments_file']
        if (sha256(judge_path) != manifest['judge_config_sha256']
                or sha256(judgment_path) != manifest['judgments_sha256']
                or sha256(judgment_path) != judge['judgments_sha256']):
            raise ValueError('Source LLM annotation checksum differs')
        collection_dir = root / spec['collection_dir']
        run = json.loads((collection_dir / 'run_config.json').read_text(encoding='utf-8'))
        if (fingerprint({k: v for k, v in run.items() if k != 'protocol_sha256'}) != run['protocol_sha256']
                or run['protocol_sha256'] != manifest['protocol_sha256']
                or run['protocol_sha256'] != judge['collection_protocol_sha256']):
            raise ValueError('Source collection protocol differs')
        collection = run['collection']
        inputs = collection_dir / 'inputs'
        original_prompts = {r['id']: r for r in read_jsonl(inputs / 'prompts.jsonl')}
        if (sha256(inputs / 'prompts.jsonl') != run['prompts_sha256']
                or sha256(inputs / 'sources.json') != run['sources_sha256']
                or json.loads((inputs / 'collection_config.json').read_text(encoding='utf-8')) != collection):
            raise ValueError('Source collection inputs differ')
        identity = {k: collection[k] for k in ['model_id', 'base_revision', 'system_prompt', 'adapter', 'generation']}
        if shared is None:
            shared = identity
        elif identity != shared:
            raise ValueError('Cohorts use different SFT models or generation settings')
        pairs = read_jsonl(collection_dir / 'pairs.jsonl')
        labels = read_jsonl(folder / 'annotations.jsonl')
        judgments = read_jsonl(judgment_path)
        maps = [{r['id']: r for r in rows} for rows in [pairs, labels, judgments]]
        if (any(len(m) != len(rows) for m, rows in zip(maps, [pairs, labels, judgments]))
                or not (set(maps[0]) == set(maps[1]) == set(maps[2]))):
            raise ValueError('Source annotation IDs differ')
        by_pair, by_label, by_judgment = maps
        candidates = read_jsonl(collection_dir / 'candidates.jsonl')
        by_slot = {(r['id'], r['slot']): r for r in candidates}
        if len(by_slot) != len(candidates):
            raise ValueError('Duplicate source candidates')
        for pair in pairs:
            item_id = pair['id']
            if item_id in metadata or pair_digest(pair) != pair['pair_sha256']:
                raise ValueError('Duplicate ID or modified source pair: ' + item_id)
            label, judgment = by_label[item_id], by_judgment[item_id]
            if (any(pair[k] != original_prompts[item_id][k] for k in ['question', 'task', 'split', 'scenario_group'])
                    or pair['protocol_sha256'] != run['protocol_sha256']
                    or label['pair_sha256'] != pair['pair_sha256']
                    or judgment['pair_sha256'] != pair['pair_sha256']
                    or label['decision'] != judgment['decision']
                    or label['comment'] != judgment['reason']
                    or label['protocol_sha256'] != run['protocol_sha256']):
                raise ValueError('Source judgment does not match pair: ' + item_id)
            for side in ['a', 'b']:
                original = by_slot[item_id, pair['candidate_' + side + '_slot']]
                if (original['answer'] != pair['answer_' + side]
                        or original['question'] != pair['question']
                        or original['protocol_sha256'] != run['protocol_sha256']):
                    raise ValueError('Source answer was edited: ' + item_id)
            metadata[item_id] = pair
        for split in ['train', 'validation']:
            rows = read_jsonl(folder / (split + '.jsonl'))
            accepted = manifest['accepted_ids'][split]
            expected_ids = {r['id'] for r in labels if r['split'] == split and r['decision'] in {'A', 'B'}}
            if len(rows) != len(accepted) or len(set(accepted)) != len(accepted) or set(accepted) != expected_ids:
                raise ValueError('Source accepted ID set differs')
            for row, item_id in zip(rows, accepted):
                pair, label = by_pair[item_id], by_label[item_id]
                if pair['status'] != 'ready' or pair['split'] != split:
                    raise ValueError('Invalid accepted source pair')
                chosen, rejected = ('a', 'b') if label['decision'] == 'A' else ('b', 'a')
                expected = {'prompt': [{'role': 'system', 'content': collection['system_prompt']},
                                       {'role': 'user', 'content': pair['question']}],
                            'chosen': [{'role': 'assistant', 'content': pair['answer_' + chosen]}],
                            'rejected': [{'role': 'assistant', 'content': pair['answer_' + rejected]}]}
                question = normalize(pair['question'])
                if row != expected or question in questions or question in test:
                    raise ValueError('Modified preference or duplicate/test question: ' + item_id)
                questions.add(question)
                groups[split].add(pair['scenario_group'])
                datasets[split].append(row)
                ids[split].append(item_id)
        annotations.extend(labels)
        checked_sources.append({**spec, 'manifest_sha256': digest})
    if groups['train'] & groups['validation'] or not all(datasets.values()):
        raise ValueError('Scenario overlap or empty merged split')
    return datasets, annotations, ids, metadata, checked_sources


def merge_datasets(root, destination, sources):
    destination = Path(destination)
    datasets, annotations, ids, metadata, checked = assemble_sources(root, sources)
    for split, rows in datasets.items():
        write_jsonl(destination / (split + '.jsonl'), rows)
    write_jsonl(destination / 'annotations.jsonl', annotations)
    manifest = {
        'origin': 'llm_ranked_sft_candidates', 'annotation_method': 'llm_pairwise',
        'selection': 'all_accepted_pairs', 'sources': checked,
        'splits': {s: len(r) for s, r in datasets.items()}, 'accepted_ids': ids,
        'tasks': {s: dict(Counter(metadata[i]['task'] for i in items)) for s, items in ids.items()},
        'decisions': dict(Counter(r['decision'] for r in annotations)),
        'files': {n: sha256(destination / n) for n in ['train.jsonl', 'validation.jsonl', 'annotations.jsonl']},
    }
    write_json(destination / 'manifest.json', manifest)
    return manifest


REVIEW_HTML = r'''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PlantAdvisor: оценка ответов</title>
<style>body{font:16px/1.5 system-ui;max-width:1300px;margin:24px auto;padding:0 20px;color:#17212b;background:#f7f8fa}h1{font-size:26px}header,.panel{background:white;padding:20px;border:1px solid #d5dbe2;border-radius:10px;margin-bottom:16px}.answers{display:grid;grid-template-columns:1fr 1fr;gap:16px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.55 system-ui}button,input,textarea,select{font:inherit;padding:8px;margin:5px;border:1px solid #aeb8c2;border-radius:5px}button{cursor:pointer;background:white}button.selected{background:#d9eaff;border:2px solid #2563a6}textarea{width:95%;min-height:60px}.muted{color:#536273}@media(max-width:750px){.answers{grid-template-columns:1fr}}</style>
<header><h1>Ручная оценка ответов PlantAdvisor</h1><p>Предпочтителен правильный, конкретный и осторожный ответ. Проверьте, есть ли понятные действия и обоснованные проверки. Длина и оформление сами по себе не определяют выбор. При недостатке данных хороший ответ обозначает неопределённость.</p>
<label>Рецензент <input id="reviewer" placeholder="Имя или обозначение"></label><button id="download">Скачать разметку CSV</button><p id="progress"></p></header>
<div class="panel"><button id="prev">← Назад</button><button id="next">Далее →</button><button id="pending">К неоценённой паре</button><p id="meta" class="muted"></p><h2 id="question"></h2><p id="focus"></p><p id="references"></p></div>
<div class="answers"><section class="panel"><h2>Ответ A</h2><pre id="a"></pre></section><section class="panel"><h2>Ответ B</h2><pre id="b"></pre></section></div>
<div class="panel"><div id="choices"></div><label>Комментарий<br><textarea id="comment"></textarea></label><p class="muted" id="save-state">Разметка сохраняется в этом браузере. Перед передачей результатов скачайте CSV. Исходные ответы не редактируются.</p></div>
<script id="data" type="application/json">__REVIEW_DATA__</script><script>
const payload=JSON.parse(document.getElementById('data').textContent),rows=payload.rows;
let index=0,local={};try{local=JSON.parse(localStorage.getItem(payload.storage_key)||'{}')}catch(e){document.getElementById('save-state').textContent='Автосохранение недоступно. Скачивайте CSV перед закрытием страницы.'}
for(const row of rows){const saved=local[row.id];if(saved&&saved.hash===row.pair_sha256)Object.assign(row,saved.label)}
const el=id=>document.getElementById(id);el('reviewer').value=rows.find(r=>r.reviewer)?.reviewer||'';
function save(){const row=rows[index];if(row){row.comment=el('comment').value;row.reviewer=el('reviewer').value;local[row.id]={hash:row.pair_sha256,label:{decision:row.decision,comment:row.comment,reviewer:row.reviewer}};try{localStorage.setItem(payload.storage_key,JSON.stringify(local))}catch(e){el('save-state').textContent='Автосохранение недоступно. Скачивайте CSV перед закрытием страницы.'}}}
function draw(){if(!rows.length){el('question').textContent='Нет завершённых пар';return}const row=rows[index];
const reasons={empty:'пустой ответ',duplicate:'совпадающие ответы',truncated:'ответ обрезан по длине'};
el('meta').textContent=`${index+1} / ${rows.length} · ${row.id} · ${row.task==='care'?'Уход':'Диагностика'}${row.status==='ready'?'':' · Исключена: '+reasons[row.status]}`;
el('question').textContent=row.question;el('a').textContent=row.answer_a;el('b').textContent=row.answer_b;el('focus').textContent=row.review_focus;el('comment').value=row.comment;
el('references').replaceChildren();for(const url of row.reference_urls.split('; ')){const a=document.createElement('a');a.textContent='Источник ';a.href=url;a.target='_blank';a.rel='noopener noreferrer';el('references').append(a)}
el('choices').replaceChildren();for(const [value,title] of [['A','Лучше A'],['B','Лучше B'],['tie','Равноценны'],['discard','Оба плохие / исключить']]){const button=document.createElement('button');button.textContent=title;button.className=row.decision===value?'selected':'';button.disabled=row.status!=='ready'&&value!=='discard';button.onclick=()=>{row.decision=value;save();draw()};el('choices').append(button)}
el('progress').textContent=`Размечено ${rows.filter(r=>r.decision).length} из ${rows.length} пар`;}
el('comment').oninput=save;el('reviewer').oninput=save;
el('prev').onclick=()=>{save();index=Math.max(0,index-1);draw()};el('next').onclick=()=>{save();index=Math.min(rows.length-1,index+1);draw()};
el('pending').onclick=()=>{save();const n=rows.findIndex(r=>!r.decision);if(n>=0)index=n;draw()};
el('download').onclick=()=>{save();const name=el('reviewer').value.trim();if(rows.some(r=>['A','B'].includes(r.decision))&&!name){alert('Укажите рецензента');return}const keys=['id','split','task','scenario_group','question','answer_a','answer_b','status','decision','comment','reviewer','review_focus','reference_urls','pair_sha256'];const q=x=>'"'+String(x??'').replaceAll('"','""')+'"';const csv='\ufeff'+[keys.map(q).join(','),...rows.map(r=>keys.map(k=>q(k==='reviewer'?(r[k]||name):r[k])).join(','))].join('\r\n');const blob=new Blob([csv],{type:'text/csv;charset=utf-8'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='review_completed.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000)};draw();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['audit', 'generate', 'review', 'export', 'merge'])
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--reviews', type=Path)
    parser.add_argument('--dataset-dir', type=Path)
    parser.add_argument('--reviewer', default='')
    parser.add_argument('--annotation-method', choices=['manual_pairwise', 'llm_pairwise'], default='manual_pairwise')
    parser.add_argument('--judge-config', type=Path)
    parser.add_argument('--input-dir', type=Path, help='Question and collection configuration directory')
    parser.add_argument('--allow-partial', action='store_true', help='Export only completed pairs from an interrupted collection')
    args = parser.parse_args()
    if args.action == 'merge':
        if args.dataset_dir is None:
            parser.error('--dataset-dir is required')
        sources = json.loads((args.dataset_dir / 'manifest.json').read_text(encoding='utf-8'))['sources']
        print(json.dumps(merge_datasets(args.project_root, args.dataset_dir, sources), ensure_ascii=False, indent=2))
        return
    if args.action == 'audit':
        _, summary = audit_prompts(args.project_root, args.input_dir)
        if args.output_dir:
            write_json(args.output_dir / 'question_audit.json', summary)
        print(json.dumps({key: value for key, value in summary.items() if key != 'nearest_eval_questions'}, ensure_ascii=False, indent=2))
        return
    if args.output_dir is None:
        parser.error('--output-dir is required')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.action == 'generate':
        result = generate(args.project_root, args.output_dir, args.limit, args.input_dir)
        package(args.output_dir)
    elif args.action == 'review':
        result = prepare_review(args.project_root, args.output_dir)
        package(args.output_dir)
    else:
        if args.reviews is None or args.dataset_dir is None:
            parser.error('--reviews and --dataset-dir are required for export')
        result = export_dataset(args.output_dir, args.reviews, args.dataset_dir, args.reviewer,
                                args.annotation_method, args.judge_config, args.allow_partial)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

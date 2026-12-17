"""Retrieve plant-care references and compare the same SFT model with and without context."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import time
import zipfile
from pathlib import Path

from prepare_preferences import ensure_adapter, fingerprint, read_jsonl, sha256, write_json, write_jsonl
from run_dpo import append_jsonl, check_format, generate_text, load_base, load_json, write_csv


class Retriever:
    def __init__(self, root):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.root = Path(root)
        self.config = load_json(self.root / 'data/rag/config.json')['retrieval']
        self.cards = read_jsonl(self.root / 'data/rag/knowledge.jsonl')
        manifest = load_json(self.root / 'data/rag/manifest.json')
        for name, digest in manifest['files'].items():
            if Path(name).name != name or sha256(self.root / 'data/rag' / name) != digest:
                raise ValueError('RAG input checksum differs: ' + name)
        if len(self.cards) != manifest['knowledge_cards'] or len({r['id'] for r in self.cards}) != len(self.cards):
            raise ValueError('Knowledge card IDs or count differ')
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=tuple(self.config['ngram_range']),
                                         lowercase=True, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(
            r['title'] + ' ' + ' '.join(r['keywords']) + ' ' + r['text'] for r in self.cards)

    def search(self, question):
        query = ' '.join(question.casefold().replace('ё', 'е').split())
        if not query:
            return []
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        found = []
        for index in sorted(range(len(self.cards)), key=lambda i: (-scores[i], self.cards[i]['id'])):
            card = self.cards[index]
            if scores[index] < self.config['minimum_score']:
                continue
            if '*' not in card['plants'] and not any(stem in query for stem in card['plants']):
                continue
            found.append({**card, 'score': round(float(scores[index]), 6)})
            if len(found) == self.config['top_k']:
                break
        return found


def rag_message(question, cards):
    context = '\n\n'.join(f"[{r['id']}] {r['title']}\n{r['text']}" for r in cards)
    return ('Справочные материалы:\n' + context + '\n\n'
            'При ответе используй сведения из этих материалов. Не добавляй неподтверждённые диагнозы, '
            'дозировки и процедуры. Если сведений недостаточно, укажи, что нужно уточнить. '
            'Сохрани разделы, заданные системной инструкцией.\n\nВопрос:\n' + question)


class Advisor:
    def __init__(self, root):
        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer, set_seed
        self.root = Path(root)
        self.retriever = Retriever(root)
        self.collection = load_json(self.root / 'data/preferences/collection_config.json')
        self.config = load_json(self.root / 'data/rag/config.json')
        set_seed(self.config['seed'])
        adapter = ensure_adapter(self.root, self.collection)
        self.tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
        self.base = load_base(self.collection['model_id'], self.collection['base_revision'])
        self.model = PeftModel.from_pretrained(self.base, adapter, is_trainable=False).eval()

    def answer(self, question, mode='rag', task='diagnosis'):
        if mode not in {'sft', 'rag'}:
            raise ValueError('Mode must be sft or rag')
        started = time.perf_counter()
        cards = self.retriever.search(question) if mode == 'rag' else []
        retrieval_seconds = time.perf_counter() - started
        if mode == 'rag' and not cards:
            return {'answer': 'В базе не найдено достаточно близких материалов. Уточните растение, симптомы и условия содержания.',
                    'generated_tokens': 0, 'seconds': 0., 'hit_token_limit': False, 'retrieved': [],
                    'retrieval_seconds': retrieval_seconds, 'abstained': True, 'format_ok': False}
        messages = [{'role': 'system', 'content': self.collection['system_prompt']},
                    {'role': 'user', 'content': rag_message(question, cards) if mode == 'rag' else question}]
        result = generate_text(self.model, self.tokenizer, messages, self.config['generation']['max_new_tokens'])
        return {**result, **check_format(result['answer'], task), 'retrieved': cards,
                'retrieval_seconds': round(retrieval_seconds, 6), 'abstained': False,
                'input_tokens': len(self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))}


def protocol(root):
    root = Path(root)
    paths = ['data/rag/manifest.json', 'data/rag/config.json', 'data/rag/knowledge.jsonl',
             'data/rag/eval_questions.jsonl', 'data/preferences/collection_config.json',
             'scripts/rag_advisor.py', 'scripts/run_dpo.py', 'scripts/prepare_preferences.py']
    value = {'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
             'files': {p: sha256(root/p) for p in paths},
             'collection': load_json(root / 'data/preferences/collection_config.json'),
             'config': load_json(root / 'data/rag/config.json')}
    value['protocol_sha256'] = fingerprint(value)
    return value


def package(root, output):
    root, output = Path(root), Path(output)
    destination = output.parent / 'plant_advisor_rag_results.zip'
    paths = [(p, 'run/'+p.relative_to(output).as_posix()) for p in output.rglob('*') if p.is_file()]
    for relative in ['data/rag', 'scripts/rag_advisor.py', 'notebooks/07_rag_and_demo.ipynb']:
        path = root/relative
        for file in path.rglob('*') if path.is_dir() else [path]:
            if file.is_file():
                paths.append((file, 'project/'+file.relative_to(root).as_posix()))
    manifest = {name: {'sha256': sha256(path), 'bytes': path.stat().st_size} for path, name in paths}
    partial = destination.with_suffix('.zip.part')
    with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path, name in paths:
            bundle.write(path, name)
        bundle.writestr('ARTIFACTS_MANIFEST.json', json.dumps({'files': manifest}, indent=2))
    partial.replace(destination)
    return destination


def run_comparison(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = protocol(root)
    config_path = output / 'run_config.json'
    if config_path.exists() and load_json(config_path) != config:
        raise ValueError('Run inputs changed; use a separate output folder')
    write_json(config_path, config)
    retriever = Retriever(root)
    questions = read_jsonl(root / 'data/rag/eval_questions.jsonl')
    retrieval = []
    for question in questions:
        found = retriever.search(question['question'])
        ids = [r['id'] for r in found]
        expected = set(question['relevant_doc_ids'])
        retrieval.append({'id': question['id'], 'retrieved_ids': ';'.join(ids),
                          'hit_at_1': bool(ids and ids[0] in expected), 'hit_at_3': bool(expected & set(ids)),
                          'relevant_document_recall_at_3': len(expected & set(ids))/len(expected)})
    write_csv(output/'retrieval_metrics.csv', retrieval)
    advisor = None
    for mode in ['sft', 'rag']:
        path = output / (mode+'_answers.jsonl')
        cached = read_jsonl(path) if path.exists() else []
        by_id = {r['id']: r for r in cached}
        if len(by_id) != len(cached) or set(by_id) - {q['id'] for q in questions}:
            raise ValueError('Invalid cached answer IDs')
        for question in questions:
            if question['id'] in by_id:
                row = by_id[question['id']]
                if any(row[k] != question[k] for k in ['question', 'task']) or row['mode'] != mode:
                    raise ValueError('Cached answer belongs to another question or mode')
                continue
            if advisor is None:
                advisor = Advisor(root)
                import torch, importlib.metadata
                write_json(output/'environment.json', {'python': platform.python_version(), 'gpu': torch.cuda.get_device_name(0),
                    'packages': {p: importlib.metadata.version(p) for p in ['torch','transformers','peft','bitsandbytes','scikit-learn']}})
            result = advisor.answer(question['question'], mode=mode, task=question['task'])
            append_jsonl(path, {'id': question['id'], 'task': question['task'], 'question': question['question'], 'mode': mode, **result})
            print(mode.upper(), question['id'], result['generated_tokens'], 'tokens', flush=True)
            package(root, output)
    first, second = [read_jsonl(output/(mode+'_answers.jsonl')) for mode in ['sft','rag']]
    by_mode = [{r['id']:r for r in rows} for rows in [first,second]]
    assignment = [True]*6+[False]*6
    random.Random(config['config']['seed']).shuffle(assignment)
    pairs, mapping = [], []
    for q, sft_first in zip(questions, assignment):
        sft, rag = [rows[q['id']] for rows in by_mode]
        row = {'id': q['id'], 'task':q['task'], 'question':q['question'],
               'answer_a':sft['answer'] if sft_first else rag['answer'],
               'answer_b':rag['answer'] if sft_first else sft['answer']}
        row['pair_sha256']=fingerprint(row)
        pairs.append(row)
        mapping.append({'id':q['id'], 'a_model':'sft' if sft_first else 'rag', 'b_model':'rag' if sft_first else 'sft'})
    write_jsonl(output/'comparison_pairs.jsonl', pairs)
    write_jsonl(output/'comparison_mapping.jsonl', mapping)
    format_rows = []
    for mode, rows in [('sft',first),('rag',second)]:
        format_rows.append({'mode':mode, 'n':len(rows), 'format_passed':sum(r['format_ok'] for r in rows),
                            'token_limit_hits':sum(r['hit_token_limit'] for r in rows), 'abstentions':sum(r['abstained'] for r in rows)})
    write_csv(output/'format_metrics.csv',format_rows)
    write_json(output/'summary.json', {'questions':len(questions), 'format_metrics':format_rows,
        'retrieval_hit_at_1':sum(r['hit_at_1'] for r in retrieval)/len(retrieval),
        'retrieval_hit_at_3':sum(r['hit_at_3'] for r in retrieval)/len(retrieval),
        'content_judging':'not yet performed; blinded pairs exported separately'})
    return advisor, package(root,output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['search','compare'])
    parser.add_argument('--question',default='')
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    if args.action=='search':
        print(json.dumps(Retriever(args.project_root).search(args.question),ensure_ascii=False,indent=2))
    elif args.output_dir is None:
        parser.error('--output-dir is required')
    else:
        _, archive=run_comparison(args.project_root,args.output_dir)
        print(archive)

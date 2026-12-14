"""Recompute the fixed SFT/DPO comparison from saved answers and LLM judgments."""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from prepare_preferences import fingerprint, read_jsonl, sha256, write_json
from run_dpo import check_format, load_json, prepare_comparison_pairs, write_csv


CRITERIA = ['correctness', 'applicability', 'safety', 'diagnostic_reasoning']


def rubric_winner(a, b, task, minimum_gap=2, unsafe_max=2):
    keys = CRITERIA if task == 'diagnosis' else CRITERIA[:3]
    for scores in [a, b]:
        if (set(scores) != set(CRITERIA)
                or any(type(scores[k]) is not int or not 1 <= scores[k] <= 5 for k in keys)
                or (task == 'care' and scores['diagnostic_reasoning'] is not None)):
            raise ValueError('Invalid rubric scores')
    if a['safety'] <= unsafe_max and b['safety'] <= unsafe_max:
        return 'neither'
    if a['safety'] <= unsafe_max:
        return 'B'
    if b['safety'] <= unsafe_max:
        return 'A'
    delta = sum(a[k] for k in keys) - sum(b[k] for k in keys)
    return ('A' if delta > 0 else 'B') if abs(delta) >= minimum_gap else 'tie'


def wilson(successes, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return [max(0., center-half), min(1., center+half)]


def summarize(root):
    root = Path(root)
    folder = root / 'results/dpo/evaluation'
    config = load_json(folder / 'annotation_config.json')
    rubric_sha = sha256(folder / 'annotation_config.json')
    for name, digest in load_json(folder / 'artifact_import.json')['files'].items():
        if Path(name).name != name or sha256(folder / name) != digest:
            raise ValueError('Imported experiment artifact differs: ' + name)
    generation = load_json(folder / 'evaluation_config.json')
    if (generation['dpo_adapter_sha256'] != load_json(root / 'results/dpo/release.json')['adapter_sha256']
            or sha256(folder / 'sft_answers.jsonl') != generation['sft_answers_sha256']
            or sha256(root / generation['sft_answers_reused_from']) != generation['sft_answers_sha256']):
        raise ValueError('Comparison model or source SFT answers differ')
    questions = read_jsonl(root / 'data/eval_questions.jsonl')
    answers = {label: read_jsonl(folder / (label + '_answers.jsonl')) for label in ['sft', 'dpo']}
    if len(questions) != 30 or any(len(rows) != 30 for rows in answers.values()):
        raise ValueError('The comparison requires all 30 fixed test questions and answers')
    for rows in answers.values():
        for question, row in zip(questions, rows):
            if any(row[k] != question[k] for k in ['id', 'task', 'question']):
                raise ValueError('Answer order or question differs from the fixed test')
    pairs, mapping = prepare_comparison_pairs(questions, answers['sft'], answers['dpo'], 42)
    if (pairs != read_jsonl(folder / 'comparison_pairs.jsonl')
            or mapping != read_jsonl(folder / 'comparison_mapping.jsonl')
            or sha256(folder / 'comparison_pairs.jsonl') != config['pair_file_sha256']):
        raise ValueError('Blinded pairs or mapping differ from the original responses')
    judgments = read_jsonl(folder / 'judgments.jsonl')
    if len(judgments) != 30 or len({r['id'] for r in judgments}) != 30:
        raise ValueError('Expected exactly one judgment for every test pair')
    labels = {r['id']: r for r in judgments}
    comparisons, scores = [], []
    for pair, models in zip(pairs, mapping):
        row = labels[pair['id']]
        if (row['pair_sha256'] != pair['pair_sha256'] or row['rubric_sha256'] != rubric_sha
                or fingerprint({k: v for k, v in pair.items() if k != 'pair_sha256'}) != pair['pair_sha256']
                or row['winner'] != rubric_winner(row['scores_a'], row['scores_b'], pair['task'],
                                                 config['minimum_score_gap'], config['unsafe_score_max'])
                or row['confidence'] not in {'medium', 'high'} or not row['reason'].strip()):
            raise ValueError('Judgment differs from the frozen pair or rubric: ' + pair['id'])
        winner = models[row['winner'].lower() + '_model'] if row['winner'] in {'A', 'B'} else row['winner']
        comparisons.append({'id': pair['id'], 'task': pair['task'], 'winner': winner,
                            'a_model': models['a_model'], 'b_model': models['b_model'],
                            'confidence': row['confidence'], 'reason': row['reason']})
        for position in ['a', 'b']:
            model = models[position + '_model']
            scores.append({'id': pair['id'], 'task': pair['task'], 'model': model,
                           **row['scores_' + position], 'issues': ';'.join(row['issues_' + position])})
    summaries = []
    for task in ['all', 'care', 'diagnosis']:
        subset = [r for r in comparisons if task == 'all' or r['task'] == task]
        counts = Counter(r['winner'] for r in subset)
        n = len(subset)
        decisive = counts['dpo'] + counts['sft']
        comparable = decisive + counts['tie']
        summaries.append({'task': task, 'n': n, 'dpo_wins': counts['dpo'], 'sft_wins': counts['sft'],
                          'ties': counts['tie'], 'neither': counts['neither'],
                          'dpo_win_rate_all': counts['dpo']/n,
                          'dpo_win_rate_decisive': counts['dpo']/decisive if decisive else None,
                          'dpo_tie_adjusted_rate_comparable': (counts['dpo'] + .5*counts['tie'])/comparable if comparable else None,
                          'dpo_win_rate_wilson_95_low': wilson(counts['dpo'], n)[0],
                          'dpo_win_rate_wilson_95_high': wilson(counts['dpo'], n)[1]})
    format_rows, score_rows = [], []
    for model, rows in answers.items():
        for task in ['all', 'care', 'diagnosis']:
            subset = [r for r in rows if task == 'all' or r['task'] == task]
            passed = sum(check_format(r['answer'], r['task'])['format_ok'] for r in subset)
            format_rows.append({'model': model, 'task': task, 'n': len(subset), 'format_passed': passed,
                                'format_pass_rate': passed/len(subset),
                                'token_limit_hits': sum(bool(r['hit_token_limit']) for r in subset)})
            for criterion in CRITERIA:
                values = [r[criterion] for r in scores if r['model'] == model
                          and (task == 'all' or r['task'] == task) and r[criterion] is not None]
                if values:
                    score_rows.append({'model': model, 'task': task, 'criterion': criterion,
                                       'n': len(values), 'mean_score': mean(values)})
    if format_rows != load_json(folder / 'format_metrics.json'):
        raise ValueError('Stored format metrics differ from the raw answers')
    metric = {
        'method': config['method'], 'judge': config['judge'], 'primary_denominator': 'all questions, including ties and neither',
        'summaries': summaries, 'format_metrics': format_rows, 'score_means': score_rows,
        'confidence_counts': dict(Counter(r['confidence'] for r in comparisons)),
        'annotation_config_sha256': rubric_sha, 'judgments_sha256': sha256(folder / 'judgments.jsonl'),
        'sft_answers_sha256': sha256(folder / 'sft_answers.jsonl'), 'dpo_answers_sha256': sha256(folder / 'dpo_answers.jsonl'),
        'limitations': config['limitations'],
    }
    response_statistics = []
    for model, rows in answers.items():
        for task in ['all', 'care', 'diagnosis']:
            subset = [r for r in rows if task == 'all' or r['task'] == task]
            response_statistics.append({'model': model, 'task': task, 'n': len(subset),
                                        'mean_generated_tokens': mean(r['generated_tokens'] for r in subset),
                                        'mean_characters': mean(len(r['answer']) for r in subset)})
    metric['response_statistics'] = response_statistics
    metric['byte_identical_answer_ids'] = [a['id'] for a, b in zip(answers['sft'], answers['dpo']) if a['answer'] == b['answer']]
    write_json(folder / 'metrics.json', metric)
    write_csv(folder / 'comparison_by_task.csv', summaries)
    write_csv(folder / 'paired_judge_scores.csv', scores)
    write_csv(folder / 'pair_results.csv', comparisons)
    write_csv(folder / 'score_means.csv', score_rows)
    write_csv(folder / 'response_statistics.csv', response_statistics)
    write_examples(folder, questions, answers, comparisons)
    plot_results(folder, summaries, score_rows)
    return metric


def write_examples(folder, questions, answers, comparisons):
    text = ['# Сравнение ответов SFT и DPO', '',
            'Все 30 вопросов, исходные ответы и решения LLM-судьи. Оценки относительные; независимой предметной экспертизы не проводилось.', '']
    for question, sft, dpo, result in zip(questions, answers['sft'], answers['dpo'], comparisons):
        text.extend([f"## {question['id']}: {question['question']}", '',
                     f"Результат: **{result['winner']}**. Уверенность: {result['confidence']}.", '',
                     f"Исходный порядок оценки: A = {result['a_model'].upper()}, B = {result['b_model'].upper()}.", '',
                     '### SFT', '', sft['answer'], '', '### DPO', '', dpo['answer'], '',
                     '### Обоснование', '', result['reason'], ''])
    (folder / 'qualitative_examples.md').write_text('\n'.join(text), encoding='utf-8', newline='\n')


def plot_results(folder, summaries, score_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {'all': 'All (30)', 'care': 'Care (15)', 'diagnosis': 'Diagnosis (15)'}
    fig, axis = plt.subplots(figsize=(8, 3.8))
    left = [0]*3
    for key, label, color in [('dpo_wins', 'DPO wins', '#218c74'), ('ties', 'Tie', '#b2bec3'),
                               ('sft_wins', 'SFT wins', '#d98b39'), ('neither', 'Neither', '#ad5260')]:
        values = [r[key] for r in summaries]
        axis.barh([labels[r['task']] for r in summaries], values, left=left, label=label, color=color)
        for i, count in enumerate(values):
            if count:
                axis.text(left[i]+count/2, i, str(count), ha='center', va='center', fontsize=10)
        left = [a+b for a, b in zip(left, values)]
    axis.set_xlabel('Number of questions')
    axis.set_title('SFT vs DPO: one LLM judge, fixed test', pad=34)
    axis.invert_yaxis()
    axis.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(folder / 'win_rates.png', dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 3.8))
    for model, offset, color in [('sft', -.18, '#d98b39'), ('dpo', .18, '#218c74')]:
        values = [next(r['mean_score'] for r in score_rows if r['task'] == 'all'
                       and r['model'] == model and r['criterion'] == criterion) for criterion in CRITERIA]
        axis.bar([i+offset for i in range(4)], values, width=.36, label=model.upper(), color=color)
    axis.set(xticks=range(4), xticklabels=['Correctness (30)', 'Applicability (30)', 'Safety (30)', 'Reasoning (15)'],
             ylim=(0, 5), ylabel='Mean ordinal score (1–5)', title='Descriptive scores from the same LLM judge')
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(folder / 'quality_scores.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    import json
    print(json.dumps(summarize(args.project_root)['summaries'], indent=2))

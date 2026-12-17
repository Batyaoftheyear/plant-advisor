"""Recompute SFT/RAG results from saved generation and pointwise LLM assessments."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from prepare_preferences import fingerprint, read_jsonl, sha256, write_json
from run_dpo import load_json, write_csv
from summarize_dpo_evaluation import CRITERIA, rubric_winner, wilson


def summarize(root, profile='original'):
    root=Path(root)
    if profile not in {'original','final'}:
        raise ValueError('Unknown RAG evaluation profile')
    folder=root/('results/rag/final_evaluation' if profile=='final' else 'results/rag/evaluation')
    questions=read_jsonl(root/('data/rag/final_eval_questions.jsonl' if profile=='final' else 'data/rag/eval_questions.jsonl'))
    pairs=read_jsonl(folder/'comparison_pairs.jsonl')
    mapping=read_jsonl(folder/'comparison_mapping.jsonl')
    judgments=read_jsonl(folder/'judgments.jsonl')
    config=load_json(folder/'annotation_config.json')
    for name,digest in load_json(folder/'artifact_import.json')['files'].items():
        if Path(name).name!=name or sha256(folder/name)!=digest:
            raise ValueError('Imported generation artifact differs: '+name)
    if sha256(folder/'comparison_pairs.jsonl')!=config['pair_file_sha256']:
        raise ValueError('Blinded pair file differs from the annotation protocol')
    answers={m:{r['id']:r for r in read_jsonl(folder/(m+'_answers.jsonl'))} for m in ['sft','rag']}
    expected={q['id']:q for q in questions}
    n=len(questions)
    if n!=(6 if profile=='final' else 12) or any(len(rows)!=n or len({r['id'] for r in rows})!=n for rows in [questions,pairs,mapping,judgments]):
        raise ValueError('Question, pair, mapping or judgment count differs from the fixed evaluation')
    if any(set(rows)!=set(expected) for rows in answers.values()):
        raise ValueError('Answer IDs differ from the fixed test')
    labels={r['id']:r for r in judgments}
    codes={r['id']:r for r in mapping}
    results=[]
    coverage=Counter()
    scores=[]
    for pair in pairs:
        q=expected[pair['id']]
        if any(q[k]!=pair[k] for k in ['question','task']):
            raise ValueError('Question content differs')
        if fingerprint({k:v for k,v in pair.items() if k!='pair_sha256'})!=pair['pair_sha256']:
            raise ValueError('Pair checksum differs')
        label=labels[pair['id']]
        code=codes[pair['id']]
        if (label['pair_sha256']!=pair['pair_sha256'] or label['rubric_sha256']!=sha256(folder/'annotation_config.json')
                or label['winner']!=rubric_winner(label['scores_a'],label['scores_b'],q['task'])):
            raise ValueError('Annotation differs from the pair or rubric')
        totals={}
        for position in ['a','b']:
            model=code[position+'_model']
            if pair['answer_'+position]!=answers[model][q['id']]['answer']:
                raise ValueError('Blinded answer differs from its source')
            checks=label['checks_'+position]
            if len(checks)!=len(q['expected_checks']) or any(type(v) is not bool for v in checks):
                raise ValueError('Expected-check labels must be booleans')
            coverage[model]+=sum(checks)
            totals[model]=sum(v for v in label['scores_'+position].values() if v is not None)
            scores.append({'id':q['id'],'task':q['task'],'model':model,**label['scores_'+position],
                           'expected_checks_passed':sum(checks),'expected_checks_total':len(checks)})
        winner=code[label['winner'].lower()+'_model'] if label['winner'] in {'A','B'} else label['winner']
        results.append({'id':q['id'],'task':q['task'],'winner':winner,'reason':label['reason'],
                        'sft_total':totals['sft'],'rag_total':totals['rag']})
    summaries=[]
    for task in ['all','care','diagnosis']:
        rows=[r for r in results if task=='all' or r['task']==task]
        count=Counter(r['winner'] for r in rows)
        low,high=wilson(count['rag'],len(rows))
        summaries.append({'task':task,'n':len(rows),'rag_wins':count['rag'],'sft_wins':count['sft'],
                          'ties':count['tie'],'neither':count['neither'],'rag_win_rate_all':count['rag']/len(rows),
                          'rag_win_rate_wilson_95_low':low,'rag_win_rate_wilson_95_high':high})
    raw=load_json(folder/'summary.json')
    with (folder/'retrieval_metrics.csv').open(encoding='utf-8-sig',newline='') as stream:
        retrieval_rows=list(csv.DictReader(stream))
    total=sum(len(q['expected_checks']) for q in questions)
    value={'profile':profile,'summaries':summaries,'pair_results':results,'judge':config['judge'],
           'check_coverage':{'sft_passed':coverage['sft'],'rag_passed':coverage['rag'],'total':total},
           'retrieval':{'hit_at_1':raw['retrieval_hit_at_1'],'hit_at_3':raw['retrieval_hit_at_3'],
                        'mean_relevant_document_recall_at_3':sum(float(r['relevant_document_recall_at_3']) for r in retrieval_rows)/len(retrieval_rows)},
           'format_metrics':raw['format_metrics'],'judgments_sha256':sha256(folder/'judgments.jsonl'),
           'annotation_config_sha256':sha256(folder/'annotation_config.json'),
           'limitations':config['limitations']}
    wins,losses=summaries[0]['rag_wins'],summaries[0]['sft_wins']
    value['conclusion']=('На этом наборе RAG чаще улучшает ответы SFT.' if wins>losses else
                          'На этом наборе общего преимущества RAG не подтверждено.')
    neither_ids=[r['id'] for r in results if r['winner']=='neither']
    value['presentation_limitation']=(neither_ids[0]+': оба ответа непригодны; контекст не исключает ошибки.'
                                      if neither_ids else 'контекст не гарантирует правильности каждого утверждения.')
    if profile=='final':
        formats={r['mode']:r for r in raw['format_metrics']}
        value['presentation_limitation']=(f"Формат: SFT {formats['sft']['format_passed']}/{n}, "
            f"RAG {formats['rag']['format_passed']}/{n}. Контекст не исключает фактические ошибки.")
    write_json(folder/'metrics.json',value)
    write_csv(folder/'comparison_by_task.csv',summaries)
    write_csv(folder/'pair_results.csv',results)
    write_csv(folder/'paired_scores.csv',scores)
    examples=['# SFT и SFT+RAG: все оценённые ответы', '',
              'Исходные ответы, относительные решения одного LLM-судьи и сохранённые попытки генерации. Отредактированные ответы вместо исходных не подставлялись.', '']
    by_result={r['id']:r for r in results}
    for q in questions:
        result=by_result[q['id']]
        examples.extend([f"## {q['id']}: {q['question']}", '', f"Предпочтение: {result['winner']}.", ''])
        for model in ['sft','rag']:
            row=answers[model][q['id']]
            examples.extend(['### '+('SFT' if model=='sft' else 'SFT + RAG'), '', row['answer'], '',
                             f"Формат: {row['format_ok']}. Попыток: {row.get('attempt_count',1)}.", ''])
            if row.get('attempt_count',1)>1:
                examples.extend(['Первая попытка:', '', row['attempts'][0]['answer'], ''])
        examples.extend(['### Обоснование', '', result['reason'], ''])
    (folder/'qualitative_examples.md').write_text('\n'.join(examples),encoding='utf-8',newline='\n')
    plot(folder,summaries)
    return value


def plot(folder,summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,3.8))
    names=[f"{label} ({row['n']})" for label,row in zip(['All','Care','Diagnosis'],summaries)]
    left=[0,0,0]
    for key,label,color in [('rag_wins','RAG wins','#218c74'),('ties','Tie','#b2bec3'),
                             ('sft_wins','SFT wins','#d98b39'),('neither','Neither','#ad5260')]:
        values=[r[key] for r in summaries]
        ax.barh(names,values,left=left,color=color,label=label)
        for i,n in enumerate(values):
            if n: ax.text(left[i]+n/2,i,str(n),ha='center',va='center')
        left=[a+b for a,b in zip(left,values)]
    ax.invert_yaxis(); ax.set_xlabel('Number of questions')
    ax.set_title('SFT vs SFT + RAG: authored test, one LLM judge',pad=34)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=4,frameon=False)
    fig.tight_layout(); fig.savefig(folder/'win_rates.png',dpi=180); plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--profile',choices=['original','final'],default='original')
    args=parser.parse_args()
    import json
    print(json.dumps(summarize(args.project_root,args.profile)['summaries'],indent=2))

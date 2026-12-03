"""Analyze complete, paired base/Instruct prediction files without model inference.

Example:
  python scripts/analyze_base_instruct_rebuttal.py --root . --output-dir .local/rebuttal/base_instruct \
    --pair outputs/direct_prompting/base_instruct_rebuttal/qwen_2_5_3b_base.jsonl outputs/direct_prompting/base_instruct_rebuttal/qwen_2_5_3b_instruct_fresh.jsonl
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

TASKS = ['sentiment', 'nli', 'qa', 'mcqa']
DIALECTS = ['PNB', 'PNN', 'PNT1', 'PNT2', 'PNT3', 'PNT4']
CANDIDATES = {
    'sentiment': {'anger', 'disgust', 'enjoyment', 'fear', 'sadness', 'surprise', 'other'},
    'nli': {'entailment', 'neutral', 'contradiction'},
    'mcqa': {'a', 'b', 'c', 'd'},
}


def normalize_answer(value):
    # Same conventions as notebooks/EDA.ipynb.
    if isinstance(value, list):
        value = value[0] if value else ''
    if value is None:
        return ''
    text = re.sub(r'\s+', ' ', str(value).lower().strip())
    return re.sub(r'[\.,;:!?\(\)\[\]\{\}"\'`]+', '', text).strip()


def exact_match(prediction, gold):
    golds = gold if isinstance(gold, list) else [gold]
    return float(any(normalize_answer(prediction) == normalize_answer(g) for g in golds))


def token_f1(prediction, gold):
    if isinstance(gold, list):
        return max([token_f1(prediction, g) for g in gold] or [0.0])
    pred_tokens, gold_tokens = normalize_answer(prediction).split(), normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred_tokens), overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def strict_json(raw):
    try:
        return isinstance(json.loads(raw), dict)
    except (ValueError, TypeError):
        return False


def load_predictions(path, cases):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    expected = {(c['task'], c['id'], v) for c in cases for v in c['variants']}
    keys = [(r['task'], r['id'], r.get('dialect_group') or r['variant']) for r in rows]
    assert len(keys) == len(set(keys)) == 2800, f'Duplicates or incomplete file: {path}'
    assert set(keys) == expected, f'Coverage mismatch: {path}'
    assert len({r['model_id'] for r in rows}) == 1, f'Mixed models: {path}'
    assert all(r['prompt_strategy'] == 'direct' for r in rows), path
    gold_by_id = {(c['task'], c['id']): c.get('label') or c.get('reference') or c.get('answers') for c in cases}
    for row, key in zip(rows, keys):
        assert row['gold'] == gold_by_id[key[:2]], f'Gold mismatch: {key}'
        row['variant'] = key[2]
        row['score'] = token_f1(row['prediction'], row['gold']) if row['task'] == 'qa' else exact_match(row['prediction'], row['gold'])
        row['correct'] = exact_match(row['prediction'], row['gold'])
        row['normalized_prediction'] = normalize_answer(row['prediction'])
        row['strict_json'] = strict_json(row.get('raw_output', ''))
        row['valid_label'] = normalize_answer(row['prediction']) in CANDIDATES[row['task']] if row['task'] in CANDIDATES else np.nan
    frame = pd.DataFrame(rows)
    return frame, {r['model_id'] for r in rows}.pop()


def task_arrays(frame, task):
    cohort = frame[frame.task.eq(task)]
    scores = cohort.pivot(index='id', columns='variant', values='score').sort_index()
    correct = cohort.pivot(index='id', columns='variant', values='correct').sort_index()
    predictions = cohort.pivot(index='id', columns='variant', values='normalized_prediction').sort_index()
    assert len(scores) == 100 and scores.shape[1] == 7
    standard = scores['standard'].to_numpy()
    dialect = scores[DIALECTS].to_numpy()
    harmful = correct['standard'].to_numpy()[:, None] * (1 - correct[DIALECTS].to_numpy())
    beneficial = (1 - correct['standard'].to_numpy()[:, None]) * correct[DIALECTS].to_numpy()
    flips = predictions[DIALECTS].to_numpy() != predictions['standard'].to_numpy()[:, None]
    diagnostics = {
        'Standard': 100 * standard.mean(), 'Dialect mean': 100 * dialect.mean(),
        'Drop': 100 * (standard - dialect.mean(axis=1)).mean(),
        'Harmful flip': 100 * harmful.mean(), 'Beneficial flip': 100 * beneficial.mean(),
        'Prediction flip': 100 * flips.mean(),
        'Strict JSON': 100 * cohort['strict_json'].mean(),
        'Valid label': 100 * cohort['valid_label'].mean(),
        'Hit token cap': 100 * cohort.get('hit_token_cap', pd.Series(dtype=float)).mean(),
        'Standard correct n (QA: EM)': int(correct['standard'].sum()),
        'Standard n': 100, 'Dialect n': 600,
    }
    return scores.index.tolist(), standard - dialect.mean(axis=1), diagnostics


def analyze(root, pairs, output_dir, bootstrap_samples=5000):
    cases_path = root / 'data/Finalized/probe_dialects.jsonl'
    cases = [json.loads(line) for line in cases_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    assert Counter(c['task'] for c in cases) == Counter({t: 100 for t in TASKS})
    output_dir.mkdir(parents=True, exist_ok=True)
    summary, contrasts, dialect_rows, sources = [], [], [], []
    rng = np.random.default_rng(20261029)
    for base_path, instruct_path in pairs:
        frames = []
        for role, relative_path in [('Base', base_path), ('Instruct', instruct_path)]:
            path = root / relative_path
            frame, model_id = load_predictions(path, cases)
            frames.append((frame, model_id))
            sources.append({'role': role, 'path': str(relative_path), 'model_id': model_id,
                            'normalized_sha256': hashlib.sha256(path.read_text(encoding='utf-8').encode()).hexdigest()})
            for task in TASKS:
                _, _, diagnostic = task_arrays(frame, task)
                summary.append({'Model': model_id, 'Role': role, 'Task': task, **diagnostic})
                for dialect in DIALECTS:
                    cohort = frame[frame.task.eq(task)]
                    standard = cohort[cohort.variant.eq('standard')]['score'].mean()
                    score = cohort[cohort.variant.eq(dialect)]['score'].mean()
                    dialect_rows.append({'Model': model_id, 'Role': role, 'Task': task,
                                         'Dialect': dialect, 'Score': 100*score, 'Drop': 100*(standard-score)})
        for task in TASKS:
            ids_base, gaps_base, _ = task_arrays(frames[0][0], task)
            ids_it, gaps_it, _ = task_arrays(frames[1][0], task)
            assert ids_base == ids_it
            differences = gaps_base - gaps_it
            indices = rng.integers(0, len(differences), size=(bootstrap_samples, len(differences)))
            low, high = np.quantile(differences[indices].mean(axis=1), [.025, .975])
            contrasts.append({'Base': frames[0][1], 'Instruct': frames[1][1], 'Task': task,
                              'Gap reduction (base minus instruct), pp': 100*differences.mean(),
                              'CI low': 100*low, 'CI high': 100*high})
    summary_df, contrasts_df = pd.DataFrame(summary), pd.DataFrame(contrasts)
    summary_df.to_csv(output_dir / 'task_metrics.csv', index=False)
    contrasts_df.to_csv(output_dir / 'gap_contrasts.csv', index=False)
    pd.DataFrame(dialect_rows).to_csv(output_dir / 'dialect_metrics.csv', index=False)
    compact = summary_df[['Model', 'Role']].drop_duplicates().copy()
    for task in TASKS:
        compact[task] = [
            ' / '.join(f'{float(r[col]):.1f}' for col in ['Standard','Dialect mean','Drop'])
            for _, r in summary_df[summary_df.Task.eq(task)].iterrows()
        ]
    compact.to_csv(output_dir / 'comparison_table.csv', index=False)
    compact.to_latex(output_dir / 'comparison_table.tex', index=False, escape=True)
    text = '| Model | Role | ER | NLI | QA | MCQA |\n|---|---|---:|---:|---:|---:|\n'
    for row in compact.itertuples(index=False, name=None):
        text += '| ' + ' | '.join(map(str, row)) + ' |\n'
    (output_dir / 'comparison_table.md').write_text(text, encoding='utf-8')
    (output_dir / 'analysis_metadata.json').write_text(json.dumps({
        'dataset': str(cases_path), 'dataset_sha256': hashlib.sha256(cases_path.read_bytes()).hexdigest(),
        'sources': sources, 'bootstrap_samples': bootstrap_samples, 'bootstrap_seed': 20261029,
        'bootstrap_unit': 'source case within task, paired between models; all six dialects retained',
        'units': 'percent scores and percentage-point drops; QA uses best-reference token F1',
        'caveats': ['Generation applies tokenizer-provided chat templates to both base and Instruct; their default system messages differ. The separate classification diagnostic uses identical raw prompts.',
                    'Measures checkpoint-level post-training differences, not isolated SFT effects.',
                    'Small gaps can reflect poor standard performance or output compliance.',
                    'Cached runs may differ in numerical/software settings; inspect pilot agreement.'],
    }, indent=2), encoding='utf-8')
    print(text)
    print(contrasts_df.to_string(index=False))
    return summary_df, contrasts_df


def analyze_candidates(root, pairs, output_dir, bootstrap_samples=5000):
    """Three-task diagnostic using the same raw prompts and candidate scoring."""
    cases = [json.loads(line) for line in (root / 'data/Finalized/probe_dialects.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    cohort = [c for c in cases if c['task'] in CANDIDATES]
    expected = {(c['task'], c['id'], v) for c in cohort for v in c['variants']}
    golds = {(c['task'], c['id']): c['label'] for c in cohort}
    summary, contrasts = [], []
    rng = np.random.default_rng(20261029)
    for base_path, instruct_path in pairs:
        frames, prompt_hashes = [], []
        for role, path in [('Base', base_path), ('Instruct', instruct_path)]:
            rows = [json.loads(line) for line in (root / path).read_text(encoding='utf-8').splitlines() if line.strip()]
            keys = [(r['task'],r['id'],r['variant']) for r in rows]
            assert len(keys) == len(set(keys)) == 2100 and set(keys) == expected
            assert len({r['model_id'] for r in rows}) == 1
            hashes = {}
            for row, key in zip(rows, keys):
                assert row['scoring_protocol'] == 'common_raw_prompt_candidate_mean_logprob'
                assert row['gold'] == golds[key[:2]]
                assert {normalize_answer(s) for s in row['label_logprobs']} == CANDIDATES[row['task']]
                assert all(np.isfinite(s) for s in row['label_logprobs'].values())
                assert row['prediction'] == max(row['label_logprobs'],key=row['label_logprobs'].get)
                row['correct'] = row['score'] = exact_match(row['prediction'],row['gold'])
                row['normalized_prediction'] = normalize_answer(row['prediction'])
                row['strict_json'], row['valid_label'] = np.nan, True
                hashes[key] = row['prompt_sha256']
            prompt_hashes.append(hashes)
            frame, model_id = pd.DataFrame(rows), rows[0]['model_id']
            frames.append((frame,model_id))
            for task in CANDIDATES:
                _, _, diagnostic = task_arrays(frame,task)
                summary.append({'Model':model_id,'Role':role,'Task':task,
                                **{col:diagnostic[col] for col in ['Standard','Dialect mean','Drop','Harmful flip','Beneficial flip','Prediction flip']}})
        assert prompt_hashes[0] == prompt_hashes[1], 'Base and Instruct prompt text differs'
        for task in CANDIDATES:
            ids_base, gaps_base, _ = task_arrays(frames[0][0],task)
            ids_it, gaps_it, _ = task_arrays(frames[1][0],task)
            assert ids_base == ids_it
            difference = gaps_base-gaps_it
            indices = rng.integers(0,len(difference),size=(bootstrap_samples,len(difference)))
            low, high = np.quantile(difference[indices].mean(axis=1),[.025,.975])
            contrasts.append({'Base':frames[0][1],'Instruct':frames[1][1],'Task':task,
                              'Gap reduction (base minus instruct), pp':100*difference.mean(),
                              'CI low':100*low,'CI high':100*high})
    output_dir.mkdir(parents=True,exist_ok=True)
    frame, contrast_frame = pd.DataFrame(summary), pd.DataFrame(contrasts)
    frame.to_csv(output_dir/'candidate_task_metrics.csv',index=False)
    contrast_frame.to_csv(output_dir/'candidate_gap_contrasts.csv',index=False)
    compact = frame[['Model','Role']].drop_duplicates().copy()
    for task in CANDIDATES:
        compact[task] = [' / '.join(f'{float(row[col]):.1f}' for col in ['Standard','Dialect mean','Drop']) for _,row in frame[frame.Task.eq(task)].iterrows()]
    compact.to_csv(output_dir/'candidate_comparison_table.csv',index=False)
    compact.to_latex(output_dir/'candidate_comparison_table.tex',index=False,escape=True)
    text='| Model | Role | ER | NLI | MCQA |\n|---|---|---:|---:|---:|\n'
    for row in compact.itertuples(index=False,name=None):
        text += '| '+' | '.join(map(str,row))+' |\n'
    (output_dir/'candidate_comparison_table.md').write_text(text,encoding='utf-8')
    (output_dir/'candidate_analysis_metadata.json').write_text(json.dumps({
        'pairs': pairs, 'bootstrap_samples':bootstrap_samples, 'bootstrap_seed':20261029,
        'bootstrap_unit':'source case within task, paired between checkpoints, six dialects retained',
        'protocol':'Identical plain direct prompt for base and Instruct; mean conditional token log-probability of complete JSON label candidates.',
        'coverage_per_checkpoint':{'source_cases':300,'standard':300,'dialect':1800},
        'interpretation':'Classification diagnostic separating generation/format compliance from candidate ranking; differs from the main native-interface generation protocol.',
    },indent=2),encoding='utf-8')
    print(text)
    print(contrast_frame.to_string(index=False))
    return frame, contrast_frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pair', nargs=2, action='append', required=True, metavar=('BASE_JSONL', 'INSTRUCT_JSONL'))
    parser.add_argument('--candidate-pair', nargs=2, action='append', metavar=('BASE_JSONL', 'INSTRUCT_JSONL'))
    args = parser.parse_args()
    analyze(args.root, args.pair, args.output_dir)
    if args.candidate_pair:
        analyze_candidates(args.root,args.candidate_pair,args.output_dir)

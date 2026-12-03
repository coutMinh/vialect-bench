import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])

with app.setup:
    import json
    import os
    import sys
    import time
    import subprocess
    import hashlib
    from pathlib import Path
    import torch
    import numpy as np
    import pandas as pd
    from transformers import AutoTokenizer, AutoModelForCausalLM

    ROOT = Path('/marimo/vialectbench_rebuttal')
    if not ROOT.exists():
        subprocess.run(['git', 'clone', '--single-branch', '--branch', 'rebuttal/cleanup', 'https://github.com/coutMinh/Dialectal-Robustness-of-LLMs-under-Meaning-Preserving-Vietnamese-Variation.git', str(ROOT)], check=True)
    subprocess.run(['git', '-C', str(ROOT), 'checkout', 'f7fd8ce399277558027bf4a7c7f09d3a564da6e5'], check=True)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.prompting import build_prompt, parse_prediction
    RESULTS = ROOT / 'rebuttal_base_instruct'
    RESULTS.mkdir(exist_ok=True)
    print('GPU:', torch.cuda.get_device_name(0))
    print('Versions:', torch.__version__, __import__('transformers').__version__)
    print('CUDA smoke test:', (torch.ones(4, device='cuda') + 1).tolist())
    cases = [json.loads(line) for line in (ROOT / 'data/Finalized/probe_dialects.jsonl').read_text().splitlines() if line.strip()]
    assert len(cases) == 400
    assert all(len(c['variants']) == 7 for c in cases)
    for _file in ['data/Finalized/probe_dialects.jsonl', 'outputs/direct_prompting/qwen_2_5_3b_instruct.jsonl']:
        _text = (ROOT / _file).read_text().replace('\r\n', '\n')
        print(_file, 'normalized SHA256:', hashlib.sha256(_text.encode()).hexdigest())
    print('Ready:', len(cases), 'cases')



@app.cell
def _():
    import marimo as mo
    mo.md('''# VialectBench: base versus Instruct

    Full frozen benchmark: 400 source cases, 100 per task, each with standard Vietnamese and six dialect variants. Four fresh checkpoints: Qwen2.5 3B/7B, base/Instruct. Model inference ran on the Molab GPU.

    Generation uses the repository's direct prompts and parser, greedy decoding, FP16, SDPA, batch size 16, and at most 48 new tokens. Tokenizer-provided formatting is applied when available, matching the existing runner. See prompt_interfaces.json for exact templates and whether formatting changes the raw prompt.

    Each task cell is Standard / Dialect mean / Drop. ER/NLI/MCQA use accuracy; QA uses best-reference token F1. Drop = standard minus mean of six dialects, in percentage points. Each task has 100 standard and 600 dialect predictions per checkpoint. Bootstrap contrasts resample source cases and retain all six dialects and both checkpoints.

    The separate classification diagnostic uses identical plain prompts for both checkpoints and ranks complete JSON label candidates by mean conditional token log-probability. It does not require generated-answer parsing. QA is not included in that diagnostic.

    These are checkpoint-level post-training comparisons. Small gaps can reflect poor task performance or output compliance. They do not isolate SFT from other post-training stages or reveal undisclosed pretraining dialect proportions.
    ''')
    return (mo,)


@app.cell
def runner():
    import gc
    import platform
    import re
    from datetime import datetime, timezone
    from huggingface_hub import hf_hub_download, get_token

    def load_checkpoint(model_id):
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.padding_side = 'left'
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
        print('Loaded', model_id, 'revision', model.config._commit_hash, flush=True)
        return tokenizer, model

    def make_items(tokenizer, selected_cases):
        items = []
        for case in selected_cases:
            for variant, value in case['variants'].items():
                prompt = build_prompt(case, variant, value, prompt_strategy='direct')
                if tokenizer.chat_template:
                    formatted = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
                else:
                    formatted = prompt
                items.append({'case': case, 'variant': variant, 'prompt': prompt, 'formatted': formatted})
        encoded = tokenizer([item['formatted'] for item in items], add_special_tokens=True)['input_ids']
        for item, tokens in zip(items, encoded):
            item['tokens'] = tokens
        return sorted(items, key=lambda item: len(item['tokens']))

    def run_predictions(tokenizer, model, model_id, slug, selected_cases, batch_size=16, max_new_tokens=48):
        items = make_items(tokenizer, selected_cases)
        path = RESULTS / (slug + '.jsonl')
        existing = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    assert row['model_id'] == model_id
                    existing[(row['task'], row['id'], row['variant'])] = row
        pending = [item for item in items if (item['case']['task'], item['case']['id'], item['variant']) not in existing]
        lengths = [len(item['tokens']) for item in items]
        meta = {'model_id': model_id, 'revision': model.config._commit_hash,
                'tokenizer_revision': tokenizer.init_kwargs.get('_commit_hash'),
                'dtype': str(model.dtype), 'attention': 'sdpa', 'max_new_tokens': max_new_tokens,
                'do_sample': False, 'batch_size': batch_size, 'prompt_strategy': 'direct',
                'interface': 'native_chat' if tokenizer.chat_template else 'raw_completion',
                'torch': torch.__version__, 'transformers': __import__('transformers').__version__,
                'gpu': torch.cuda.get_device_name(0), 'python': platform.python_version(),
                'started_at_utc': datetime.now(timezone.utc).isoformat(),
                'input_tokens_min_max': [min(lengths), max(lengths)],
                'data_sha256': hashlib.sha256((ROOT / 'data/Finalized/probe_dialects.jsonl').read_bytes()).hexdigest(),
                'resumed_rows': len(existing), 'new_rows': len(pending)}
        print('RUN', slug, 'pending', len(pending), 'lengths', np.quantile(lengths,[0,.5,.9,1]).tolist(), flush=True)
        eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos)
        started = time.monotonic()
        completed = 0
        with path.open('a', encoding='utf-8') as handle:
            for start in range(0, len(pending), batch_size):
                batch = pending[start:start+batch_size]
                inputs = tokenizer.pad({'input_ids': [item['tokens'] for item in batch]}, padding=True, return_tensors='pt').to('cuda')
                width = inputs['input_ids'].shape[1]
                with torch.inference_mode():
                    outputs = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                        pad_token_id=tokenizer.pad_token_id, eos_token_id=list(eos_ids), use_cache=True)
                for item, output in zip(batch, outputs[:, width:].tolist()):
                    count = next((i+1 for i, tok in enumerate(output) if tok in eos_ids), len(output))
                    ended = any(tok in eos_ids for tok in output[:count])
                    raw = tokenizer.decode(output[:count], skip_special_tokens=True).strip()
                    case = item['case']
                    prediction = parse_prediction(case['task'], raw)
                    row = {'id': case['id'], 'task': case['task'], 'variant': item['variant'],
                           'dialect_group': item['variant'], 'model_id': model_id, 'model_name': slug,
                           'dataset_part': 'finalized', 'prompt_strategy': 'direct',
                           'gold': case.get('label') or case.get('reference') or case.get('answers'),
                           'prediction': prediction, 'raw_output': raw,
                           'input_tokens': len(item['tokens']), 'output_tokens': count,
                           'hit_token_cap': count == max_new_tokens and not ended,
                           'prompt_sha256': hashlib.sha256(item['prompt'].encode()).hexdigest()}
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                handle.flush()
                completed += len(batch)
                elapsed = time.monotonic() - started
                print(f'{slug}: {completed}/{len(pending)} new rows, {elapsed:.1f}s, {completed/elapsed:.2f} rows/s', flush=True)
        meta.update(elapsed_seconds=time.monotonic()-started, finished_at_utc=datetime.now(timezone.utc).isoformat())
        (RESULTS / (slug + '.metadata.json')).write_text(json.dumps(meta, indent=2))
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    pilot_cases = []
    for _task in ['sentiment','nli','qa','mcqa']:
        _cohort = [c for c in cases if c['task'] == _task]
        pilot_cases.append(_cohort[0])
        _longest = max(_cohort, key=lambda c: len(build_prompt(c,'standard',c['variants']['standard'])))
        if _longest['id'] != _cohort[0]['id']:
            pilot_cases.append(_longest)
    print('Pilot:', len(pilot_cases), 'cases', len(pilot_cases)*7, 'predictions')
    print('HF cached authentication available:', bool(get_token()))
    try:
        hf_hub_download('meta-llama/Llama-3.2-3B', 'config.json')
        llama_accessible = True
    except Exception as _access_error:
        llama_accessible = False
        print('Llama access:', type(_access_error).__name__)

    return load_checkpoint, pilot_cases, re, run_predictions


@app.cell
def load_qwen(load_checkpoint):
    qwen_tokenizer, qwen_model = load_checkpoint('Qwen/Qwen2.5-3B')
    return qwen_model, qwen_tokenizer


@app.cell
def pilot_qwen(pilot_cases, qwen_model, qwen_tokenizer, run_predictions):
    qwen_pilot = run_predictions(qwen_tokenizer, qwen_model, 'Qwen/Qwen2.5-3B', 'qwen_2_5_3b_base_pilot', pilot_cases)
    print([(r['task'],r['variant'],r['prediction'],r['raw_output'][:150]) for r in qwen_pilot if r['variant']=='standard'])
    return


@app.cell
def full_qwen_base(qwen_model, qwen_tokenizer, run_predictions):
    qwen_base_rows = run_predictions(qwen_tokenizer, qwen_model, 'Qwen/Qwen2.5-3B', 'qwen_2_5_3b_base', cases)
    return


@app.cell
def load_qwen_instruct(load_checkpoint):
    qwen_it_tokenizer, qwen_it_model = load_checkpoint('Qwen/Qwen2.5-3B-Instruct')
    return qwen_it_model, qwen_it_tokenizer


@app.cell
def check_cached_instruct(
    pilot_cases,
    qwen_it_model,
    qwen_it_tokenizer,
    run_predictions,
):
    qwen_it_pilot = run_predictions(qwen_it_tokenizer, qwen_it_model, 'Qwen/Qwen2.5-3B-Instruct', 'qwen_2_5_3b_instruct_pilot', pilot_cases)
    cached_qwen = [json.loads(line) for line in (ROOT / 'outputs/direct_prompting/qwen_2_5_3b_instruct.jsonl').read_text().splitlines() if line.strip()]
    _cache = {(r['task'],r['id'],r['variant']):r for r in cached_qwen}
    pilot_agreement = []
    for _task in ['sentiment','nli','qa','mcqa']:
        _rows = [r for r in qwen_it_pilot if r['task']==_task]
        _same = sum(r['prediction']==_cache[(r['task'],r['id'],r['variant'])]['prediction'] for r in _rows)
        pilot_agreement.append({'task':_task,'identical_predictions':_same,'n':len(_rows)})
    print('INSTRUCT PILOT AGREEMENT', pilot_agreement)
    (RESULTS / 'instruct_pilot_agreement.json').write_text(json.dumps(pilot_agreement,indent=2))

    return


@app.cell
def full_qwen_instruct(qwen_it_model, qwen_it_tokenizer, run_predictions):
    qwen_it_rows = run_predictions(qwen_it_tokenizer, qwen_it_model, 'Qwen/Qwen2.5-3B-Instruct', 'qwen_2_5_3b_instruct_fresh', cases)
    return


@app.cell
def qwen_analysis():
    from scripts.analyze_base_instruct_rebuttal import analyze
    qwen_summary, qwen_contrasts = analyze(ROOT, [('rebuttal_base_instruct/qwen_2_5_3b_base.jsonl', 'rebuttal_base_instruct/qwen_2_5_3b_instruct_fresh.jsonl')], RESULTS / 'analysis_qwen')
    print(qwen_summary[['Model','Task','Strict JSON','Valid label','Hit token cap']].to_string(index=False))

    return (analyze,)


@app.cell
def load_qwen7(load_checkpoint):
    qwen7_tokenizer, qwen7_model = load_checkpoint('Qwen/Qwen2.5-7B')
    return qwen7_model, qwen7_tokenizer


@app.cell
def full_qwen7_base(qwen7_model, qwen7_tokenizer, run_predictions):
    qwen7_base_rows = run_predictions(qwen7_tokenizer, qwen7_model, 'Qwen/Qwen2.5-7B', 'qwen_2_5_7b_base', cases)
    return


@app.cell
def load_qwen7_instruct(load_checkpoint):
    qwen7_it_tokenizer, qwen7_it_model = load_checkpoint('Qwen/Qwen2.5-7B-Instruct')
    return qwen7_it_model, qwen7_it_tokenizer


@app.cell
def full_qwen7_instruct(qwen7_it_model, qwen7_it_tokenizer, run_predictions):
    qwen7_it_rows = run_predictions(qwen7_it_tokenizer, qwen7_it_model, 'Qwen/Qwen2.5-7B-Instruct', 'qwen_2_5_7b_instruct_fresh', cases)
    return


@app.cell
def all_analysis(analyze):
    all_summary, all_contrasts = analyze(ROOT, [
        ('rebuttal_base_instruct/qwen_2_5_3b_base.jsonl', 'rebuttal_base_instruct/qwen_2_5_3b_instruct_fresh.jsonl'),
        ('rebuttal_base_instruct/qwen_2_5_7b_base.jsonl', 'rebuttal_base_instruct/qwen_2_5_7b_instruct_fresh.jsonl')], RESULTS / 'analysis')
    print(all_summary[['Model','Task','Strict JSON','Valid label','Hit token cap']].to_string(index=False))

    return (all_summary,)


@app.function
def run_candidate_scoring(tokenizer, model, model_id, slug, selected_cases, batch_size=64):
    candidates = {'sentiment': ['Anger','Disgust','Enjoyment','Fear','Sadness','Surprise','Other'], 'nli': ['entailment','neutral','contradiction'], 'mcqa': ['A','B','C','D']}
    path = RESULTS / (slug + '_candidate_scoring.jsonl')
    assert not path.exists(), 'Use a new slug to preserve prior candidate scores'
    work = []
    records = []
    for case in selected_cases:
        task = case['task']
        if task not in candidates:
            continue
        for variant, value in case['variants'].items():
            prompt = build_prompt(case, variant, value, prompt_strategy='direct')
            prefix = tokenizer(prompt, add_special_tokens=True)['input_ids']
            record = {'id':case['id'], 'task':task, 'variant':variant, 'dialect_group':variant,
                      'model_id':model_id, 'model_name':slug, 'dataset_part':'finalized',
                      'prompt_strategy':'direct', 'scoring_protocol':'common_raw_prompt_candidate_mean_logprob',
                      'gold':case.get('label'), 'label_logprobs':{}, 'label_sequence_logprobs':{},
                      'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
            records.append(record)
            for label in candidates[task]:
                key = 'answer' if task=='mcqa' else 'label'
                completion = json.dumps({key:label},ensure_ascii=False,separators=(',',':'))
                suffix = tokenizer(completion,add_special_tokens=False)['input_ids']
                work.append((prefix+suffix, len(suffix), record, label))
    work.sort(key=lambda item:len(item[0]))
    started = time.monotonic()
    for start in range(0,len(work),batch_size):
        batch = work[start:start+batch_size]
        inputs = tokenizer.pad({'input_ids':[item[0] for item in batch]},padding=True,return_tensors='pt').to('cuda')
        positions = inputs['attention_mask'].cumsum(-1)-1
        positions.masked_fill_(inputs['attention_mask']==0,0)
        longest = max(item[1] for item in batch)
        with torch.inference_mode():
            logits = model(**inputs, position_ids=positions, logits_to_keep=longest+1, use_cache=False).logits[:,:-1,:]
            targets = inputs['input_ids'][:,-longest:]
            token_scores = torch.log_softmax(logits.float(),dim=-1).gather(-1,targets.unsqueeze(-1)).squeeze(-1)
            counts = torch.tensor([item[1] for item in batch],device='cuda')
            mask = torch.arange(longest,device='cuda')[None,:] >= longest-counts[:,None]
            sequence_scores = (token_scores*mask).sum(dim=1).tolist()
        for item, sequence_score in zip(batch,sequence_scores):
            item[2]['label_sequence_logprobs'][item[3]] = sequence_score
            item[2]['label_logprobs'][item[3]] = sequence_score/item[1]
        if start % (batch_size*20)==0 or start+batch_size>=len(work):
            print(slug,'candidate sequences',min(start+batch_size,len(work)),'/',len(work),'seconds',round(time.monotonic()-started,1),flush=True)
        del logits, token_scores
    # Independent full-sequence reference checks for one item from each task.
    checks=[]
    for task in candidates:
        item=next(item for item in work if item[2]['task']==task)
        ids=torch.tensor([item[0]],device='cuda')
        with torch.inference_mode():
            logits=model(input_ids=ids,use_cache=False).logits[0]
            selected=logits[-item[1]-1:-1].float()
            reference=torch.log_softmax(selected,dim=-1).gather(-1,ids[0,-item[1]:,None]).sum().item()/item[1]
        scored=item[2]['label_logprobs'][item[3]]
        checks.append({'task':task,'reference':reference,'batched':scored,'absolute_error':abs(reference-scored)})
        assert abs(reference-scored)<.05, checks
    with path.open('w',encoding='utf-8') as handle:
        for record in records:
            record['prediction']=max(record['label_logprobs'],key=record['label_logprobs'].get)
            handle.write(json.dumps(record,ensure_ascii=False)+'\n')
    metadata={'model_id':model_id,'revision':model.config._commit_hash,'dtype':str(model.dtype),'batch_size':batch_size,
              'elapsed_seconds':time.monotonic()-started,'records':len(records),'candidate_sequences':len(work),
              'protocol':'Same unwrapped direct prompt for base and Instruct. Rank complete JSON label candidates by mean conditional token log-probability, matching the repository candidate-normalization convention.',
              'reference_checks':checks,'torch':torch.__version__,'transformers':__import__('transformers').__version__}
    (RESULTS/(slug+'_candidate_scoring.metadata.json')).write_text(json.dumps(metadata,indent=2))
    print('REFERENCE CHECKS',checks,flush=True)
    return records


@app.cell
def qwen_2_5_3b_base_candidate_run(qwen_model, qwen_tokenizer):
    qwen_2_5_3b_base_candidate_rows = run_candidate_scoring(qwen_tokenizer, qwen_model, 'Qwen/Qwen2.5-3B', 'qwen_2_5_3b_base', cases)
    return


@app.cell
def qwen_2_5_3b_instruct_candidate_run(qwen_it_model, qwen_it_tokenizer):
    qwen_2_5_3b_instruct_candidate_rows = run_candidate_scoring(qwen_it_tokenizer, qwen_it_model, 'Qwen/Qwen2.5-3B-Instruct', 'qwen_2_5_3b_instruct', cases)
    return


@app.cell
def qwen_2_5_7b_base_candidate_run(qwen7_model, qwen7_tokenizer):
    qwen_2_5_7b_base_candidate_rows = run_candidate_scoring(qwen7_tokenizer, qwen7_model, 'Qwen/Qwen2.5-7B', 'qwen_2_5_7b_base', cases)
    return


@app.cell
def qwen_2_5_7b_instruct_candidate_run(qwen7_it_model, qwen7_it_tokenizer):
    qwen_2_5_7b_instruct_candidate_rows = run_candidate_scoring(qwen7_it_tokenizer, qwen7_it_model, 'Qwen/Qwen2.5-7B-Instruct', 'qwen_2_5_7b_instruct', cases)
    return


@app.cell
def candidate_analysis():
    from scripts.analyze_base_instruct_rebuttal import analyze_candidates
    candidate_summary, candidate_contrasts = analyze_candidates(ROOT, [
        ('rebuttal_base_instruct/qwen_2_5_3b_base_candidate_scoring.jsonl', 'rebuttal_base_instruct/qwen_2_5_3b_instruct_candidate_scoring.jsonl'),
        ('rebuttal_base_instruct/qwen_2_5_7b_base_candidate_scoring.jsonl', 'rebuttal_base_instruct/qwen_2_5_7b_instruct_candidate_scoring.jsonl')], RESULTS / 'analysis')

    return (candidate_summary,)


@app.cell
def comparison_view(mo):
    mo.md((RESULTS / 'analysis/comparison_table.md').read_text() + '\nGeneration: each task cell is **Standard / Dialect mean / Drop**. See task_metrics.csv for formatting diagnostics and gap_contrasts.csv for bootstrap intervals.\n\n### Common-prompt candidate-scoring diagnostic\n\n' + (RESULTS / 'analysis/candidate_comparison_table.md').read_text() + '\nClassification only; identical plain prompts for base and Instruct. See candidate_gap_contrasts.csv for bootstrap intervals.')
    return


@app.cell
def download_bundle(all_summary, candidate_summary, mo, re):
    import zipfile
    assert len(all_summary) == 16 and len(candidate_summary) == 12
    bundle_files = [(p, 'results/' + str(p.relative_to(RESULTS))) for p in RESULTS.rglob('*') if p.is_file() and p.suffix != '.zip']
    bundle_files += [(ROOT / rel, rel) for rel in ['scripts/analyze_base_instruct_rebuttal.py', 'scripts/run_base_instruct_rebuttal.py', 'src/prompting.py', 'data/Finalized/probe_dialects.jsonl', 'outputs/direct_prompting/qwen_2_5_3b_instruct.jsonl', 'outputs/direct_prompting/qwen_2_5_7b_instruct.jsonl']]
    bundle_files.append((Path('/marimo/notebook.py'), 'notebooks/base_instruct_rebuttal.py'))
    bundle_manifest = {rel: hashlib.sha256(p.read_bytes()).hexdigest() for p, rel in bundle_files}
    bundle_path = RESULTS / 'base_instruct_rebuttal_bundle.zip'
    with zipfile.ZipFile(bundle_path,'w',compression=zipfile.ZIP_DEFLATED) as _archive:
        for _path,_relative in bundle_files:
            if _path.suffix == '.py':
                assert not re.search(r'hf_[A-Za-z0-9]{20,}',_path.read_text()), 'Credential pattern found in source'
            _archive.write(_path,_relative)
        _archive.writestr('bundle_manifest.json',json.dumps(bundle_manifest,indent=2))
    print('Export bundle:',bundle_path,bundle_path.stat().st_size,'bytes')
    mo.download(data=bundle_path.read_bytes(),filename=bundle_path.name,mimetype='application/zip',label='Download experiment bundle')

    return


if __name__ == "__main__":
    app.run()

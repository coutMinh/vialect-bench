"""Run the rebuttal generation experiment on the remote Molab GPU.

Uses the repository's unchanged prompts/parser, greedy generation, native chat
formatting where supplied by the tokenizer, FP16, and actual left-padded batches.
Generation does not collect label probabilities. The optional candidate-scoring
mode runs a separate three-task diagnostic with identical raw prompts for both
checkpoints. Run analysis separately with analyze_base_instruct_rebuttal.py.
Requires torch, transformers, numpy, and an appropriate CUDA environment.
"""
import argparse
import json
import hashlib
import sys
import time
from pathlib import Path
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import platform
from datetime import datetime, timezone

def load_checkpoint(model_id, revision=None):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--revision', help='Recorded model revision to reproduce a completed run.')
    parser.add_argument('--slug', required=True)
    parser.add_argument('--candidate-scoring', action='store_true', help='Three-task common-prompt candidate likelihood diagnostic instead of generation.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-new-tokens', type=int, default=48)
    args = parser.parse_args()
    ROOT = args.root.resolve()
    RESULTS = args.output_dir.resolve()
    RESULTS.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    from src.prompting import build_prompt, parse_prediction
    cases = [json.loads(line) for line in (ROOT / 'data/Finalized/probe_dialects.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    assert len(cases) == 400 and all(len(c['variants']) == 7 for c in cases)
    tokenizer, model = load_checkpoint(args.model_id, args.revision)
    if args.candidate_scoring:
        run_candidate_scoring(tokenizer, model, args.model_id, args.slug, cases, args.batch_size)
    else:
        run_predictions(tokenizer, model, args.model_id, args.slug, cases, args.batch_size, args.max_new_tokens)

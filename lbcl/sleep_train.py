"""SLEEP main method: native micro1/accum4, QR cache, additive history.

Fixed15, label-token-only CE; no class weighting, clipping, replay, early
stopping, subject routing, history fusion, or BF16 weight merging.
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import digest, inspect_data, write
from .metrics import summarize
from .protocol import settings
from . import evaluation as E
from . import sleep_core as C
from .sleep_evaluation import evaluate_both

SYSTEM = ('You are an expert in EEG signal classification. You will receive '
          '128-fixed-frequency-bin-mean power-spectral-density sleep EEG '
          'features and candidate categories. Please output the correct category label only.')


def fingerprint(modules, history=False):
    h = hashlib.sha256()
    for _, module in modules:
        for adapter in list(module.adapters)[:-1] if history else module.adapters:
            for p in adapter.parameters():
                h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(job):
    if job.get('dataset') != 'SLEEP' or job.get('seed') not in range(5) or job.get('gate'):
        raise ValueError('Expected one full SLEEP main-method job')
    for key, value in settings('SLEEP').items():
        if job.get(key) != value:
            raise ValueError('Main-method setting changed: ' + key)
    manifest, files = inspect_data(job['data'], 'SLEEP')
    if digest(Path(job['data']) / 'manifest.json') != job['data_sha256']:
        raise ValueError('Input manifest changed since planning')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A BF16-capable CUDA device is required')
    started = time.monotonic()
    out = Path(job['output'])
    out.mkdir(parents=True, exist_ok=False)
    seed = job['seed']
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    # Keep native SDPA dispatch, as in the accepted sleep path. Do not force
    # the math backend used for ERP or introduce a new attention kernel here.
    E.CLASSES, E.CONTEXT, E.EVAL_BATCH, E.SYSTEM = 5, 4096, 1, SYSTEM
    subjects = []
    for meta, path in files:
        a = json.loads(path.read_text(encoding='utf8'))
        parts = {s: [r for r in a['rows'] if r['split'] == s]
                 for s in ('train', 'validation', 'outer_test')}
        # Training and internal validation receive no external truth.
        external = [dict(r, output='-1') for r in parts['outer_test']]
        subjects.append(dict(subject=a['subject'], train=parts['train'],
                             validation=parts['validation'], outer_test=external,
                             source_file=str(path), source_sha256=meta['sha256']))
    tok = AutoTokenizer.from_pretrained(job['backbone'], local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    labels = [tok(str(c), add_special_tokens=False)['input_ids'] for c in range(5)]
    if any(len(v) != 1 for v in labels):
        raise ValueError('Each class label must be exactly one token')
    label_ids = [v[0] for v in labels]
    model = AutoModelForCausalLM.from_pretrained(job['backbone'], local_files_only=True,
                dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
    if model.config.max_position_embeddings < 4096:
        raise ValueError('Model context is too short')
    model.config.use_cache = False
    modules = C.inject(model)
    base = [(p, p._version) for p in model.parameters()]

    def encode(row):
        prompt = tok.apply_chat_template(E.messages(row), tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False)['input_ids']
        if len(ids) + 66 > E.CONTEXT:
            raise ValueError('Input exceeds context; silent truncation is forbidden')
        return ids, int(row['output'])

    for a in subjects:
        a['encoded'] = [encode(r) for r in a['train']]

    def logits(item, padded_length):
        prefix, label = item
        tokens = prefix + [label_ids[label], tok.eos_token_id]
        x = torch.tensor([tokens + [tok.pad_token_id] * (padded_length-len(tokens))], device='cuda')
        mask = torch.tensor([[1] * len(tokens) + [0] * (padded_length-len(tokens))], device='cuda')
        position = torch.tensor([len(prefix)-1], device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return model(input_ids=x, attention_mask=mask, use_cache=False,
                         logits_to_keep=position).logits[:, 0, :].float()

    def both(rows):
        bca, records, ll_bca, ll_records = evaluate_both(model, tok, rows, label_ids)
        return dict(BCA=bca, records=records, label_likelihood_BCA=ll_bca,
                    label_likelihood_records=ll_records)

    config = dict(job=job, classes=5, class_names=['Wake', 'N1', 'N2', 'N3+N4', 'REM'],
                  system_prompt=SYSTEM, context=4096, microbatch=1, effective_batch=4,
                  eval_batch=1, gradient_checkpointing=False, clipping=None,
                  history='unchanged additive loop', historical_QR='cached, original sum order',
                  attention='native SDPA dispatch', representation='logPSD128, ascending frequency, .4e',
                  external_evaluation='post-training checkpoint replay; no external model selection',
                  source_manifest=manifest, serialization='BF16 base; FP32 trainable adapters',
                  reproducibility='Refactored portable release; full GPU historical parity not asserted')
    write(out / 'config.json', config)
    inner, outer, history, stage_records = [], [], [], []
    for stage, a in enumerate(subjects, 1):
        params = C.add_subject(modules)
        old_history = fingerprint(modules, history=True)
        initial = [p.detach().cpu().clone() for p in params]
        write(out / f'initialization_stage{stage:02d}.json', dict(stage=stage, seed=seed,
              adapter_sha256=fingerprint(modules), data_selection_seed=0,
              shuffle_seed=1000+a['subject']+100000*seed))
        optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=.01, eps=1e-8)
        gen = torch.Generator().manual_seed(1000+a['subject']+100000*seed)
        stage_start = time.monotonic()
        for epoch in range(1, 16):
            model.train()
            order = DataLoader(range(len(a['encoded'])), batch_size=4, shuffle=True,
                               generator=gen, num_workers=0)
            losses, penalties = [], []
            for step, indices in enumerate(order, 1):
                items = [a['encoded'][i] for i in indices.tolist()]
                padded = max(len(p)+2 for p, _ in items)
                optimizer.zero_grad(set_to_none=True)
                ce_sum = 0.
                for item in items:
                    value = logits(item, padded)
                    target = torch.tensor([label_ids[item[1]]], device='cuda')
                    ce = F.cross_entropy(value, target) / len(items)
                    if not torch.isfinite(ce):
                        raise FloatingPointError('Nonfinite CE')
                    ce.backward()
                    ce_sum += float(ce.detach())
                reg = .1 * sum(m.orthogonal_penalty() for _, m in modules)
                if not torch.isfinite(reg):
                    raise FloatingPointError('Nonfinite QR penalty')
                if reg.requires_grad:
                    reg.backward()
                if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in params):
                    raise FloatingPointError('Missing or nonfinite adapter gradient')
                if not all(p.grad is None for p, _ in base):
                    raise RuntimeError('Frozen base received a gradient')
                optimizer.step()
                losses.append(ce_sum)
                penalties.append(float(reg.detach()))
                if (step-1) % 10 == 0:
                    write(out / 'progress.json', dict(state='training', stage=stage,
                          subject=a['subject'], epoch=epoch, epochs=15,
                          batch_completed=step, batches_per_epoch=len(order), CE=ce_sum,
                          elapsed_seconds=time.monotonic()-started))
            record = dict(stage=stage, epoch=epoch, CE=sum(losses)/len(losses),
                          regularizer=sum(penalties)/len(penalties), seconds=time.monotonic()-stage_start)
            history.append(record)
            write(out / 'history.json', history)
            print(json.dumps(record), flush=True)
        if not any(not torch.equal(p.detach().cpu(), v) for p, v in zip(params, initial)):
            raise RuntimeError('Adapters did not update')
        if fingerprint(modules, True) != old_history or not all(p._version == v and p.grad is None for p, v in base):
            raise RuntimeError('Frozen parameters changed')
        checkpoint = out / f'adapters_stage{stage:02d}.pt'
        torch.save(dict(adapters=C.state(modules), stage=stage, job=job,
                        optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all(), loader_rng=gen.get_state(),
                        python_rng=random.getstate(), numpy_rng=np.random.get_state()), checkpoint)
        before = fingerprint(modules)
        scores = []
        for b in subjects[:stage]:
            result = both(b['validation'])
            scores.append(result['BCA'])
            write(out / f"inner_stage{stage:02d}_A{b['subject']:02d}.json", result)
        if fingerprint(modules) != before:
            raise RuntimeError('Evaluation changed adapter weights')
        inner.append(scores)
        stage_records.append(dict(stage=stage, checkpoint_sha256=digest(checkpoint)))
        write(out / 'inner_metrics.json', dict(matrix=inner, final=summarize(inner)))

    frozen = {f'adapters_stage{i:02d}.pt': digest(out / f'adapters_stage{i:02d}.pt') for i in range(1, 11)}
    write(out / 'training_complete_before_external_evaluation.json', dict(checkpoints=frozen,
          no_external_scoring_during_training=True))
    # Re-read and verify immutable inputs only after every training stage ends.
    for a in subjects:
        if digest(a['source_file']) != a['source_sha256']:
            raise RuntimeError('External source changed')
        obj = json.loads(Path(a['source_file']).read_text(encoding='utf8'))
        a['outer_test'] = [r for r in obj['rows'] if r['split'] == 'outer_test']
    for stage in range(1, 11):
        # Only load checkpoints written by this process, never untrusted files.
        saved = torch.load(out / f'adapters_stage{stage:02d}.pt', map_location='cpu', weights_only=False)
        for _, module in modules:
            module.adapters = nn.ModuleList()
        for _ in range(stage):
            C.add_subject(modules)
        C.restore(modules, saved['adapters'])
        model.requires_grad_(False)
        before = fingerprint(modules)
        scores = []
        for b in subjects[:stage]:
            previous = json.loads((out / f"inner_stage{stage:02d}_A{b['subject']:02d}.json").read_text(encoding='utf8'))
            if both(b['validation']) != previous:
                raise RuntimeError('Internal checkpoint replay mismatch')
            result = both(b['outer_test'])
            scores.append(result['BCA'])
            write(out / f"outer_stage{stage:02d}_A{b['subject']:02d}.json", result)
        if fingerprint(modules) != before:
            raise RuntimeError('External evaluation changed weights')
        outer.append(scores)
        final = summarize(outer)
        write(out / 'summary.json', dict(state='evaluating', job=job, outer_matrix=outer,
              inner_matrix=inner, final_BCA=final['BCA'], BWT=final['BWT'], stages=stage_records))
    if any(digest(out / name) != value for name, value in frozen.items()):
        raise RuntimeError('Checkpoint changed during posthoc evaluation')
    final = summarize(outer)
    result = dict(state='complete', job=job, outer_matrix=outer, inner_matrix=inner,
                  final_BCA=final['BCA'], BWT=final['BWT'], stages=stage_records,
                  full_internal_replay_passed=True, external_only_after_training=True,
                  elapsed_seconds=time.monotonic()-started,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                  sources={p.name: digest(p) for p in (Path(__file__), Path(C.__file__),
                           Path(E.__file__), Path(__file__).with_name('sleep_evaluation.py'))})
    write(out / 'summary.json', result)
    write(out / 'complete.json', result)

"""LBCL main method only: fixed fifteen epochs, Q/V M2, label-only CE and QR history sum"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import pathlib, json, sys, time, random, hashlib, math, traceback
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from . import omoslora as C
from . import evaluation as E

def write(p, obj):
    p = pathlib.Path(p)
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(t, p)

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def event(**kw):
    print(json.dumps(kw, allow_nan=False), flush=True)

def fingerprint(mods, history=False):
    h = hashlib.sha256()
    for _, m in mods:
        for a in list(m.adapters)[:-1] if history else m.adapters:
            for p in a.parameters():
                h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def snapshot_cpu(params):
    return [p.detach().cpu().clone() for p in params]

def run(j):
    assert j['dataset'] in ('MI1', 'MI2', 'ERP1', 'ERP2')
    assert j['method'] == 'OMoSLoRA' and j['mixers'] == 2 and j['sampler'] == 'URBSS'
    assert j['seed'] in range(5) and j['epochs'] == 15 and j['lr'] == 1e-5
    assert j['rank'] == 8 and j['alpha'] == 32 and j['effective_batch'] == 4
    assert j['orthogonal_weight'] == 0.1 and not j.get('gate')
    job_start = time.monotonic()
    out = pathlib.Path(j['output'])
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'complete.json').exists(), 'Never overwrite a completed run'
    torch.set_num_threads(4)
    seed = j['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    ds = j['dataset']
    classes = 2
    E.CLASSES = 2
    E.CONTEXT = 1024
    E.EVAL_BATCH = 4
    if ds == 'MI1':
        system = 'You are an expert in EEG signal classification. You will receive a segment of CSP-processed motor imagery EEG signal and several candidate categories (0 and 1 denote the two motor imagery classes for this subject). Please output the correct type of the EEG signal.'
    elif ds == 'MI2':
        system = 'You are an expert in EEG signal classification. You will receive a segment of CSP-processed motor imagery EEG signal and several candidate categories (0 for left hand, 1 for right hand). Please output the correct type of the EEG signal.'
    else:
        desc = 'XDAWN and tangent-space ERP EEG reduced to 12 features by training-only PCA'
        system = 'You are an expert in EEG signal classification. You will receive ' + desc + ' features and candidate categories. Please output the correct category label only.'
    E.SYSTEM = system
    method = 'OMoSLoRA'
    shared = False
    nm = 2
    assert 2 in range(5)
    source = pathlib.Path(j['data'])
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    assert sha(source / 'manifest.json') == j['data_sha256']
    subjects = []
    selection = None
    for m in manifest['subjects']:
        assert sha(m['file']) == m['sha256']
        a = json.loads(pathlib.Path(m['file']).read_text(encoding='utf-8'))
        ids = a['selected'][j['sampler']]
        pool = {r['trial_id']: r for r in a['candidate_rows']}
        assert len(ids) == len(set(ids)) == m['selected_count']
        assert set(ids) <= set(pool)
        a['train'] = [pool[i] for i in ids]
        a['validation'] = [r for r in a['rows'] if r['split'] == 'validation']
        a['outer_test'] = [r for r in a['rows'] if r['split'] == 'outer_test']
        assert a['train'] and a['outer_test']
        subjects.append(a)
    tokenizer = AutoTokenizer.from_pretrained(j['backbone'], local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.pad_token_id is None else tokenizer.pad_token
    if 'Qwen3' in j['backbone']:
        original_template = tokenizer.apply_chat_template
        tokenizer.apply_chat_template = lambda *a, **kw: original_template(*a, **dict(kw, enable_thinking=False))
    label_ids = [tokenizer(str(c), add_special_tokens=False)['input_ids'] for c in range(2)]
    assert all((len(v) == 1 for v in label_ids))
    label_ids = [v[0] for v in label_ids]
    model = AutoModelForCausalLM.from_pretrained(j['backbone'], dtype=torch.bfloat16, local_files_only=True, attn_implementation='sdpa').to('cuda')
    model.config.use_cache = False
    mods = C.inject(model, 2)
    base = [(p, p._version) for p in model.parameters()]
    if any((x in j['backbone'] for x in ['7B', '8B'])):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()

    def encode(r):
        p = tokenizer.apply_chat_template(E.messages(r), tokenize=False, add_generation_prompt=True)
        t = tokenizer(p, add_special_tokens=False)['input_ids']
        assert len(t) + 66 <= E.CONTEXT, 'No silent truncation'
        return t
    for a in subjects:
        a['encoded'] = [(encode(r), int(r['output'])) for r in a['train']]

    def batch(items):
        n = max((len(x[0]) for x in items))
        return {'input_ids': torch.tensor([x[0] + [tokenizer.pad_token_id] * (n - len(x[0])) for x in items], device='cuda'), 'attention_mask': torch.tensor([[1] * len(x[0]) + [0] * (n - len(x[0])) for x in items], device='cuda')}

    def logits(items):
        b = batch(items)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = model.model(**b, use_cache=False).last_hidden_state
            last = h[torch.arange(len(items), device='cuda'), b['attention_mask'].sum(1) - 1]
            return model.get_output_embeddings()(last).float()

    def ce(items):
        return F.cross_entropy(logits(items), torch.tensor([label_ids[y] for _, y in items], device='cuda'))

    def primary(rows):
        return E.evaluate(model, tokenizer, rows, label_ids, likelihood=False)

    def both(rows):
        x, r = primary(rows)
        v, s = E.evaluate_likelihood(model, tokenizer, rows, label_ids)
        return {'BCA': x, 'records': r, 'label_likelihood_BCA': v, 'label_likelihood_records': s}
    start = time.monotonic()
    mat = []
    inner = []
    importance = []
    teacher = None
    stages = []
    gate_checks = []
    for stage, a in enumerate(subjects):
        if stage == 0 or not False:
            params = C.add_subject(mods)
        else:
            params = [p for p in C.adapter_parameters(mods) if p.requires_grad]
        C.refresh(mods)
        if stage == 0:
            write(out / 'initialization_seed.json', {'seed': seed, 'sha256': fingerprint(mods), 'component': 'initial subject1 adapters before training', 'fixed_data_selection_seed': 0})
        hist = fingerprint(mods, history=True)
        optimizer = torch.optim.AdamW(params, lr=1e-05, weight_decay=0.01, eps=1e-08)
        training = a['encoded']
        epochs = 15
        param_before = snapshot_cpu(params)
        train_start = time.monotonic()
        for epoch in range(epochs):
            model.train()
            order = np.random.RandomState(seed + 1000 * stage + epoch).permutation(len(training))
            total = 0.0
            count = 0
            for first in range(0, len(order), 4):
                inds = order[first:first + 4]
                optimizer.zero_grad(set_to_none=True)
                items = [training[idx] for idx in inds]
                targets = torch.tensor([label_ids[y] for _, y in items], device='cuda')
                teacher_scores = None
                v = logits(items)
                loss = F.cross_entropy(v, targets)
                if teacher_scores is not None:
                    loss = loss + 4 * F.kl_div((v[:, label_ids] / 2).log_softmax(-1), teacher_scores, reduction='batchmean')
                assert torch.isfinite(loss)
                loss.backward()
                total += float(loss.detach()) * len(inds)
                count += len(inds)
                reg = torch.zeros((), device='cuda')
                kind = 'qr'
                weight = 0.1 if kind == 'qr' else 0.5
                reg = weight * sum((m.orth(kind) for _, m in mods))
                assert torch.isfinite(reg)
                if reg.requires_grad:
                    reg.backward()
                assert all((p.grad is None or torch.isfinite(p.grad).all() for p in params)), 'Nonfinite gradient'
                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                assert math.isfinite(gn)
                optimizer.step()
            torch.cuda.synchronize()
            event(stage=stage + 1, subject=a['subject'], epoch=epoch + 1, epochs=epochs, CE_or_KD=total / count, regularizer=float(reg.detach()), gradient_norm=gn)
            write(out / 'progress.json', {'state': 'running', 'stage': stage + 1, 'subject': a['subject'], 'epoch': epoch + 1, 'epochs': epochs, 'training_seconds': time.monotonic() - train_start})
        assert any((not torch.equal(p.detach().cpu(), old) for p, old in zip(params, param_before))), 'No adapter parameter update'
        assert all((p._version == version and p.grad is None for p, version in base)), 'Frozen base changed'
        assert fingerprint(mods, True) == hist, 'Historical adapters changed'
        optimizer_seconds = time.monotonic() - train_start
        torch.cuda.synchronize()
        adaptation_seconds = time.monotonic() - train_start
        checkpoint = out / f'adapters_stage{stage + 1:02d}.pt'
        torch.save({'adapters': C.state(mods), 'job': j, 'stage': stage + 1, 'importance': importance, 'teacher': teacher}, checkpoint)
        before = fingerprint(mods)
        model.eval()
        seen = subjects[:stage + 1]
        outer_results = []
        inner_results = []
        for b in seen:
            outer_rows = b['outer_test']
            val_rows = b['validation']
            ev = both(outer_rows)
            iv = both(val_rows)
            outer_results.append(ev['BCA'])
            inner_results.append(iv['BCA'])
            write(out / f"outer_stage{stage + 1:02d}_A{b['subject']:02d}.json", ev)
            write(out / f"inner_stage{stage + 1:02d}_A{b['subject']:02d}.json", iv)
        assert fingerprint(mods) == before, 'Evaluation changed adapters'
        mat.append(outer_results)
        inner.append(inner_results)
        stages.append({'stage': stage + 1, 'subject': a['subject'], 'optimizer_seconds': optimizer_seconds, 'training_including_importance_seconds': adaptation_seconds, 'stage_wall_including_eval_seconds': time.monotonic() - train_start, 'current_trainable_parameters': sum((p.numel() for p in params)), 'stored_adapter_parameters': sum((p.numel() for p in C.adapter_parameters(mods))), 'checkpoint_sha256': sha(checkpoint)})
        bwt = None if stage == 0 else sum((mat[-1][i] - mat[i][i] for i in range(stage))) / stage
        write(out / 'summary.json', {'state': 'running', 'job': j, 'outer_matrix': mat, 'inner_matrix': inner, 'final_BCA': sum(mat[-1]) / len(mat[-1]), 'BWT': bwt, 'stages': stages, 'elapsed_seconds': time.monotonic() - start})
    result = {'fast_version': '20261123_fast_batch4_nogc_fusedhistory_cachedQR', 'state': 'complete', 'job': j, 'outer_matrix': mat, 'inner_matrix': inner, 'final_BCA': sum(mat[-1]) / len(mat[-1]), 'BWT': bwt, 'stages': stages, 'elapsed_seconds': time.monotonic() - start, 'wall_seconds_including_setup': time.monotonic() - job_start, 'training_including_importance_seconds': sum((s['training_including_importance_seconds'] for s in stages)), 'primary_readout': 'greedy64 repetition_penalty1 explicit-label parse; invalid counts wrong', 'secondary_readout': 'class-label next-token likelihood', 'gate_checks': gate_checks, 'injected_qv_layers': len(mods), 'total_backbone_parameters': sum((p.numel() for p, _ in base)), 'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(), 'gpu_name': torch.cuda.get_device_name(0), 'sources': {str(p): sha(p) for p in [pathlib.Path(__file__), pathlib.Path(C.__file__), pathlib.Path(E.__file__)]}}
    write(out / 'complete.json', result)
    event(state=result['state'], BCA=result['final_BCA'], BWT=bwt)
if __name__ == '__main__':
    j = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
    try:
        run(j)
    except Exception:
        pathlib.Path(j['output']).mkdir(parents=True, exist_ok=True)
        write(pathlib.Path(j['output']) / 'failed.json', {'state': 'failed', 'traceback': traceback.format_exc(), 'job': j})
        raise

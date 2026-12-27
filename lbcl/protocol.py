"""Fixed main-method settings; no comparison algorithms or parameter sweep."""

DATASETS = {
    'MI1': {'subjects': 7, 'dimension': 10, 'source': 'A1.mat ... A7.mat'},
    'MI2': {'subjects': 9, 'dimension': 10, 'source': 'A1.mat ... A9.mat'},
    'ERP1': {'subjects': 11, 'dimension': 12, 'source': 'RSVP.mat: xAll, yAll, nTrials'},
    'ERP2': {'subjects': 16, 'dimension': 12, 'source': 's0.mat ... s15.mat'},
    'SLEEP': {'subjects': 10, 'dimension': 128, 'classes': 5,
              'source': 'A1.mat ... A10.mat: X[epochs,2,3000], y[epochs]'},
}


def settings(dataset):
    """Sleep keeps its validated micro1 path instead of the MI/ERP batch4 path."""
    value = dict(MAIN)
    if dataset == 'SLEEP':
        value.update(context=4096, microbatch=1, eval_batch=1, clip_norm=None,
                     gradient_checkpointing=False, attention_policy='native_sdpa_dispatch',
                     history_forward='additive_loop', feature_transform='log10_psd128',
                     selection_initialization='class_complete_30')
    return value

MAIN = {
    'method': 'OMoSLoRA', 'mixers': 2, 'sampler': 'URBSS',
    'epochs': 15, 'lr': 1e-5, 'effective_batch': 4,
    'rank': 8, 'alpha': 32, 'orthogonal_weight': 0.1,
    'weight_decay': 0.01, 'eps': 1e-8, 'clip_norm': 1.0,
    'selection_seed': 0, 'outer_split_seed': 0,
    'inner_split_seed': 20261106, 'max_new_tokens': 64,
    'repetition_penalty': 1.0, 'context': 1024,
}

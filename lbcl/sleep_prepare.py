"""Historical SLEEP MAT exports -> split EA -> log-PSD128 -> native URBSS.

Five-class, 128-bin log-PSD sleep staging protocol.
No filtering, resampling, standardization, relative power, or temporal context.
"""
import json
from pathlib import Path

from .data import digest, write
from .prepare import ea

LABEL_MAP = (1, 2, 3, 3, 0, 4)
CLASS_NAMES = ('Wake', 'N1', 'N2', 'N3+N4', 'REM')
MOVEMENT_IDS = {5: [1366], 10: [969, 1116, 1117, 1132, 1169, 1262, 1273, 1361, 1388, 1570, 1746]}


def scientific(values):
    return '[' + ', '.join(f'{float(v):.4e}' for v in values) + ']'


def log_psd_text(values):
    """Historical rounding occurs before log10 and again after log10."""
    import numpy as np
    rounded = np.asarray(json.loads(scientific(values)), dtype=np.float64)
    if not np.isfinite(rounded).all() or (rounded < 0).any():
        raise ValueError('PSD must be finite and nonnegative')
    return scientific(np.log10(np.maximum(rounded, 1e-12)))


def select_sleep_urbss(features, labels):
    """Native URBSS selection on serialized log-PSD128 with class-complete initialization.

    The class-complete initial set is the first member of every class in one
    seed0 permutation, then the remaining permutation up to 30 samples.
    This intentionally differs from the legacy pre-pooling1501 selector.
    """
    import numpy as np
    import torch
    from torch import nn
    from sklearn.cluster import KMeans
    from sklearn.metrics.pairwise import cosine_similarity

    torch.set_num_threads(2)
    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)
    budget = n * 7 // 8
    if X.shape != (n, 128) or set(y) != set(range(5)) or budget < 30 or n - 30 < 6:
        raise ValueError('SLEEP URBSS needs five classes and a sufficient candidate pool')
    permutation = np.random.RandomState(0).permutation(n).tolist()
    reserve = [next(i for i in permutation if y[i] == c) for c in range(5)]
    initial = (reserve + [i for i in permutation if i not in reserve])[:30]
    remaining = np.array([i for i in range(n) if i not in initial], dtype=int)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64),
                        nn.ReLU(), nn.Linear(64, 5))
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    xx, yy = torch.tensor(X), torch.tensor(y)
    for _ in range(10):
        for i in initial:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(xx[i:i+1]), yy[i:i+1])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite auxiliary loss')
            loss.backward()
            optimizer.step()
    net.eval()
    with torch.no_grad():
        uncertainty = 1 - net(xx).softmax(-1).numpy()[remaining].max(1)
    centers = KMeans(n_clusters=6, random_state=0, n_init=10).fit(X[remaining]).cluster_centers_
    representative = 1 / (2 - cosine_similarity(X[remaining], centers).max(1))
    score = .1 * torch.tensor(uncertainty).softmax(0).numpy() + .9 * torch.tensor(representative).softmax(0).numpy()
    selected = initial + remaining[np.argsort(-score, kind='stable')[:budget-len(initial)]].tolist()
    if len(set(selected)) != budget or set(y[selected]) != set(range(5)):
        raise ValueError('Invalid selected training subset')
    return selected, initial


def prepare(dataset, raw_dir, output):
    import numpy as np
    from scipy.io import loadmat
    from scipy.signal import periodogram
    from sklearn.model_selection import train_test_split

    if dataset != 'SLEEP':
        raise ValueError('SLEEP only')
    raw_dir, output = Path(raw_dir).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new preparation directory')
    # IDs refer to the exact historical exports. Check all files before applying
    # record-specific movement exclusions or creating any output.
    for sid, expected in SOURCE_SHA256.items():
        if digest(raw_dir / f'A{sid}.mat') != expected:
            raise ValueError(f'A{sid}.mat is not the verified historical export; use an accepted feature manifest instead')
    output.mkdir(parents=True)
    artifacts = output / 'transforms'
    artifacts.mkdir()
    subjects = []
    for sid in range(1, 11):
        source = raw_dir / f'A{sid}.mat'
        mat = loadmat(source)
        X = mat['X']
        raw_y = mat['y'].ravel()
        if X.shape != (len(raw_y), 2, 3000) or not np.isfinite(X).all():
            raise ValueError('Expected historical epochs x 2 x 3000 finite EEG')
        if not np.array_equal(raw_y, raw_y.astype(int)) or not set(raw_y) <= set(range(6)):
            raise ValueError('Expected original six-stage integer label coding')
        original = raw_y.astype(int)
        y = np.array(LABEL_MAP)[original]
        excluded = MOVEMENT_IDS.get(sid, [])
        if any(original[i] != 4 for i in excluded):
            raise ValueError('Movement exclusion provenance mismatch')
        valid = np.array([i for i in range(len(y)) if i not in excluded])
        rest, test = train_test_split(valid, test_size=.2, random_state=0, stratify=y[valid])
        train, val = train_test_split(rest, test_size=.2, random_state=20261106, stratify=y[rest])
        feature_text, transforms, errors = [], [], []
        for ids in (train, val, test):
            z, transform, error = ea(X[ids])
            frequency, power = periodogram(z, fs=100, window='boxcar', nfft=3000,
                                          detrend='constant', return_onesided=True,
                                          scaling='density', axis=-1)
            native = power.mean(1)
            edges = np.linspace(0, 50, 129)
            groups = [np.flatnonzero((frequency >= edges[k]) &
                      ((frequency < edges[k+1]) if k < 127 else (frequency <= edges[k+1])))
                      for k in range(128)]
            if not np.array_equal(np.concatenate(groups), np.arange(1501)):
                raise ValueError('Frequency pooling coverage mismatch')
            pooled = np.stack([native[:, g].mean(1) for g in groups], axis=1)
            feature_text.append([log_psd_text(v) for v in pooled])
            transforms.append(transform)
            errors.append(error)
        ft, fv, fe = feature_text
        selected, initial = select_sleep_urbss(np.array([json.loads(s) for s in ft]), y[train])
        chosen = train[selected]

        def row(tid, text, role):
            return dict(dataset='SLEEP', subject_id=sid, trial_id=int(tid), seed=0,
                        split=role, text=text, category=list(map(str, range(5))),
                        original_label=int(original[tid]), output=str(int(y[tid])))

        pool = [row(i, s, 'candidate') for i, s in zip(train, ft)]
        rows = [row(train[i], ft[i], 'train') for i in selected]
        rows += [row(i, s, role) for role, ids, texts in
                 [('validation', val, fv), ('outer_test', test, fe)] for i, s in zip(ids, texts)]
        rule = dict(kind='fixed ascending frequency', fit_ids=[], feature_dimension=128,
                    transform='log10(max(serialized pooled PSD,1e-12)), then .4e; no scaler')
        path = output / f'A{sid:02d}.json'
        write(path, dict(subject=sid, classes=5, rows=rows, candidate_rows=pool,
                         selected={'URBSS': chosen.tolist()}, coordinate_rule=rule))
        np.savez_compressed(artifacts / f'A{sid:02d}.npz', train_ids=train, validation_ids=val,
                            test_ids=test, selected_ids=chosen, initial_indices=initial,
                            ea_train=transforms[0], ea_validation=transforms[1], ea_test=transforms[2])
        write(output / f'A{sid:02d}_label_ledger.json', dict(
            subject=sid, class_complete_initialization_pool_ids=train.tolist(),
            auxiliary_model_ids=train[initial].tolist(), final_training_ids=chosen.tolist(),
            training_label_union_ids=train.tolist(),
            caveat='Class-complete initialization uses full-pool labels; 7/8 is not a total-label budget'))
        subjects.append(dict(subject=sid, file=str(path), sha256=digest(path),
                             selected_count=len(chosen), source_sha256=digest(source),
                             excluded_movement_ids=excluded, ea_errors=errors))
    write(output / 'manifest.json', dict(dataset='SLEEP', classes=5, class_names=CLASS_NAMES,
          subjects=subjects, representation='frequency-ascending logPSD128 scientific .4e',
          split_protocol='stratified random epochs within recording, not held-out nights',
          selection_protocol='native URBSS on serialized logPSD128; class-complete init30',
          limitations='Stratified within-recording splits; offline split-wise transductive EA'))


# Verified historical MAT-export identities; no dataset is distributed.
SOURCE_SHA256 = {1: 'd01b4d4d80b8434176689217f24aaef7c6a129ff53cb75d5739e921da76c04f6', 10: 'f47522b350c7cfeb02daeaef16196b63d6eafa78b2fafc2d98499681d3ff597c', 2: 'f9a707a1b6593f9c4bc0a8e1c7765f6da2d7b169921606d2dea83ef3c5c3711a', 3: '5e6c4a39ab580f9a0991c95785d3bd5e399b7998184ee363a141e7b42fc9a96d', 4: '9466cf882f405ce4a53e9030baa7209e5f1429228bde5aa39229685df1522e0c', 5: '1c6d1ef725bbee068517456698b5782f9ce7ae8a222ca647069da677545d16c7', 6: '919e553b7fdf8a9f0d9f3762d37f8a6e1016096f8621520a64e3d830e84323a0', 7: '9f1e7eaac104c9e4124d58f356906966a9e80dba7bdba154e2a0249b1b0ee668', 8: '2a02d90b0e228c8951571af3b1bc53a3677061cace104e8cb01b9989963000ee', 9: '6b908a12b1ca7f493ff20316f7177f6140da158971f3137017b7efc5095ac6d8'}

"""Prepare historical prefiltered MAT exports; no filtering or re-epoching."""
import json
import pickle
from pathlib import Path

from .data import digest, write
from .protocol import DATASETS


def ea(X):
    import numpy as np
    reference = np.einsum('nct,ndt->cd', X, X) / len(X)
    eig, U = np.linalg.eigh(reference)
    if eig.min() <= eig.max() * 1e-12:
        raise ValueError('Rank-deficient EA reference; no automatic regularization')
    transform = (U * eig**-0.5) @ U.T
    aligned = np.einsum('cd,ndt->nct', transform, X)
    error = float(np.max(np.abs(np.einsum('nct,ndt->cd', aligned, aligned) / len(X) - np.eye(X.shape[1]))))
    if error >= 1e-6:
        raise ValueError('EA identity check failed')
    return aligned, transform, error


def split_ids(y):
    import numpy as np
    from sklearn.model_selection import train_test_split
    candidate, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=0, stratify=y)
    train, val = train_test_split(candidate, test_size=.2, random_state=20261106, stratify=y[candidate])
    return train, val, test


def serial(x):
    return '[' + ', '.join(f'{float(v):.4f}' for v in x) + ']'


def coordinate_rule(selected, labels, dataset):
    import numpy as np
    # Historical feature files round to .4f BEFORE fitting the coordinate rule.
    rounded = np.asarray([json.loads(serial(v)) for v in selected])
    std = rounded.std(0)
    if not (std > 0).all():
        raise ValueError('A constant feature has no defined standardized contrast')
    contrast = (rounded[labels == 1].mean(0) - rounded[labels == 0].mean(0)) / std
    if dataset.startswith('MI'):
        sign = np.ones(len(contrast))
        perm = np.argsort(contrast, kind='stable')
        kind = 'CSP selected-training signed contrast ascending'
    else:
        sign = np.where(contrast < 0, -1., 1.)
        perm = np.argsort(-np.abs(contrast), kind='stable')
        kind = 'ERP selected-training sign then absolute contrast descending'
    return sign, perm, kind


def load_subjects(dataset, raw_dir):
    import numpy as np
    from scipy.io import loadmat
    raw_dir = Path(raw_dir).resolve()
    if dataset == 'ERP1':
        path = raw_dir / 'RSVP.mat'
        mat = loadmat(path)
        sizes = mat['nTrials'].ravel().astype(int)
        if len(sizes) != 11 or sizes.sum() != mat['xAll'].shape[2]:
            raise ValueError('ERP1 requires the historical 11-record RSVP MAT export')
        offset = 0
        for sid, n in enumerate(sizes, 1):
            X = mat['xAll'][:, :, offset:offset+n].transpose(2, 0, 1).copy()
            y = mat['yAll'].ravel()[offset:offset+n].astype(int)
            yield sid, X, y, path, int(offset)
            offset += n
    else:
        for sid in range(1, DATASETS[dataset]['subjects'] + 1):
            path = raw_dir / (f's{sid-1}.mat' if dataset == 'ERP2' else f'A{sid}.mat')
            mat = loadmat(path)
            X = mat['x'].transpose(2, 0, 1)
            y = mat['y'].ravel().astype(int)
            expected = {'MI1': (200, 59, 300), 'MI2': (144, 22, 750)}.get(dataset)
            if expected is not None and X.shape != expected:
                raise ValueError(f'{dataset} expects historical trial/channel/time shape {expected}')
            yield sid, X, y, path, 0


def prepare(dataset, raw_dir, output):
    import numpy as np
    from URBSS import select_urbss
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new preparation output directory')
    output.mkdir(parents=True)
    artifacts = output / 'transforms'
    artifacts.mkdir()
    subjects = []
    for sid, X, y, source, offset in load_subjects(dataset, raw_dir):
        if X.ndim != 3 or len(X) != len(y) or set(y) != {0, 1} or not np.isfinite(X).all():
            raise ValueError(f'Invalid historical prefiltered binary MAT: subject {sid}')
        train, val, test = split_ids(y)
        aligned, transforms, errors = [], [], []
        for ids in (train, val, test):
            z, transform, error = ea(X[ids])
            aligned.append(z)
            transforms.append(transform)
            errors.append(error)
        if dataset.startswith('MI'):
            import mne
            from mne.decoding import CSP
            csp = CSP(n_components=10, log=True, reg=None, cov_est='concat', norm_trace=False,
                      component_order='mutual_info')
            with mne.use_log_level('ERROR'):
                ft = csp.fit_transform(aligned[0], y[train])
                fv, fe = csp.transform(aligned[1]), csp.transform(aligned[2])
            fitted = {'csp': csp}
        else:
            from pyriemann.estimation import XdawnCovariances
            from pyriemann.tangentspace import TangentSpace
            from sklearn.decomposition import PCA
            xd = XdawnCovariances(nfilter=2, applyfilters=True, estimator='scm', xdawn_estimator='scm')
            ts = TangentSpace(metric='riemann')
            cov = xd.fit_transform(aligned[0], y[train])
            tangent = ts.fit_transform(cov)
            if tangent.shape[1] != 36:
                raise ValueError('Expected the historical 36-coordinate tangent representation')
            pca = PCA(n_components=12, svd_solver='full')
            ft = pca.fit_transform(tangent)
            fv = pca.transform(ts.transform(xd.transform(aligned[1])))
            fe = pca.transform(ts.transform(xd.transform(aligned[2])))
            fitted = {'xdawn': xd, 'tangent': ts, 'pca': pca}
        if not all(np.isfinite(v).all() for v in (ft, fv, fe)):
            raise ValueError('Nonfinite extracted features')
        selected, initial = select_urbss(ft, y[train], seed=0)
        chosen = train[selected]
        sign, perm, kind = coordinate_rule(ft[selected], y[chosen], dataset)
        def row(tid, values, role):
            rounded = np.array(json.loads(serial(values)))
            return dict(dataset=dataset, subject_id=sid, trial_id=int(tid), seed=0,
                        split=role, text=serial((rounded * sign)[perm]),
                        category=['0', '1'], output=str(int(y[tid])))
        rows = [row(tid, v, role) for role, ids, features in
                [('train', chosen, ft[selected]), ('validation', val, fv), ('outer_test', test, fe)]
                for tid, v in zip(ids, features)]
        pool = [row(tid, v, 'candidate') for tid, v in zip(train, ft)]
        file = output / f'A{sid:02d}.json'
        rule = dict(kind=kind, sign=sign.tolist(), permutation=perm.tolist(),
                    fit_split='selected training only', fit_ids=chosen.tolist())
        write(file, dict(subject=sid, classes=2, rows=rows, candidate_rows=pool,
                         selected={'URBSS': chosen.tolist()}, coordinate_rule=rule))
        np.savez_compressed(artifacts / f'A{sid:02d}.npz', train_ids=train, validation_ids=val,
                            test_ids=test, selected_ids=chosen, initial_indices=initial,
                            ea_train=transforms[0], ea_validation=transforms[1], ea_test=transforms[2])
        # Only created by an explicit prepare invocation; never included in this code distribution.
        with (artifacts / f'A{sid:02d}_feature_transform.pkl').open('xb') as stream:
            pickle.dump(fitted, stream)
        subjects.append(dict(subject=sid, file=str(file), sha256=digest(file),
                             candidate_count=len(train), selected_count=len(chosen),
                             validation_count=len(val), outer_count=len(test),
                             source_sha256=digest(source), source_offset=offset,
                             ea_identity_errors=errors))
        print(f'{dataset} A{sid}: pool={len(train)}, selected={len(chosen)}, val={len(val)}, test={len(test)}', flush=True)
    write(output / 'manifest.json', dict(state='passed', dataset=dataset, classes=2,
          subjects=subjects, selection_seed=0,
          protocol='Historical prefiltered MAT; split-specific offline EA; train-only features; URBSS; fixed coordinate rule',
          preparation='Portable recomputation; not an assertion of historical byte-identical features'))
    from .data import inspect_data
    inspect_data(output, dataset)

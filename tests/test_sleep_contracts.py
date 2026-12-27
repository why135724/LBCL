"""Sleep input, metric, and CLI contracts using synthetic data only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from lbcl.data import digest, inspect_data, write
from lbcl.metrics import summarize

ROOT = Path(__file__).resolve().parents[1]


def temporary_directory():
    return tempfile.TemporaryDirectory(dir=os.environ.get('LBCL_TEST_TMP'))


def sleep_fixture(root):
    root.mkdir()
    subjects = []
    for sid in range(1, 11):
        def row(i, role):
            return dict(subject_id=sid, trial_id=i, output=str(i % 5), split=role,
                        category=['0', '1', '2', '3', '4'], text=json.dumps([float(i)] * 128))
        pool = [row(i, 'candidate') for i in range(40)]
        rows = [row(i, 'train') for i in range(35)]
        rows += [row(i, 'validation') for i in range(40, 50)]
        rows += [row(i, 'outer_test') for i in range(50, 60)]
        p = root / f'A{sid:02d}.json'
        write(p, dict(subject=sid, classes=5, rows=rows, candidate_rows=pool,
                      selected={'URBSS': list(range(35))}))
        subjects.append(dict(subject=sid, file=str(p), sha256=digest(p), selected_count=35))
    write(root / 'manifest.json', dict(dataset='SLEEP', classes=5, subjects=subjects))


def rehash(root, path):
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    manifest['subjects'][0]['sha256'] = digest(path)
    write(root / 'manifest.json', manifest)


class SleepContracts(unittest.TestCase):
    def test_sleep_plan_preserves_native_execution_settings(self):
        with temporary_directory() as tmp:
            root = Path(tmp)
            sleep_fixture(root / 'data')
            inspect_data(root / 'data', 'SLEEP')
            model = root / 'model'
            model.mkdir()
            write(model / 'config.json', dict(model_type='qwen2', hidden_size=1536, num_hidden_layers=28))
            result = subprocess.check_output([sys.executable, '-B', str(ROOT / 'O_MoSLoRA_SLEEP.py'),
                     'plan', '--data-dir', str(root / 'data'), '--model-dir', str(model),
                     '--output', str(root / 'run'), '--seed', '2'], text=True)
            msg = json.loads(result)
            job = json.loads(Path(msg['job']).read_text(encoding='utf8'))
            self.assertFalse(msg['training_started'])
            self.assertEqual((job['dataset'], job['microbatch'], job['effective_batch'], job['context']),
                             ('SLEEP', 1, 4, 4096))
            self.assertIsNone(job['clip_norm'])
            self.assertEqual(job['history_forward'], 'additive_loop')
            self.assertFalse((root / 'run').exists())

    def test_missing_sleep_class_rejected_even_with_valid_hash(self):
        with temporary_directory() as tmp:
            root = Path(tmp) / 'data'
            sleep_fixture(root)
            path = root / 'A01.json'
            obj = json.loads(path.read_text(encoding='utf8'))
            for r in obj['rows']:
                if r['split'] == 'validation' and r['output'] == '4':
                    r['output'] = '3'
            write(path, obj)
            rehash(root, path)
            with self.assertRaisesRegex(ValueError, 'all 5 classes'):
                inspect_data(root, 'SLEEP')

    def test_binary_and_sleep_manifests_cannot_be_interchanged(self):
        with temporary_directory() as tmp:
            root = Path(tmp) / 'data'
            sleep_fixture(root)
            with self.assertRaisesRegex(ValueError, 'dataset'):
                inspect_data(root, 'MI1')

    def test_sleep_test_pool_overlap_rejected(self):
        with temporary_directory() as tmp:
            root = Path(tmp) / 'data'
            sleep_fixture(root)
            path = root / 'A01.json'
            obj = json.loads(path.read_text(encoding='utf8'))
            obj['rows'][-1]['trial_id'] = 0
            write(path, obj)
            rehash(root, path)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                inspect_data(root, 'SLEEP')

    def test_bwt_uses_subjects_and_is_undefined_at_first_stage(self):
        self.assertIsNone(summarize([[.8]])['BWT'])
        matrix = [[.8], [.7, .9], [.6, .85, .75]]
        stats = summarize(matrix)
        self.assertAlmostEqual(stats['BCA'], (.6+.85+.75)/3)
        self.assertAlmostEqual(stats['BWT'], ((.6-.8)+(.85-.9))/2)
        self.assertAlmostEqual(3*stats['BCA']-2*stats['BWT'], .8+.9+.75)
        with self.assertRaises(ValueError):
            summarize([[.8], [.7]])


if __name__ == '__main__':
    unittest.main()

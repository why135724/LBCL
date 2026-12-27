"""Synthetic, dependency-free contract tests; no real data or model assets."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from lbcl.data import digest, inspect_data, relocate_manifest, write
from lbcl.protocol import DATASETS

ROOT = Path(__file__).resolve().parents[1]


def temporary_directory():
    return tempfile.TemporaryDirectory(dir=os.environ.get('LBCL_TEST_TMP'))


def fixture(root, dataset='MI1'):
    root.mkdir()
    subjects = []
    for sid in range(1, DATASETS[dataset]['subjects'] + 1):
        def row(tid, role):
            return dict(subject_id=sid, trial_id=tid, split=role, output=str(tid % 2),
                        category=['0', '1'], text=json.dumps([float(tid)] * DATASETS[dataset]['dimension']))
        pool = [row(i, 'candidate') for i in range(32)]
        rows = [row(i, 'train') for i in range(28)] + [row(i, 'validation') for i in range(32, 36)] + [row(i, 'outer_test') for i in range(36, 40)]
        p = root / f'A{sid:02d}.json'
        write(p, dict(subject=sid, classes=2, rows=rows, candidate_rows=pool,
                      selected={'URBSS': list(range(28))}))
        subjects.append(dict(subject=sid, file=str(p), sha256=digest(p), selected_count=28))
    write(root / 'manifest.json', dict(dataset=dataset, subjects=subjects))


class Contracts(unittest.TestCase):
    def test_entry_scripts_without_scientific_dependencies(self):
        for ds in DATASETS:
            entry = DATASETS[ds].get('entry', f'O_MoSLoRA_{ds}.py')
            out = subprocess.check_output([sys.executable, '-B', str(ROOT / entry), 'describe'], text=True)
            cfg = json.loads(out)
            self.assertEqual(cfg['dataset'], ds)
            self.assertEqual((cfg['epochs'], cfg['mixers'], cfg['rank']), (15, 2, 8))

    def test_valid_inputs_and_relocated_manifest_preserve_input_bytes(self):
        with temporary_directory() as tmp:
            root = Path(tmp) / 'data'
            fixture(root)
            original = (root / 'manifest.json').read_bytes()
            manifest = json.loads(original)
            for m in manifest['subjects']:
                m['file'] = '/old/server/path/' + Path(m['file']).name
            write(root / 'manifest.json', manifest)
            before = (root / 'manifest.json').read_bytes()
            relocate_manifest(root, 'MI1', Path(tmp) / 'relocated')
            inspect_data(Path(tmp) / 'relocated', 'MI1')
            self.assertEqual(before, (root / 'manifest.json').read_bytes())

    def test_leakage_rejected_even_with_correct_file_hash(self):
        with temporary_directory() as tmp:
            root = Path(tmp) / 'data'
            fixture(root)
            p = root / 'A01.json'
            a = json.loads(p.read_text(encoding='utf8'))
            a['rows'][-1]['trial_id'] = 0
            write(p, a)
            m = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
            m['subjects'][0]['sha256'] = digest(p)
            write(root / 'manifest.json', m)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                inspect_data(root, 'MI1')

    def test_file_tampering_rejected(self):
        with temporary_directory() as tmp:
            root = Path(tmp) / 'data'
            fixture(root)
            with (root / 'A01.json').open('a') as stream:
                stream.write(' ')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                inspect_data(root, 'MI1')

    def test_wrong_dataset_rejected(self):
        with temporary_directory() as tmp:
            root = Path(tmp) / 'data'
            fixture(root)
            with self.assertRaisesRegex(ValueError, 'dataset'):
                inspect_data(root, 'ERP1')

    def test_plan_creates_configuration_but_does_not_train(self):
        with temporary_directory() as tmp:
            root = Path(tmp)
            fixture(root / 'data')
            model = root / 'model'
            model.mkdir()
            write(model / 'config.json', dict(model_type='qwen2', hidden_size=1536, num_hidden_layers=28))
            result = subprocess.check_output([
                sys.executable, '-B', str(ROOT / 'O_MoSLoRA_MI1.py'), 'plan',
                '--data-dir', str(root / 'data'), '--model-dir', str(model),
                '--output', str(root / 'result'), '--seed', '4'], text=True)
            message = json.loads(result)
            job = json.loads(Path(message['job']).read_text(encoding='utf8'))
            self.assertFalse(message['training_started'])
            self.assertEqual(job['seed'], 4)
            self.assertEqual(job['method'], 'OMoSLoRA')
            self.assertFalse((root / 'result').exists())


if __name__ == '__main__':
    unittest.main()

"""Validate syntax and the code-only distribution manifest without importing torch."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    banned = {'.mat', '.npz', '.npy', '.pt', '.pth', '.safetensors', '.bin', '.pkl', '.csv', '.xlsx', '.pdf'}
    files = [p for p in ROOT.rglob('*') if p.is_file()
             and not {'.git', '__pycache__', '.venv', 'venv'}.intersection(p.parts)]
    for p in files:
        if p.suffix.lower() in banned:
            raise ValueError(f'Data, model or result file in code package: {p.relative_to(ROOT)}')
        if p.suffix == '.py':
            ast.parse(p.read_text(encoding='utf8'), filename=str(p))
        if p.suffix in {'.py', '.md', '.json', '.txt'}:
            s = p.read_text(encoding='utf8')
            if any(x in s for x in ('para' + 'miko.SSHClient', '/' + 'home/', 'C:\\' + 'Users\\')):
                raise ValueError(f'Private connection or absolute server path: {p.name}')
    manifest = ROOT / 'file_manifest.json'
    if manifest.exists():
        expected = json.loads(manifest.read_text(encoding='utf8'))
        for row in expected:
            p = ROOT / row['file']
            if hashlib.sha256(p.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError('File-manifest mismatch: ' + row['file'])
    print(json.dumps({'state': 'passed', 'python_files': sum(p.suffix == '.py' for p in files),
                      'files': len(files), 'data_or_model_files': 0}))


if __name__ == '__main__':
    main()

"""exp_127: read the published FPNet training recipe before retraining it ourselves (Author: J)

The 0.481 stack loads FPNet checkpoints from the attached `casmi26-fold-safe-fpnet` Dataset, whose
card says its scripts are Apache-2.0. A clean retrain must follow that recipe on data we may use,
so the recipe has to be read first: which script trains, with what arguments, on which data, and
what the checkpoint looks like to the pipeline that loads it.

This stage copies only text files (code, configs, READMEs, licences) out of each attached source and
inventories them. It never opens, copies or loads a weight file: those are listed by name and size
only (rules.md §0.7). Nothing is downloaded; the sources are attached Kaggle Datasets.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from . import sprint_io as io

REVISION = 1
TEXT_SUFFIXES = {'.py', '.md', '.txt', '.json', '.yaml', '.yml', '.cfg', '.toml', '.sh', '.ipynb', '.ini', '.csv'}
WEIGHT_SUFFIXES = {'.pt', '.pth', '.ckpt', '.bin', '.safetensors', '.npy', '.npz', '.pkl', '.pickle', '.joblib', '.onnx', '.h5'}
TEXT_NAMES = {'LICENSE', 'LICENCE', 'NOTICE', 'README', 'COPYING'}
# What a retrain must pin down, searched case-insensitively in every text file.
TERMS = {
    'restricted_data': r'\bnist\b|\bnist\d*\b|mainlib|replib',
    'public_spectra': r'massspecgym|\bgnps\b|\bmona\b|massbank|riken|\bmsnlib\b',
    'competition_data': r'train\.parquet|test\.parquet|enveda|casmi',
    'fingerprint': r'morgan|ecfp|fingerprint|nbits|n_bits|fp_size|radius',
    'training': r'epoch|learning_rate|\blr\b|batch_size|optimizer|adamw?\b|scheduler|early.?stop',
    'folds': r'\bfold\b|kfold|groupkfold|scaffold|out.of.fold',
    'checkpoint_io': r'torch\.save|torch\.load|state_dict|save_pretrained|joblib\.dump',
}


def kind(path):
    suffix = path.suffix.lower()
    if suffix in WEIGHT_SUFFIXES:
        return 'weight'
    if suffix in TEXT_SUFFIXES or path.stem.upper() in TEXT_NAMES or path.name.upper() in TEXT_NAMES:
        return 'text'
    return 'other'


def notebook_source(path):
    nb = json.loads(path.read_text(encoding='utf-8', errors='replace'))
    return '\n\n'.join(''.join(c.get('source', [])) for c in nb.get('cells', []) if c.get('cell_type') == 'code')


def scan(text):
    """Term hits plus the structure a retrain needs: entry points, CLI arguments, model classes, paths."""
    hits = {name: sorted({m.group(0).lower() for m in re.finditer(pattern, text, re.I)}) for name, pattern in TERMS.items()}
    return dict(
        terms=hits,
        entry_point=bool(re.search(r"if\s+__name__\s*==\s*['\"]__main__['\"]", text)),
        arguments=sorted(set(re.findall(r"add_argument\(\s*['\"](--?[\w-]+)['\"]", text))),
        model_classes=sorted(set(re.findall(r'class\s+(\w+)\s*\(\s*(?:nn\.Module|torch\.nn\.Module|pl\.LightningModule)', text))),
        paths=sorted(set(re.findall(r"['\"](/kaggle/[^'\"\s]+|[\w./-]+\.(?:parquet|csv|mgf|msp|jsonl?|pt|pth))['\"]", text)))[:80],
        lines=text.count('\n') + 1)


def inventory(source, target, max_text_bytes):
    rows = []
    for path in tqdm(sorted(p for p in source.rglob('*') if p.is_file()), desc=f'Inventory {source.name}', miniters=5):
        rel = path.relative_to(source); k = kind(path); size = path.stat().st_size
        row = dict(source=source.name, file=str(rel), kind=k, bytes=size, copied=False)
        if k == 'text' and size <= max_text_bytes:
            dest = target / source.name / rel; dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest); row['copied'] = True
            text = notebook_source(path) if path.suffix.lower() == '.ipynb' else path.read_text(encoding='utf-8', errors='replace')
            row.update(scan(text))
        rows.append(row)
    return rows


def recipe_summary(rows):
    texts = [r for r in rows if r.get('copied')]
    def union(key):
        return sorted({v for r in texts for v in (r['terms'][key] if key in TERMS else r.get(key, []))})
    return dict(
        files=len(rows), text_files=len(texts), weight_files=sum(r['kind'] == 'weight' for r in rows),
        weight_bytes=int(sum(r['bytes'] for r in rows if r['kind'] == 'weight')),
        entry_points=[r['file'] for r in texts if r.get('entry_point')],
        model_classes=union('model_classes'), arguments=union('arguments'),
        restricted_data_mentions={r['file']: r['terms']['restricted_data'] for r in texts if r['terms']['restricted_data']},
        public_spectra=union('public_spectra'), competition_data=union('competition_data'),
        fingerprint_terms=union('fingerprint'), training_terms=union('training'), fold_terms=union('folds'),
        licences=[r['file'] for r in texts if Path(r['file']).stem.upper() in TEXT_NAMES])


def decide(summary):
    """RECIPE_FOUND when a training entry point and a model class exist; NIST_MENTIONED always surfaces."""
    if summary['restricted_data_mentions']:
        return 'NIST_MENTIONED'
    if summary['entry_points'] and summary['model_classes']:
        return 'RECIPE_FOUND'
    if summary['text_files']:
        return 'RECIPE_PARTIAL'
    return 'NO_RECIPE'


def run(cfg, paths, out):
    out = Path(out); input_root = Path(paths.WORK).parent / 'input'
    target = out / 'exp127_recipe_files'; target.mkdir(parents=True, exist_ok=True)
    rows, sources = [], {}
    for slug in cfg['sources']:
        found = sorted({p for p in input_root.rglob(slug) if p.is_dir()}, key=lambda p: (len(p.parts), str(p)))
        if not found or (len(found) > 1 and len(found[0].parts) == len(found[1].parts)):
            raise FileNotFoundError(f'Attach exactly one {slug} Dataset (found {[str(p) for p in found]})')
        sources[slug] = str(found[0])
        rows += inventory(found[0], target, cfg['max_text_bytes'])
    table = pd.DataFrame(rows)
    flat = table.drop(columns=[c for c in ('terms', 'arguments', 'model_classes', 'paths') if c in table])
    io.write_frame(out / 'exp127_inventory.parquet', flat)
    io.write_json(out / 'exp127_inventory_detail.json', rows)
    summary = recipe_summary(rows); verdict = decide(summary)
    shutil.make_archive(str(out / 'exp127_recipe_files'), 'zip', target)
    print(flat[['source', 'file', 'kind', 'bytes', 'copied']].to_string(index=False))
    print('RECIPE SUMMARY:', json.dumps(summary, indent=2))
    print('VERDICT:', verdict)
    return dict(verdict=verdict, sources=sources, summary=summary,
                validation='Inventory only; no weight file was opened. The retrain notebook follows from this recipe.')

"""exp_106: one-day, model-free lessons audit of the retired exp_019 decoder (Author: J).

It trains nothing. It measures, on the competition's training labels, whether exp_019's data path
could have taught a decoder the metric's targets:
  1. stereo in targets and non-canonical targets (normalized_smiles vs metric-canonical);
  2. randomized augmentation dropping stereo (isomericSmiles=False) while targets keep it;
  3. character tokenization coverage and the max_len exclusion;
  4. soundness of formula_prefix_allowed: every prefix of a true SMILES must be allowed;
  5. duplicate metric keys among distinct label strings;
  6. molecular_formula parse failures and mismatches against RDKit.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from . import sprint_data as sd, sprint_io as io
from . import structure_decoder as dec, formula_model as fm

STEREO = re.compile(r'[@/\\]')


def prefix_failure(smiles, counts):
    for i in range(1, len(smiles) + 1):
        if not dec.formula_prefix_allowed(smiles[:i], counts):
            return i
    return None


def audit_row(smiles, raw_key, formula, cfg):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    row = dict(normalized_smiles=smiles, stereo_in_target=bool(STEREO.search(smiles)), length=len(smiles))
    try:
        key, canon, _, rd_formula, _, _ = sd.chemistry(smiles)
    except ValueError:
        return dict(row, parse_ok=False)
    row.update(parse_ok=True, metric_key=key, canonical_target=canon, target_is_metric_canonical=smiles == canon,
        raw_key_matches_metric=str(raw_key)[:14] == key, rd_formula=rd_formula)
    rand = dec.randomized_smiles(smiles, cfg['seed'])
    row['randomized_drops_stereo'] = bool(row['stereo_in_target'] and rand is not None and not STEREO.search(rand))
    row['unsupported_characters'] = sorted({c for c in smiles if c not in dec.STOI})
    row['exceeds_max_len'] = len(smiles) > cfg['max_len'] - 2
    row['multi_char_atoms'] = len(re.findall(r'Cl|Br|\[[^\]]+\]', smiles))
    counts = fm.parse_formula(str(formula))
    row['formula_parse_ok'] = counts is not None
    row['formula_matches_rdkit'] = counts is not None and fm.parse_formula(rd_formula) is not None and np.array_equal(counts, fm.parse_formula(rd_formula))
    if counts is not None:
        mol = Chem.MolFromSmiles(smiles); heavy = fm.parse_formula(rdMolDescriptors.CalcMolFormula(mol)) if mol is not None else None
        target = heavy if heavy is not None else counts
        row['prefix_first_rejected_at'] = prefix_failure(smiles, target)
        row['canonical_prefix_first_rejected_at'] = prefix_failure(canon, target)
    return row


def run(cfg, paths, out):
    from tqdm.auto import tqdm
    from .class3_bench import completed
    from .track_a_checks import train_parquet
    train_path = train_parquet(cfg, paths)   # checked before the audit loop, not during it
    frame = pd.read_parquet(train_path, columns=['normalized_smiles', 'inchikey14', 'molecular_formula']).drop_duplicates('normalized_smiles')
    frame = frame.sample(n=min(cfg['molecules'], len(frame)), random_state=cfg['seed']).reset_index(drop=True)
    rows = [audit_row(s, k, f, cfg) for s, k, f in tqdm(zip(frame.normalized_smiles, frame.inchikey14, frame.molecular_formula),
        total=len(frame), desc='exp_019 data-path audit', miniters=50, maxinterval=20)]
    table = pd.DataFrame(rows); ok = table[table.parse_ok]
    io.write_frame(out / 'audit_rows.parquet', table.assign(unsupported_characters=table.get('unsupported_characters', pd.Series(dtype=object)).map(lambda x: ','.join(x) if isinstance(x, list) else '')))
    dupes = ok.groupby('metric_key').normalized_smiles.nunique()
    chars = sorted({c for x in ok.unsupported_characters for c in x})
    prefix = ok[ok.formula_parse_ok]
    findings = dict(
        rows=len(table), rdkit_parse_failures=int((~table.parse_ok).sum()),
        stereo_in_targets=float(ok.stereo_in_target.mean()),
        targets_not_metric_canonical=float((~ok.target_is_metric_canonical).mean()),
        raw_inchikey14_differs_from_metric_key=float((~ok.raw_key_matches_metric).mean()),
        randomized_drops_stereo_while_target_keeps_it=float(ok.randomized_drops_stereo.mean()),
        unsupported_character_rows=float(ok.unsupported_characters.map(len).gt(0).mean()), unsupported_characters=chars,
        exceeds_max_len=float(ok.exceeds_max_len.mean()), mean_multi_char_atoms=float(ok.multi_char_atoms.mean()),
        true_smiles_prefix_rejected=float(prefix.prefix_first_rejected_at.notna().mean()) if len(prefix) else None,
        canonical_smiles_prefix_rejected=float(prefix.canonical_prefix_first_rejected_at.notna().mean()) if len(prefix) else None,
        metric_keys_with_several_label_strings=int((dupes > 1).sum()),
        formula_parse_failures=float((~ok.formula_parse_ok).mean()),
        formula_mismatch_rdkit=float((ok.formula_parse_ok & ~ok.formula_matches_rdkit).mean()))
    examples = {c: ok.loc[ok[c].astype(bool), 'normalized_smiles'].head(5).tolist() for c in ['stereo_in_target', 'randomized_drops_stereo', 'exceeds_max_len']}
    examples['prefix_rejected'] = prefix.loc[prefix.prefix_first_rejected_at.notna(), ['normalized_smiles', 'prefix_first_rejected_at']].head(10).to_dict('records')
    io.write_json(out / 'findings.json', dict(findings=findings, examples=examples))
    return completed(out, 'exp019_audit', paths, dict(verdict='AUDITED', findings=findings))

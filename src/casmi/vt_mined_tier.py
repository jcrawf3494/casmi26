"""exp_153 (PUBLIC BASE): our mined edits as extra rows for the public notebook's VT tier (Author: J).

The extra row set goes to the public notebook's virtual natural-product tier (Stage 8e).

PUBLIC BASE. The base is the public 0.509 notebook (Apex v2450 line), which runs other teams'
models; J's no-competitor-weights rule needs J's waiver for this board read. Everything here
refuses to run unless the config carries ``LABEL`` and a non-empty ``public_base_waiver`` line.

Why this layer. The public stack's class 3 stage (Stage 8e, "VT") scores single-step derivatives of
its pool made with one fixed transform table, and earned +0.004 on the board. Its runner already
accepts further row sets (``VT_CFG['EXTRA']``) and scores them with the same fingerprint model,
spectrum scorers and merge gate. exp_121 found that edits mined from real structure pairs (one or
two steps) reach 2.4x as many absent answers as a fixed edit table (0.236 vs 0.100). So the add-on
is reach only: our proposals, their ranking. Nothing of ours decides a rank.

Per test molecule (Kaggle, a subprocess so the public notebook's own ``casmi`` package never meets
ours): the exp_100 judge from the exp_112 package encodes the spectra and picks 20 relatives, the
``casmi26-mined-edits-v1`` library proposes one- and two-step products within 10 ppm (exactly
exp_121/exp_129), and the best ``tier_limit`` products inside the tier's precursor window are
written as one mass-sorted row set in the tier layout:

  ``mt_mass.npy``   float64, neutral monoisotopic mass, ascending
  ``mt_off.npy``    int64, n + 1 byte offsets into ``mt_smiles.npy``
  ``mt_smiles.npy`` uint8, ASCII SMILES concatenated
  ``mt_pc.npy``     int8, 0 (none of these rows is a PubChem compound)

No route or learned-prior files are written, so our rows enter the tier's score with prior 0.
"""
from __future__ import annotations

from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd

REVISION = 1
LABEL = "PUBLIC BASE: our mined-edit tier inside the public 0.509 notebook under J's waiver, board read only"
PREFIX = 'mt_'
TIER_DIR = 'exp153_tier'
REPORT = 'exp153_tier_report.json'
ROWS = 'exp153_tier_rows.parquet'
VT_WINDOW_PPM = (-3.0, 4.6)          # the tier's own (target - m) / m window, ppm
DEFAULTS = dict(tier_limit=300, window_margin_ppm=1.0, workers=4, device='cuda:0', pool_batch=16384,
                min_seeded_fraction=0.5, min_rows=1000, molecules=None)


def require_waiver(cfg):
    """Stop unless the config names the PUBLIC BASE arm and carries J's waiver line."""
    if cfg.get('public_base') != LABEL or not str(cfg.get('public_base_waiver') or '').strip():
        raise PermissionError('PUBLIC BASE: the config must carry public_base = vt_mined_tier.LABEL and the '
                              "public_base_waiver line. The base notebook runs other teams' models; J's waiver is required.")


# --------------------------------------------------------------------------- tier layout

def ppm_error(target, mass):
    """The tier's precursor error, (target - m) / m in ppm."""
    mass = np.asarray(mass, np.float64)
    return (float(target) - mass) / mass * 1e6


def tier_arrays(smiles, masses):
    """Mass-sorted, SMILES-deduplicated arrays in the tier layout."""
    frame = pd.DataFrame(dict(smiles=[str(s) for s in smiles], mass=np.asarray(masses, np.float64)))
    frame = frame[frame.smiles.str.len().gt(0) & np.isfinite(frame.mass)]
    frame = frame.drop_duplicates('smiles').sort_values(['mass', 'smiles'], kind='stable').reset_index(drop=True)
    raw = [s.encode('ascii') for s in frame.smiles]
    off = np.zeros(len(raw) + 1, np.int64)
    if raw:
        off[1:] = np.cumsum([len(b) for b in raw])
    blob = np.frombuffer(b''.join(raw), dtype=np.uint8).copy() if raw else np.zeros(0, np.uint8)
    return dict(mass=frame.mass.to_numpy(np.float64), off=off, smiles=blob, pc=np.zeros(len(raw), np.int8))


def write_tier(folder, smiles, masses):
    """Write the row set; returns the path of ``mt_mass.npy`` (the form the tier's EXTRA entry takes)."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    arrays = tier_arrays(smiles, masses)
    for name, value in arrays.items():
        np.save(folder / f'{PREFIX}{name}.npy', value)
    return folder / f'{PREFIX}mass.npy', len(arrays['mass'])


def read_tier(mass_path):
    folder = Path(mass_path).parent
    return {k: np.load(folder / f'{PREFIX}{k}.npy', mmap_mode='r') for k in ('mass', 'off', 'smiles', 'pc')}


def window_smiles(tier, target, lo=VT_WINDOW_PPM[0], hi=VT_WINDOW_PPM[1]):
    """Rows with lo <= (target - m) / m * 1e6 <= hi, read the way the tier reads a row set."""
    m = tier['mass']
    a = int(np.searchsorted(m, target / (1 + hi * 1e-6), 'left'))
    b = int(np.searchsorted(m, target / (1 + lo * 1e-6), 'right'))
    if b <= a:
        return []
    off = np.asarray(tier['off'][a:b + 1]).astype(np.int64)
    raw = bytes(tier['smiles'][off[0]:off[-1]]); base = off[0]
    return [raw[off[i] - base:off[i + 1] - base].decode('ascii') for i in range(b - a)]


def select_rows(proposals, targets, limit, margin_ppm):
    """Per molecule, the first ``limit`` proposals (proposer order) inside the tier window plus margin."""
    lo, hi = VT_WINDOW_PPM[0] - margin_ppm, VT_WINDOW_PPM[1] + margin_ppm
    keep = []
    for mid, group in proposals.groupby('molecule_id', sort=True):
        err = ppm_error(targets[mid], group.mass.to_numpy())
        inside = group[(err >= lo) & (err <= hi)]
        keep.append(inside.head(int(limit)))
    if not keep:
        return proposals.iloc[0:0]
    return pd.concat(keep, ignore_index=True)


def exact_masses(smiles):
    """Neutral monoisotopic mass per SMILES (NaN if unparseable)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    out = np.full(len(smiles), np.nan)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(s))
        if mol is not None:
            out[i] = rdMolDescriptors.CalcExactMolWt(mol)
    return out


def window_check(tier, chosen, targets):
    """(rows inside the strict tier window, of those the ones the window read returns): equal when the layout is right."""
    expected = found = 0
    for mid, group in chosen.groupby('molecule_id', sort=True):
        err = ppm_error(targets[mid], group.mass.to_numpy())
        inside = group.smiles[(err >= VT_WINDOW_PPM[0]) & (err <= VT_WINDOW_PPM[1])]
        listed = set(window_smiles(tier, targets[mid]))
        expected += len(inside); found += int(inside.isin(listed).sum())
    return expected, found


def extra_pattern(mass_path, input_root='/kaggle/input'):
    """The ``VT_CFG['EXTRA']`` pattern for our row set.

    The tier finds every file by globbing ``<input_root>/**/<pattern>`` and taking the shortest hit,
    and our rows live under /kaggle/working. A pattern relative to the input root ('../working/...')
    matches exactly our file; this checks that the finder's own rule returns it before handing it over.
    """
    import glob
    import os
    rel = os.path.relpath(str(mass_path), str(input_root))
    hits = sorted((p for p in glob.glob(str(input_root) + '/**/' + rel, recursive=True)
                   if 'sample_submission' not in Path(p).parts), key=len)
    if not hits or os.path.realpath(hits[0]) != os.path.realpath(str(mass_path)):
        raise RuntimeError(f'The tier finder would not resolve {rel} to {mass_path} (hits: {hits[:3]})')
    return rel


def participation(before_csv, after_csv, rows_parquet):
    """What our rows did in the final lists: lists holding one, leaders that are one, rows placed."""
    before = pd.read_csv(before_csv, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    after = pd.read_csv(after_csv, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    ours = set(pd.read_parquet(rows_parquet, columns=['smiles']).smiles)
    lists = leaders = placed = changed = 0; ranks = []
    for mid, row in after.items():
        new = [x for x in row.split(';') if x]; old = [x for x in str(before.get(mid, '')).split(';') if x]
        changed += int(new != old)
        hit = [i + 1 for i, x in enumerate(new) if x in ours and x not in old]
        if hit:
            lists += 1; placed += len(hit); ranks += hit; leaders += int(hit[0] == 1)
    return dict(molecules=int(len(after)), lists_changed_by_tier=int(changed), lists_with_our_rows=lists,
                our_rows_placed=placed, our_leaders=leaders,
                our_rank_histogram={int(k): int(v) for k, v in pd.Series(ranks, dtype=int).value_counts().sort_index().items()})


# --------------------------------------------------------------------------- Kaggle step

def _unpack(cfg, work):
    from . import edit_pilot, mined_pilot
    edits = edit_pilot.unpack_pilot(Path(cfg['edit_pilot_dir']), Path(work) / 'exp153_edit_pilot')
    mined = mined_pilot.unpack(Path(cfg['mined_dir']), Path(work) / 'exp153_mined')
    edit_pilot.validate_package(edits)
    return edits, mined, mined_pilot.validate_package(mined)


def build(cfg, work):
    """Judge relatives -> mined proposals -> tier rows. Returns the report (also written to ``work``)."""
    from . import edit_pilot, mined_pilot
    require_waiver(cfg)
    cfg = {**DEFAULTS, **cfg}
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic(); deadline = t0 + float(cfg['seconds'])
    edits, mined, manifest = _unpack(cfg, work)
    policy = edit_pilot.POLICY; mcfg = manifest['mined']
    lib = pd.read_parquet(mined / mined_pilot.LIBRARY)
    test = pd.read_parquet(cfg['test_path']); test.molecule_id = test.molecule_id.astype(str)
    molecules = [str(m) for m in pd.unique(test.molecule_id)]   # file order: a smoke run takes the molecules the tier's smoke takes
    if cfg.get('molecules'):
        molecules = molecules[:int(cfg['molecules'])]
    import torch
    device = cfg['device'] if torch.cuda.is_available() else 'cpu'
    judge = edit_pilot.LiveJudge(edits, test, device, int(cfg['pool_batch']))
    load_s = time.monotonic() - t0
    items, targets, status = [], {}, {}
    from tqdm.auto import tqdm
    for mid in tqdm(molecules, desc='exp153 judge relatives', miniters=5, maxinterval=20):
        try:
            if mid not in judge.view.groups:
                status[mid] = 'NO_ACCEPTED_SPECTRA'; continue
            rows = judge.view.groups[mid]
            masses = pd.to_numeric(judge.view.spec.loc[rows, 'neutral_mass'], errors='coerce').dropna()
            if not len(masses):
                status[mid] = 'NO_NEUTRAL_MASS'; continue
            mass = float(masses.median()); z = judge.encode(mid)
            seeds = judge.relatives(z, mass, dict(seeds=mcfg['seeds'], relative_band_da=policy['relative_band_da']))
            if not seeds:
                status[mid] = 'NO_RELATIVES'; continue
            items.append((mid, mass, seeds)); targets[mid] = mass; status[mid] = 'SEEDED'
        except Exception as error:   # one molecule's failure costs that molecule only
            status[mid] = f'JUDGE_ERROR {type(error).__name__}: {error}'[:200]
    judge_s = time.monotonic() - t0 - load_s
    del judge
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    p0 = time.monotonic()
    done, stopped = mined_pilot.propose_all(items, lib, mcfg, int(cfg['workers']), deadline)
    propose_s = time.monotonic() - p0
    records = []
    for mid, (_, rows, _, _, err) in done.items():
        if rows is None:
            status[mid] = f'PROPOSER_ERROR {err}'[:200]; continue
        for rank, (smi, key, formula, _, score) in enumerate(rows):
            records.append(dict(molecule_id=mid, rank=rank, smiles=smi, key=key, formula=formula, proposer_score=score))
        status[mid] = 'PROPOSED'
    for mid in targets:
        if status[mid] == 'SEEDED':
            status[mid] = 'BUDGET_STOPPED'
    proposals = pd.DataFrame(records, columns=['molecule_id', 'rank', 'smiles', 'key', 'formula', 'proposer_score'])
    proposals['mass'] = exact_masses(proposals.smiles)   # tautomer-invariant: no second canonicalisation pass
    chosen = select_rows(proposals, targets, cfg['tier_limit'], float(cfg['window_margin_ppm']))
    mass_path, n_rows = write_tier(work / TIER_DIR, chosen.smiles.tolist(), chosen.mass.to_numpy())
    chosen.to_parquet(work / ROWS, index=False)
    tier = read_tier(mass_path)
    expected, found = window_check(tier, chosen, targets)
    counts = pd.Series(status).map(lambda s: s.split(' ')[0]).value_counts().to_dict()
    n = len(molecules)
    report = dict(revision=REVISION, label=LABEL, waiver=cfg['public_base_waiver'], molecules=n,
                  seeded=int(len(items)), proposed=int(counts.get('PROPOSED', 0)), status_counts=counts,
                  proposals=int(len(proposals)), tier_rows=int(n_rows),
                  molecules_with_rows=int(chosen.molecule_id.nunique()), rows_in_window=int(expected),
                  rows_found_by_window=int(found),
                  rows_per_molecule_median=float(chosen.groupby('molecule_id').size().median()) if len(chosen) else 0.0,
                  stopped_by_deadline=bool(stopped), tier_mass_path=str(mass_path), device=device,
                  seconds=dict(load=load_s, judge=judge_s, propose=propose_s, total=time.monotonic() - t0),
                  settings=dict(tier_limit=cfg['tier_limit'], window_margin_ppm=cfg['window_margin_ppm'],
                                workers=cfg['workers'], mined=mcfg, relative_band_da=policy['relative_band_da']))
    report['usable'] = bool(n_rows >= int(cfg['min_rows']) and len(items) >= float(cfg['min_seeded_fraction']) * n
                            and found == expected)
    (work / REPORT).write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    return report


def main(argv=None):
    """``python -m casmi.vt_mined_tier <config.json>``: build, print the report, exit 0 only if usable."""
    argv = list(sys.argv[1:] if argv is None else argv)
    cfg = json.loads(Path(argv[0]).read_text(encoding='utf-8'))
    report = build(cfg, cfg['work'])
    print('[exp153] ' + json.dumps({k: v for k, v in report.items() if k != 'settings'}, default=str), flush=True)
    return 0 if report['usable'] else 3


if __name__ == '__main__':
    raise SystemExit(main())

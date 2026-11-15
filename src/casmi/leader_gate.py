"""Cached core43 versus final leader decisions; development evidence only (Author: J)."""
from io import BytesIO
from pathlib import Path
import json
import time
import zipfile

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import baseline_diagnostics as bd, sprint_io as io
from .metric import smiles_to_inchikey14, dedupe_candidates

REVISION = 1


class Evidence:
    """Read only named data files, never unpack or execute the upstream notebook/helpers."""
    def __init__(self, path):
        self.path = Path(path)

    def read(self, name):
        if self.path.is_dir():
            return (self.path / name).read_bytes()
        with zipfile.ZipFile(self.path) as archive:
            return archive.read(name)

    def frame(self, name):
        data = BytesIO(self.read(name))
        return pd.read_parquet(data) if name.endswith('.parquet') else pd.read_csv(data, dtype=str, keep_default_na=False)


def trace_predictions(trace):
    required = {'molecule_id', 'rank', 'smiles', 'candidate_key'}
    if not required <= set(trace) or trace.empty:
        raise ValueError('Missing core43 ranked trace')
    if trace.duplicated(['molecule_id', 'rank']).any():
        raise ValueError('Duplicate core43 ranks')
    rows = []
    for mid, group in trace.groupby('molecule_id', sort=True):
        group = group.sort_values('rank', kind='stable')
        if group['rank'].tolist() != list(range(1, len(group) + 1)):
            raise ValueError('Core43 ranks must be contiguous from one')
        keys = [smiles_to_inchikey14(s) for s in group.smiles]
        if keys != group.candidate_key.tolist() or None in keys or len(set(keys)) != len(keys):
            raise ValueError('Core43 trace differs from official metric keys')
        rows.append(dict(molecule_id=str(mid), smiles=';'.join(group.smiles)))
    return pd.DataFrame(rows)


def strict_rankings(frame):
    if set(frame) != {'molecule_id', 'smiles'} or frame.molecule_id.duplicated().any():
        raise ValueError('Unique molecule predictions with the original CSV schema required')
    for row in frame.itertuples():
        values = row.smiles.split(';')
        keys = [smiles_to_inchikey14(s) for s in values]
        if not 1 <= len(keys) <= 25 or None in keys or len(keys) != len(set(keys)):
            raise ValueError(f'Invalid cached candidate list for {row.molecule_id}')
    return bd.ranking(frame)


def features(early, final, neural, public, ours, spectra):
    """No labels, answer keys, roles, scaffolds or source-membership truth accepted here."""
    a, b = strict_rankings(early), strict_rankings(final)
    if set(a) != set(b):
        raise ValueError('Earlier and final cohorts differ')
    for table in (neural, public, ours):
        if table.duplicated(['molecule_id', 'metric_key']).any():
            raise ValueError('Duplicate neural candidate records')
        if set(table.molecule_id) != set(a):
            raise ValueError('Neural candidate molecule coverage differs')
    if spectra.duplicated(['molecule_id', 'model', 'spectrum_id', 'candidate_key']).any():
        raise ValueError('Duplicate per-spectrum scores')
    groups = [dict(tuple(t.groupby('molecule_id', sort=False))) for t in (neural, public, ours, spectra)]
    records = []
    for mid in tqdm(sorted(a), desc='Compare earlier and final leaders', miniters=5, maxinterval=20):
        ek, fk = (smiles_to_inchikey14(x[mid][0]) for x in (a, b))
        record = dict(molecule_id=mid, early_key=ek, final_key=fk, disagreement=ek != fk,
                      early_in_final=ek in [smiles_to_inchikey14(s) for s in b[mid]],
                      pair_scored=False, public_margin=None, v80_margin=None,
                      query_library_max=None, early_main_top1=False, early_source_votes=0,
                      both_simulators_prefer_early=False, paired_spectra=0,
                      complete_spectrum_pairs=False, spectrum_preference=None)
        group = groups[0][mid].set_index('metric_key')
        if ek in group.index and fk in group.index:
            e, f = group.loc[ek], group.loc[fk]
            record['query_library_max'] = float(group.library_max.max())
            record['early_main_top1'] = bool(e.main_rank == 1)
            record['early_source_votes'] = sum(int(e[c] == 1) for c in ['main_rank', 'engine2_rank', 'pubchem_rank'])
            record['both_simulators_prefer_early'] = bool(
                np.isfinite([e.ice, e.gl, f.ice, f.gl]).all() and e.ice > f.ice and e.gl > f.gl)
        margins = []
        for model in (1, 2):
            g = groups[model][mid].set_index('metric_key')
            margin = None
            if (ek in g.index and fk in g.index and bool(g.loc[[ek, fk], 'neural_ok'].all())
                    and np.isfinite(g.loc[[ek, fk], 'neural_score']).all()):
                scale = float(g.neural_score.std(ddof=0))
                if np.isfinite(scale) and scale > 0:
                    margin = float((g.loc[ek, 'neural_score'] - g.loc[fk, 'neural_score']) / scale)
            margins.append(margin)
        record.update(public_margin=margins[0], v80_margin=margins[1],
                      pair_scored=all(m is not None for m in margins))
        g = groups[3].get(mid)
        if g is not None:
            paired = g[g.candidate_key.isin([ek, fk])].pivot(
                index='spectrum_id', columns=['model', 'candidate_key'], values='score')
            needed = [(model, key) for model in ['public', 'v80'] for key in [ek, fk]]
            # Both candidates must have finite scores from both models on EVERY recorded spectrum.
            if ek != fk and all(col in paired for col in needed):
                paired = paired[needed].replace([np.inf, -np.inf], np.nan).dropna()
                n = len(paired)
                record['paired_spectra'] = n
                expected = int(group.n_spectra.max()) if len(group) else 0
                record['complete_spectrum_pairs'] = bool(n == g.spectrum_id.nunique() == expected)
                if n:
                    record['spectrum_preference'] = float(np.logical_and(*[
                        paired[(m, ek)].to_numpy() > paired[(m, fk)].to_numpy()
                        for m in ['public', 'v80']]).mean())
        records.append(record)
    return pd.DataFrame(records)


def masks(stats, cfg):
    """Fixed, small rule family; missing evidence always leaves the final baseline alone."""
    disagree = stats.disagreement
    paired = stats.pair_scored
    neural = paired & stats.public_margin.ge(0) & stats.v80_margin.ge(0)
    result = {'keep_final': pd.Series(False, index=stats.index), 'always_early_leader': disagree}
    result['source_agreement'] = disagree & stats.early_source_votes.ge(cfg['minimum_source_votes'])
    result['library_and_neural'] = (disagree & neural & stats.early_main_top1
        & stats.query_library_max.ge(cfg['library_gate']))
    result['simulators_and_neural'] = disagree & neural & stats.both_simulators_prefer_early
    for gap in cfg['margin_gates']:
        result[f'both_models_margin_{gap}'] = disagree & paired & stats.public_margin.ge(gap) & stats.v80_margin.ge(gap)
    for fraction in cfg['spectrum_gates']:
        result[f'spectra_fraction_{fraction}'] = (disagree & neural & stats.complete_spectrum_pairs
            & stats.paired_spectra.ge(cfg['minimum_spectra']) & stats.spectrum_preference.ge(fraction))
    return result


def promote(early, final, keep_ids):
    """Leader-only intervention: final tail order is fixed; absent leaders explicitly consume a slot."""
    a, b = strict_rankings(early), strict_rankings(final)
    rows = []
    for mid, original in b.items():
        chosen = dedupe_candidates([a[mid][0]] + original) if mid in keep_ids else original
        rows.append(dict(molecule_id=mid, smiles=';'.join(chosen)))
    return pd.DataFrame(rows)


def effects(new, base, labels, cfg):
    """Paired scaffold bootstrap; count lost/gained correct leaders explicitly."""
    g = new.merge(base, on='molecule_id', suffixes=('_new', '_base'), validate='one_to_one')
    g = g.merge(labels[['molecule_id', 'scaffold']], on='molecule_id', validate='one_to_one')
    g['delta'] = g.rr_new - g.rr_base
    clusters = g.groupby('scaffold', sort=True).delta.agg(['sum', 'size']).to_numpy()
    rng = np.random.default_rng(cfg['seed'])
    values = []
    for _ in range(cfg['bootstrap_draws']):
        sample = clusters[rng.integers(0, len(clusters), len(clusters))]
        values.append(float(sample[:, 0].sum() / sample[:, 1].sum()))
    return dict(n=len(g), scaffold_clusters=len(clusters), delta=float(g.delta.mean()),
                ci95=np.quantile(values, [.025, .975]).tolist(),
                improved=int(g.delta.gt(0).sum()), worsened=int(g.delta.lt(0).sum()),
                correct_leaders_lost=int((g.top1_base & ~g.top1_new).sum()),
                correct_leaders_gained=int((~g.top1_base & g.top1_new).sum()))


def select_rule(scores, base, labels, changes, cfg):
    """Only calibration labels enter selection; zero-gain ties keep the baseline."""
    calibration = labels[labels.role.eq('calibration')]
    ids = set(calibration.molecule_id)
    base = base[base.molecule_id.isin(ids)]
    selected, best, rows = 'keep_final', 0., []
    for name, per in scores.items():
        effect = effects(per[per.molecule_id.isin(ids)], base, calibration, cfg)
        eligible = (changes[name] >= cfg['minimum_calibration_changes']
                    and effect['correct_leaders_lost'] <= cfg['maximum_calibration_leader_losses'])
        rows.append(dict(rule=name, calibration_changes=changes[name], eligible=eligible, **effect))
        if eligible and effect['delta'] > best:
            selected, best = name, effect['delta']
    return selected, rows


def run(path, out, cfg):
    started = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'selected_rule.json').exists():
        raise ValueError('Policy already selected in this folder; preserve it and start a fresh run')
    source = Evidence(path)
    marker = json.loads(source.read('evidence.json'))
    if marker.get('schema') != 1 or marker.get('complete') is not True:
        raise ValueError('Need the completed exp088 evidence archive, not setup or failed output')
    source_config = json.loads(source.read('config.json'))
    if source_config.get('exp_id') != cfg['expected_evidence_exp_id']:
        raise ValueError('Wrong evidence experiment; use completed exp088, not the old exp081 ZIP')
    labels = source.frame('labels.parquet')
    early = trace_predictions(source.frame('trace/baseline_core_43.parquet'))
    final = source.frame('final.csv')
    if labels.molecule_id.duplicated().any() or set(labels.molecule_id) != set(final.molecule_id):
        raise ValueError('Labeled and prediction cohorts differ')
    if not {'calibration', 'report'} <= set(labels.role):
        raise ValueError('Both calibration and report roles required')
    if labels.scaffold.isna().any() or labels.scaffold.eq('').any():
        raise ValueError('Scaffold groups required for disjoint evaluation and bootstrap')
    cal = labels[labels.role.eq('calibration')]
    report = labels[labels.role.eq('report')]
    if set(cal.scaffold) & set(report.scaffold):
        raise ValueError('Calibration/report scaffolds overlap')
    stats = features(early, final, *[source.frame(n) for n in [
        'neural_candidate_features.parquet', 'neural_public.parquet', 'neural_ours.parquet', 'spectrum_scores.parquet']])
    decisions = masks(stats, cfg)
    frames, scores, changes = {}, {}, {}
    for name, mask in tqdm(decisions.items(), desc='Evaluate frozen rule family', miniters=5, maxinterval=20):
        chosen = set(stats.loc[mask, 'molecule_id'])
        frames[name] = promote(early, final, chosen)
        scores[name] = bd.per_molecule(frames[name], labels)
        changes[name] = len(chosen & set(cal.molecule_id))
    name, selection = select_rule(scores, scores['keep_final'], labels, changes, cfg)
    # Save the policy BEFORE inspecting report effects. Replaying this archive remains development.
    policy = dict(revision=REVISION, selected_rule=name, deployable=False, selection_role='calibration',
                  rule_config=cfg, limitation='Previously inspected cohort; imported model exposure unknown')
    io.write_json(out / 'selected_rule.json', policy)
    io.write_frame(out / 'calibration_rules.parquet', pd.DataFrame(selection))
    arms = {}
    for arm in ['keep_final', 'always_early_leader', name]:
        per = scores[arm]
        arms[arm] = dict(metrics=bd.summary(per), report_metrics=bd.summary(per[per.role.eq('report')]),
                        report_effect=effects(per[per.role.eq('report')],
                            scores['keep_final'][scores['keep_final'].role.eq('report')], report, cfg))
    selected = scores[name]
    effect = arms[name]['report_effect']
    signal = (effect['delta'] >= cfg['minimum_report_delta'] and effect['ci95'][0] > 0
              and effect['correct_leaders_lost'] <= cfg['maximum_report_leader_losses'])
    baseline = scores['keep_final'].set_index('molecule_id')
    earlier = scores['always_early_leader'].set_index('molecule_id').loc[baseline.index]
    table = stats.merge(labels[['molecule_id', 'role', 'novelty_proxy']], on='molecule_id', validate='one_to_one')
    table['keep_early'] = decisions[name].to_numpy()
    table = table.merge(scores['keep_final'][['molecule_id', 'rr', 'top1']].rename(
        columns={'rr': 'final_rr', 'top1': 'final_top1'}), on='molecule_id', validate='one_to_one')
    table = table.merge(scores['always_early_leader'][['molecule_id', 'rr', 'top1']].rename(
        columns={'rr': 'early_rr', 'top1': 'early_top1'}), on='molecule_id', validate='one_to_one')
    counts = table.groupby(['role', 'disagreement', 'early_top1', 'final_top1'], dropna=False).size().reset_index(name='n')
    io.write_frame(out / 'leader_decisions.parquet', table)
    io.write_frame(out / 'disagreement_outcomes.parquet', counts)
    io.write_frame(out / 'per_molecule.parquet', pd.concat([p.assign(arm=a) for a, p in scores.items()], ignore_index=True))
    frames[name].to_csv(out / 'selected_predictions.csv', index=False)
    early_per = bd.per_molecule(early, labels)
    oracle = np.maximum(baseline.rr.to_numpy(), earlier.rr.to_numpy())
    report_mask = baseline.index.isin(report.molecule_id)
    metrics = dict(verdict='DEVELOPMENT_SIGNAL_ONLY' if signal else 'NO_SUPPORTED_GATE',
        selected_rule=name, deployable=False, arms=arms, core43_full_context=bd.summary(early_per),
        oracle_report_mrr=float(oracle[report_mask].mean()),
        oracle_note='Truth-selected upper bound for this leader-only intervention, never a selectable policy',
        exposure=bd.EXPOSURE, fresh_confirmation_required=True, public_lb=None,
        role_counts=labels.role.value_counts().to_dict(), molecules=len(labels),
        incomplete_final_lists=int(final.smiles.str.split(';').map(len).lt(25).sum()),
        changes=int(decisions[name].sum()), elapsed_seconds=time.monotonic() - started)
    io.write_json(out / 'input_record.json', dict(path=str(source.path.resolve()),
        bytes=source.path.stat().st_size if source.path.is_file() else None,
        evidence=marker, source_config=source_config, source='completed exp088', rows=len(labels), stop_cell=43))
    io.write_json(out / 'metrics.json', metrics)
    print('SELECTED', name, '| report effect', effect, '|', metrics['verdict'], flush=True)
    print('Decision counts by role:', counts.to_dict('records'), flush=True)
    return metrics

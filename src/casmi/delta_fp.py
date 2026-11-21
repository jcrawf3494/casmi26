"""exp_142: our own delta-fingerprint model for FRIGID's decoder (Author: J).

FRIGID decodes from a binary Morgan-4096 (radius 2) fingerprint. exp_104's adapted MIST encoder
gives an L2 Tanimoto to truth around exp_104's ``mist_fp_tanimoto_mean``; the judge's top allowed
relative is often closer (exp_136 measures it). This model starts from the relative and predicts
the edit: inputs are the judge's 2048-bit fingerprint head, its spectrum embeddings z, the top
relative's Morgan-4096 bits and its judge score and mass offset; the target is the truth's
Morgan-4096. The output logit is the relative's bit logit plus a learned correction, so the model
begins at "copy the relative" and only learns the delta.

Training molecules are exp_100's adaptation set (074 calibration/report molecules outside the
benchmark, whose judge outputs are out-of-sample). Their own structure is removed from their
relatives so training looks like the absent cohort. Epoch and threshold are chosen on benchmark
calibration absent molecules; the report role is read once. Output: per benchmark molecule
probabilities plus the chosen threshold, for exp_141's ``fp_override`` arm.
No competitor weights: every input is our judge, our pool and RDKit.
"""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import sprint_io as io

REVISION = 1
BITS = 4096


def tag(cfg):
    return cfg['exp_id'].replace('_', '')


def top_relative(rel, own_key=None):
    """First relative that is not the molecule's own structure (adaptation molecules may find themselves)."""
    g = rel if own_key is None else rel[rel.candidate_key.ne(own_key)]
    return g.iloc[0] if len(g) else None


def design(judge_folder, ids, own_keys, masses):
    """Inputs per molecule: judge fp (2048), flattened z, relative Morgan-4096, relative score, mass offset."""
    from tqdm.auto import tqdm
    from .slot1_checks import morgan4096
    folder = Path(judge_folder)
    index = pd.read_parquet(folder / 'index.parquet'); row = dict(zip(index.molecule_id, index.row))
    z = np.load(folder / 'z.npy', mmap_mode='r'); fp = np.load(folder / 'fingerprints.npy', mmap_mode='r')
    rel = pd.read_parquet(folder / 'relatives.parquet').sort_values(['molecule_id', 'relative_rank'], kind='stable')
    rel_by = {m: g for m, g in rel.groupby('molecule_id', sort=True)}
    dense, bits, keep = [], [], []
    for mid in tqdm(ids, desc='delta-fingerprint inputs', miniters=50, maxinterval=20):
        r = top_relative(rel_by.get(mid, rel.iloc[:0]), own_keys.get(mid))
        rb = morgan4096(r.smiles) if r is not None else None
        if mid not in row or rb is None:
            continue
        i = row[mid]
        dense.append(np.concatenate([np.asarray(fp[i], np.float32), np.asarray(z[i], np.float32).reshape(-1),
                                     [float(r.score), float(r.mass - masses[mid]) / 100.]]).astype(np.float32))
        bits.append(rb.astype(np.float32)); keep.append(mid)
    return keep, np.stack(dense), np.stack(bits)


def targets(smiles):
    from .slot1_checks import morgan4096
    return np.stack([morgan4096(s).astype(np.float32) for s in smiles])


def tanimoto_rows(pred, truth):
    p, t = pred.astype(bool), truth.astype(bool)
    return (p & t).sum(1) / np.maximum((p | t).sum(1), 1)


class Model:
    """logit = alpha * relative-bit prior + MLP(dense, relative bits); starts at 'copy the relative'."""

    def __new__(cls, dense_dim, hidden, dropout, prior_logit):
        import torch
        from torch import nn

        class Delta(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(dense_dim + BITS, hidden), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, BITS))
                nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
                self.alpha = nn.Parameter(torch.tensor(float(prior_logit)))

            def forward(self, dense, rel):
                return self.alpha * (2 * rel - 1) + self.net(torch.cat([dense, rel], 1))
        return Delta()


def train(cfg, xd, xb, y, valid, device):
    import torch
    torch.manual_seed(cfg['seed'])
    mean, std = xd.mean(0), xd.std(0) + 1e-6
    norm = lambda a: torch.as_tensor((a - mean) / std, device=device)
    model = Model(xd.shape[1], cfg['hidden'], cfg['dropout'], cfg['prior_logit']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    xd_t, xb_t, y_t = norm(xd), torch.as_tensor(xb, device=device), torch.as_tensor(y, device=device)
    vd, vb, vy = norm(valid[0]), torch.as_tensor(valid[1], device=device), valid[2]
    rng = np.random.default_rng(cfg['seed']); best = dict(score=-1.); log = []
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // cfg['batch'])):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xd_t[idx], xb_t[idx]), y_t[idx],
                                                                       pos_weight=torch.tensor(cfg['pos_weight'], device=device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(vd, vb)).cpu().numpy()
        scores = {t: float(tanimoto_rows(p > t, vy).mean()) for t in cfg['thresholds']}
        t_best = max(scores, key=scores.get); log.append(dict(epoch=epoch, loss=float(loss.item()), threshold=t_best, tanimoto=scores[t_best]))
        if scores[t_best] > best['score']:
            best = dict(score=scores[t_best], threshold=t_best, epoch=epoch, state={k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best['state'])
    return model, (mean, std), best, log


def predict(model, scale, xd, xb, device):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor((xd - scale[0]) / scale[1], device=device), torch.as_tensor(xb, device=device))).cpu().numpy()


def run(cfg, paths, out):
    import torch
    from .class3_bench import Bench, BENCH_FILES, JUDGE_FILES, require_stages, finite
    from .class3_eval import bootstrap
    from .slot1_checks import mist_tanimoto
    started = time.monotonic(); out = Path(out); t = tag(cfg)
    runs = require_stages(cfg, paths, {'benchmark': BENCH_FILES, 'judge': JUDGE_FILES + ('relatives.parquet', 'adaptation.parquet'),
                                       'frigid_adapted': ('generated.jsonl',)})
    bench = Bench(runs['benchmark']); judge = runs['judge']; device = 'cuda' if torch.cuda.is_available() else 'cpu'
    adapt = pd.read_parquet(judge / 'adaptation.parquet')
    bench.assert_disjoint(adapt.key, 'delta-fingerprint training set')
    answers = bench.answers().set_index('molecule_id')
    q = bench.queries.set_index('molecule_id')
    a_ids, a_dense, a_bits = design(judge, adapt.molecule_id.tolist(), dict(zip(adapt.molecule_id, adapt.key)),
                                    dict(zip(adapt.molecule_id, adapt.neutral_mass)))
    a_y = targets(adapt.set_index('molecule_id').loc[a_ids, 'smiles'])
    b_ids, b_dense, b_bits = design(judge, sorted(q.index), {}, q.neutral_mass.to_dict())
    b_y = targets(answers.loc[b_ids, 'smiles'])
    role = answers.loc[b_ids, 'role'].to_numpy(); absent = answers.loc[b_ids, 'cohort'].eq('absent').to_numpy()
    cal = (role == 'calibration') & absent; rep = (role == 'report') & absent
    model, scale, best, log = train(cfg, a_dense, a_bits, a_y, (b_dense[cal], b_bits[cal], b_y[cal]), device)
    probs = predict(model, scale, b_dense, b_bits, device)
    pred = probs > best['threshold']
    tani_model = tanimoto_rows(pred, b_y); tani_rel = tanimoto_rows(b_bits > .5, b_y)
    mist = mist_tanimoto(runs['frigid_adapted']); tani_mist = np.array([mist.get(m, np.nan) for m in b_ids])
    summary = {}
    for name, mask in (('calibration_absent', cal), ('report_absent', rep)):
        both = mask & np.isfinite(tani_mist)
        summary[name] = dict(n=int(mask.sum()), model=float(tani_model[mask].mean()), relative_top1=float(tani_rel[mask].mean()),
                             mist_l2=float(np.nanmean(tani_mist[mask])) if both.any() else None,
                             model_minus_mist=bootstrap(tani_model[both] - tani_mist[both], cfg['seed'], cfg['bootstrap_draws']) if both.any() else None,
                             model_minus_relative=bootstrap(tani_model[mask] - tani_rel[mask], cfg['seed'], cfg['bootstrap_draws']))
    np.save(out / f'{t}_delta_fp.npy', probs.astype(np.float16))
    io.write_frame(out / f'{t}_delta_fp_index.parquet', pd.DataFrame(dict(molecule_id=b_ids, row=np.arange(len(b_ids)))))
    torch.save(model.state_dict(), out / f'{t}_delta_model.pt')
    io.write_json(out / f'{t}_delta_fp.json', dict(threshold=best['threshold'], epoch=best['epoch'], scale_dim=int(a_dense.shape[1]),
                                                     train_molecules=len(a_ids), benchmark_molecules=len(b_ids)))
    io.write_frame(out / f'{t}_training_log.parquet', pd.DataFrame(log))
    rep_s = summary['report_absent']; ci = (rep_s['model_minus_mist'] or {}).get('ci95')
    verdict = ('DELTA_FP_BEATS_MIST' if ci and ci[0] > 0 else 'DELTA_FP_NOT_BETTER_THAN_MIST')
    print(pd.DataFrame(summary).T.drop(columns=['model_minus_mist', 'model_minus_relative']).to_string())
    print('report absent, model - MIST:', rep_s['model_minus_mist'], '| model - relative:', rep_s['model_minus_relative'])
    print('VERDICT:', verdict, '| chosen threshold', best['threshold'], 'epoch', best['epoch'], flush=True)
    return finite(dict(verdict=verdict, revision=REVISION, summary=summary, threshold=best['threshold'], epoch=best['epoch'],
                       train_molecules=len(a_ids), inputs={k: str(v) for k, v in runs.items()}, seconds=time.monotonic() - started,
                       caveat='Benchmark absent cohort is a C3 proxy; the report role was read by earlier experiments. '
                              'Tanimoto gain is a means, not MRR: exp_141 fp_override measures recall and promotion.'))

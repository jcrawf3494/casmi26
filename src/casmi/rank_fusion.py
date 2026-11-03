"""exp_057 / exp_058: leader-locked reciprocal-rank fusion and gated same-formula swaps (idea_117, idea_118).

Our 0.244 champion (exp_028 v4) fuses Layer A and the path-B ranker with `ranker_prod.fuse`: Layer
A's top similarity against `fusion_tau` decides which list leads for 3 slots, then the two lists
alternate. The public 0.477 / 0.480 notebooks, read for ideas only on 2026-10-28 and 2026-11-03
(nothing of theirs is used — no weights, lists, constants or code), order the same kind of
two-channel evidence differently, and this module reimplements the two parts we can test on our
own candidates:

1. **Reciprocal-rank fusion with one weight set for rank 1 and another for ranks 2-25.** A
   candidate at rank r_c in channel c scores sum_c w_c / (offset + r_c). The leader is chosen with
   the rank-1 weights and every remaining slot with the tail weights, so the channel trusted to
   pick rank 1 stays in charge of rank 1 while the other channel can sort the tail much harder.
   We keep Layer A's confidence gate, because our two channels do not see the same candidates:
   below the gate Layer A's hits are analogues rather than answers (exp_030: the ranker alone beat
   every fused list on class-2 stand-ins), so each side of the gate gets its own two weight sets.
2. **Same-formula swaps that need spectral evidence.** An adjacent pair inside ranks
   2..`swap_window` that shares a molecular formula is swapped only when the lower candidate
   explains more fragment intensity by `margin` on average AND on at least `votes` of the
   molecule's spectra. The leader is replaced only below a library-match gate, with at least
   `min_spectra` usable spectra, by a same-formula contender from ranks 2..`depth` that also clears
   both evidence tests and ranks above the leader in the ranker; the old leader then sits at rank 2
   and the swaps leave ranks 1-2 alone. Fragment explanation is our own bond-cut approximation,
   `parallel_avenues.fragment_masses`.

Both are **ordering-only**: they re-sort the candidates the champion already produces and never add
one, so a paired comparison against the champion's gate isolates the ordering rule (idea_118's
frozen-slate requirement). Everything works on metric keys (InChIKey14 after the metric's
canonicalization), so the two channels' candidates meet on the identity the board scores.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from . import fp_ranker as fr
from . import fusion_gate as fg
from . import next72 as n72
from . import parallel_avenues as pa
from . import ranker_prod as rp
from . import source_prior as sp

NOT_RANKED = math.inf
CHANNELS = ('layer_a', 'ranker')
RRF_FIELDS = ('fusion_tau', 'offset', 'conf_ranker_top', 'conf_ranker_mid',
              'unc_layer_a_top', 'unc_layer_a_mid')
ISOMER_MODES = ('swaps', 'leader', 'both')


# ---- the ranker channel, on metric keys ----------------------------------------------------------

def ranker_key_arms(models, rows, pool, cfg, lams, device='cpu', n=25):
    """{lam: the ranker's top `n` metric keys} from one embedding and one window per molecule.

    The same window, scores, source prior and filler as `next72.rank_with_prior` — the champion's
    ranker list — returned as pool keys instead of SMILES so the two channels can be matched on
    the metric identity. Pool keys are unique per row, so the order is the champion's order.
    """
    lams = sorted({float(lam) for lam in lams})
    masses = [rp.query_mass(r, cfg) for r in rows]
    masses = [m for m in masses if np.isfinite(m)]
    if not masses:
        return {lam: [] for lam in lams}, 0
    mass = float(np.median(masses))
    ids = pool.window(mass, cfg['candidate_ppm'])
    score = None
    if len(ids):
        single, merged = rp.embed(models, rows, mass, cfg, device)
        score = fr.two_view_scores(single, merged, pool.fps(ids))
    external = pool.frame.source.to_numpy() == 'external'
    out = {}
    for lam in lams:
        adjusted = None if score is None else sp.apply_prior(score, external[ids], lam)
        order = rp.order_from_scores(ids, adjusted, pool, mass, n)
        out[lam] = fg.dedupe_keys([pool.keys[i] for i in order], n)
    return out, int(len(ids))


def smiles_lookup(best_smiles, pool):
    """key -> SMILES: Layer A's library SMILES first, then the ranking pool's, else None."""
    def smiles_of(key):
        smi = best_smiles.get(key)
        if smi is None and key in pool.at:
            smi = pool.smiles[pool.at[key]]
        return smi
    return smiles_of


# ---- reciprocal-rank fusion ----------------------------------------------------------------------

def ranks_of(keys):
    """{key: 1-based first position}; a repeated key keeps its best rank."""
    out = {}
    for position, key in enumerate(keys, start=1):
        out.setdefault(key, position)
    return out


def rrf_scores(ranks, weights, offset):
    """{key: sum over channels of w / (offset + rank)} for every key any channel ranks."""
    scores = {}
    for name, channel in ranks.items():
        w = float(weights.get(name, 0.0))
        for key, position in channel.items():
            scores[key] = scores.get(key, 0.0) + (w / (offset + position) if w else 0.0)
    return scores


def _sort_key(key, scores, ranks, names):
    """Higher score first; ties by best rank in any channel, then by channel order, then key."""
    positions = tuple(ranks[name].get(key, NOT_RANKED) for name in names)
    return (-scores.get(key, 0.0), min(positions), positions, key)


def rrf_order(lists, top_weights, mid_weights, offset=3.0, n=25):
    """One fused key list: the leader by `top_weights`, every later slot by `mid_weights`.

    `lists` maps a channel name to its ordered keys. A key no channel ranks is never invented, so
    the result is a re-ordering of the union. Rank-1 weights that are all zero fall back to the
    tail weights rather than leaving the leader to the tie-break.
    """
    names = list(lists)
    ranks = {name: ranks_of(lists[name]) for name in names}
    universe = list(dict.fromkeys(k for name in names for k in lists[name]))
    if not universe:
        return []
    lead_weights = top_weights if any(float(v) for v in top_weights.values()) else mid_weights
    lead_scores = rrf_scores(ranks, lead_weights, offset)
    leader = min(universe, key=lambda k: _sort_key(k, lead_scores, ranks, names))
    tail_scores = rrf_scores(ranks, mid_weights, offset)
    tail = sorted((k for k in universe if k != leader),
                  key=lambda k: _sort_key(k, tail_scores, ranks, names))
    return ([leader] + tail)[:n]


def is_confident(top, tau):
    """Layer A's gate, exactly as `ranker_prod.fuse_order` applies it."""
    return top is not None and np.isfinite(top) and top >= tau


def regime_weights(setting, confident):
    """(rank-1 weights, tail weights). Above the gate Layer A anchors at 1 and the ranker's weight
    is swept; below it the ranker anchors at 1 and Layer A's weight is swept."""
    if confident:
        return ({'layer_a': 1.0, 'ranker': float(setting['conf_ranker_top'])},
                {'layer_a': 1.0, 'ranker': float(setting['conf_ranker_mid'])})
    return ({'layer_a': float(setting['unc_layer_a_top']), 'ranker': 1.0},
            {'layer_a': float(setting['unc_layer_a_mid']), 'ranker': 1.0})


def gated_rrf(layer_a, top, ranker, setting, n=25):
    """The fused key list one RRF setting produces for one molecule."""
    top_w, mid_w = regime_weights(setting, is_confident(top, setting['fusion_tau']))
    return rrf_order({'layer_a': list(layer_a), 'ranker': list(ranker)}, top_w, mid_w,
                     float(setting['offset']), n)


def gate_order(layer_a, top, ranker, gate, n=25):
    """The champion's fused key list (`ranker_prod.fuse_order`, deduped to `n`)."""
    return fg.dedupe_keys(rp.fuse_order(list(layer_a), top, list(ranker), gate), n)


def rrf_grid(cfg):
    """Every RRF setting the sweep scores, in a fixed order."""
    axes = [cfg['rrf_tau_grid'], cfg['rrf_offset_grid'], cfg['rrf_conf_ranker_top'],
            cfg['rrf_conf_ranker_mid'], cfg['rrf_unc_layer_a_top'], cfg['rrf_unc_layer_a_mid']]
    return [dict(zip(RRF_FIELDS, map(float, values))) for values in itertools.product(*axes)]


# ---- fragment evidence and gated same-formula swaps ----------------------------------------------

def explanation_profile(smiles, spectra, cfg):
    """Explained share of sqrt-intensity per spectrum; NaN where the adduct is unsupported.

    The per-spectrum form of `parallel_avenues.fragment_explanation_score`, which averages over
    spectra: the swap gate needs each spectrum's value to count votes. The bond-cut fragments are
    computed once per structure and reused across spectra.
    """
    out = np.full(len(spectra), np.nan)
    neutral = pa.fragment_masses(smiles, cfg['max_cuts'], cfg['max_bonds'],
                                 cfg['max_fragments'], cfg['hydrogen_transfer'])
    for i, row in enumerate(spectra):
        if str(row.adduct) not in cfg['supported_adducts']:
            continue
        mz = np.asarray(row.ms2_mzs, dtype=float)
        intensity = np.asarray(row.ms2_normalized_intensities, dtype=float)
        good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
        mz, intensity = mz[good], intensity[good]
        if not len(mz):
            continue
        if not len(neutral):
            out[i] = 0.0
            continue
        sign = -1.0 if str(row.ionization_mode).lower().startswith('neg') else 1.0
        ions = np.sort(neutral + sign * pa.PROTON_MASS)
        keep = np.argsort(-intensity, kind='stable')[:cfg['score_peaks']]
        mz, weight = mz[keep], np.sqrt(intensity[keep])
        at = np.searchsorted(ions, mz)
        gap = np.minimum(np.abs(mz - ions[np.clip(at - 1, 0, len(ions) - 1)]),
                         np.abs(mz - ions[np.clip(at, 0, len(ions) - 1)]))
        tolerance = np.maximum(cfg['fragment_da'], mz * cfg['fragment_ppm'] * 1e-6)
        out[i] = float(weight[gap <= tolerance].sum() / weight.sum())
    return out


class FragmentEvidence:
    """Formulas and per-spectrum explanation profiles, each computed once and cached.

    A profile depends on the query's spectra and the candidate structure only, so it is shared by
    every fusion setting and both scenarios of one query.
    """

    def __init__(self, cfg, smiles_of):
        self.cfg, self.smiles_of = cfg, smiles_of
        self._formula, self._profile = {}, {}

    def formula(self, key):
        if key not in self._formula:
            smi = self.smiles_of(key)
            self._formula[key] = n72.formula(smi) if smi else None
        return self._formula[key]

    def profile(self, query, key, spectra):
        cached = (query, key)
        if cached not in self._profile:
            smi = self.smiles_of(key)
            self._profile[cached] = (explanation_profile(smi, spectra, self.cfg) if smi
                                     else np.full(len(spectra), np.nan))
        return self._profile[cached]

    def size(self):
        return dict(formulas=len(self._formula), profiles=len(self._profile))


def margin_votes(challenger, incumbent):
    """(mean explained-share gain, share of spectra where the challenger explains more)."""
    a, b = np.asarray(challenger, dtype=float), np.asarray(incumbent, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return -math.inf, 0.0
    diff = a[ok] - b[ok]
    return float(diff.mean()), float((diff > 0).mean())


def _supported(spectra, cfg):
    return sum(str(r.adduct) in cfg['supported_adducts'] for r in spectra)


def isomer_overlay(order, query, spectra, top, ranker_ranks, evidence, setting):
    """`order` with gated same-formula moves applied, and what moved.

    Leader rule (modes 'leader' and 'both'): only when Layer A's top similarity is below
    `lib_gate` and the molecule has at least `min_spectra` spectra the scorer can read. A
    contender in ranks 2..`depth` with the leader's formula must beat it by `margin` and on
    `votes` of the spectra, and must rank above it in the ranker; the strongest such contender
    leads and the old leader drops to rank 2. Swaps (modes 'swaps' and 'both'): adjacent
    same-formula pairs inside ranks 2..`swap_window` (3..`swap_window` after a leader move, so the
    old leader keeps rank 2), at most `max_swaps`, each under the same two evidence tests.
    """
    out, diag = list(order), dict(leader_moved=False, swaps=0)
    if len(out) < 2:
        return out, diag
    mode = setting['mode']
    cfg = evidence.cfg
    if mode in ('leader', 'both') and not is_confident(top, setting['lib_gate']) \
            and _supported(spectra, cfg) >= setting['min_spectra']:
        leader = out[0]
        formula = evidence.formula(leader)
        best = None
        if formula is not None:
            lead_profile = evidence.profile(query, leader, spectra)
            lead_rank = ranker_ranks.get(leader, NOT_RANKED)
            for position in range(1, min(int(setting['depth']), len(out))):
                key = out[position]
                if evidence.formula(key) != formula:
                    continue
                if ranker_ranks.get(key, NOT_RANKED) >= lead_rank:
                    continue
                margin, votes = margin_votes(evidence.profile(query, key, spectra), lead_profile)
                if margin >= setting['margin'] and votes >= setting['votes'] \
                        and (best is None or margin > best[0]):
                    best = (margin, position)
        if best is not None:
            out.insert(0, out.pop(best[1]))
            diag['leader_moved'] = True
    if mode in ('swaps', 'both'):
        i = 2 if diag['leader_moved'] else 1
        stop = min(int(setting['swap_window']), len(out))
        while i + 1 < stop and diag['swaps'] < setting['max_swaps']:
            upper, lower = out[i], out[i + 1]
            formula = evidence.formula(upper)
            if formula is not None and evidence.formula(lower) == formula:
                margin, votes = margin_votes(evidence.profile(query, lower, spectra),
                                             evidence.profile(query, upper, spectra))
                if margin >= setting['margin'] and votes >= setting['votes']:
                    out[i], out[i + 1] = lower, upper
                    diag['swaps'] += 1
                    i += 2
                    continue
            i += 1
    return out, diag


def isomer_grid(cfg):
    """Every swap setting the sweep scores: each mode at each margin, the other gates fixed."""
    fixed = {k: cfg[f'isomer_{k}'] for k in ('votes', 'depth', 'lib_gate', 'min_spectra',
                                              'swap_window', 'max_swaps')}
    return [dict(fixed, mode=mode, margin=float(margin))
            for mode in cfg['isomer_modes'] for margin in cfg['isomer_margins']]


def shipped_order(layer_a, top, ranker, settings, gate, n=25, evidence=None, query=None,
                  spectra=()):
    """exp_058: the ordering exp_057 cleared, applied to one test molecule's two key lists.

    `settings` is exp_057's `exp058_settings.json`: `fusion_rule` 'rrf' (with its `rrf` setting)
    or 'gate' (the champion's own order), then the swap overlay when `isomer` is set. Returns
    (ordered keys, what the overlay moved).
    """
    if settings['fusion_rule'] == 'rrf':
        order = gated_rrf(layer_a, top, ranker, settings['rrf'], n)
    elif settings['fusion_rule'] == 'gate':
        order = gate_order(layer_a, top, ranker, gate, n)
    else:
        raise ValueError(f"unknown fusion_rule {settings['fusion_rule']!r}")
    diag = dict(leader_moved=False, swaps=0)
    if settings.get('isomer'):
        if evidence is None:
            raise ValueError('the swap overlay needs fragment evidence')
        order, diag = isomer_overlay(order, query, list(spectra), top, ranks_of(ranker), evidence,
                                     settings['isomer'])
    return order[:n], diag


# ---- evaluation ----------------------------------------------------------------------------------

def rr_matrix(records, rules, n=25, progress=None):
    """[rows x rules] reciprocal ranks of the answer; each rule maps a row dict to ordered keys."""
    it = progress(records) if progress is not None else records
    return np.array([[fg.reciprocal_rank(rule(r), r['answer'], n) for rule in rules] for r in it],
                    dtype=float).reshape(len(records), len(rules))


def choose(objectives):
    """Index of the best objective; ties go to the earliest setting (the grids are ordered)."""
    objectives = np.asarray(objectives, dtype=float)
    return int(np.flatnonzero(objectives == objectives.max())[0])


def weighted_paired_gain(new, base, scenarios, weights, seed=42, draws=2000):
    """Class-share-weighted MRR gain of `new` over `base`, bootstrapped within each scenario.

    The same estimator as `fusion_gate.weighted_gain`, on two reciprocal-rank vectors, so any
    two rules — RRF, a swap overlay, or both — are compared on exactly exp_030's footing.
    """
    new, base, scen = np.asarray(new, float), np.asarray(base, float), np.asarray(scenarios)
    parts = {s: new[scen == s] - base[scen == s] for s in fg.SCENARIOS if (scen == s).any()}
    estimate = sum(float(weights[s]) * d.mean() for s, d in parts.items())
    rng = np.random.default_rng(seed)
    samples = [sum(float(weights[s]) * d[rng.integers(len(d), size=len(d))].mean()
                   for s, d in parts.items()) for _ in range(draws)]
    return dict(estimate=float(estimate),
                ci95=np.quantile(samples, [.025, .975]).tolist() if parts else None,
                n={s: int(len(d)) for s, d in parts.items()})


def given_reach(rr_new, rr_base, reachable):
    """Mean reciprocal ranks and their difference over rows whose answer either channel lists.

    exp_054's correction: rows the answer reaches in neither list score 0 under every ordering
    rule and only dilute a paired difference, so the ordering effect is also read on the rest.
    """
    mask = np.asarray(reachable, dtype=bool)
    if not mask.any():
        return dict(n=0, new=None, base=None, gain=None)
    a, b = np.asarray(rr_new, float)[mask], np.asarray(rr_base, float)[mask]
    return dict(n=int(mask.sum()), new=float(a.mean()), base=float(b.mean()),
                gain=float((a - b).mean()))


def changed_top1(orders_new, orders_base):
    """Share of molecules whose rank-1 key differs between two rules."""
    pairs = [(a[:1], b[:1]) for a, b in zip(orders_new, orders_base)]
    return float(np.mean([a != b for a, b in pairs])) if pairs else None

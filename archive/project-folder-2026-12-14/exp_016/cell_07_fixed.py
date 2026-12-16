# [cell 07] THE LADDER — one slate per (mode, K); all three methods rank that identical slate
# Fairness: the slate is built once per (mode, K, query) and handed unchanged to every method; every
# ranking call passes an EMPTY fallback list, so no method is credited for mass-ordered padding drawn
# from outside the slate (exp_014 and exp_015 both padded to 25 in their own runs — here nobody does).
_t0 = time.time()
PLAN = ld.ladder_plan(CONFIG['ladder_ks'], CONFIG['ladder_modes'], CONFIG['ladder_methods'])
print(f'{len(PLAN)} passes:', [(p["mode"], p["k"], p["method"]) for p in PLAN[:3]], '...')
ANSWERS = {q['id']: q['answer'] for q in QUERIES}
CLASSES = {q['id']: q['cls'] for q in QUERIES}
NO_ISOMERS = np.empty(0, dtype=np.int64)   # a formula the pool knows no isomers for: window-only slate

def isomers_for(q):
    # Not every query's formula is in the pool index: a C3 structure is absent from the pool entirely,
    # and a train row can carry a missing or differently spelled formula. `formula` mode then has no
    # fill to offer, which is a real property of the pool, not an error -- the slate stays at its
    # window size and the usable-K gate in cell 08 drops that rung from the decision.
    f = q['formula']
    return FORMULA_IDS.get(f, NO_ISOMERS) if isinstance(f, str) and f else NO_ISOMERS

def slate_for(q, mode, k, rng):
    # Seed index: the true structure when the pool has it, else the nearest-mass row. For an
    # unreachable query (every C3) no slate can contain the answer, so its MRR is honestly 0 and
    # the per-class recall column below says so.
    seed_idx = q['true_idx'] if q['true_idx'] is not None else int(np.argmin(np.abs(POOL_MASS - q['mass'])))
    return ld.densify(seed_idx, q['window'], k, mode=mode, center=q['mass'],
                      sorted_mass=SORTED_MASS, order=ORDER_MASS, rng=rng,
                      formula_ids=isomers_for(q))

def scores_for(method, q, slate, shared):
    if method == 'blind':
        return {int(i): -abs(POOL_MASS[int(i)] - q['mass']) for i in slate}
    if method == 'analog':
        combined = {}
        for m in shared['matches']:
            for idx, val in an.propagate(m, reps, REP_BV, POOL_BV, slate, CONFIG['sim_power']).items():
                combined[int(idx)] = max(combined.get(int(idx), 0.), float(val))
        return combined
    values = fr.two_view_scores(shared['z_single'], shared['z_merged'], FP_NP[slate])
    return {int(i): float(v) for i, v in zip(slate, values)}

_no_fill = sum(1 for q in QUERIES if len(isomers_for(q)) == 0)
print(f'  formula-mode fill: {len(QUERIES)-_no_fill}/{len(QUERIES)} queries have >=1 pool isomer '
      f'for their formula; the other {_no_fill} get a window-only slate in that mode')
SLATES, SIZES = {}, []
for mode in CONFIG['ladder_modes']:
    for k in sorted(int(x) for x in CONFIG['ladder_ks']):
        # one RNG per (mode, K) so the formula-mode subsample is reproducible and independent of
        # the order the plan happens to visit methods in
        rng = np.random.default_rng([CONFIG['seed'], CONFIG['ladder_modes'].index(mode), k])
        for q in QUERIES:
            s = slate_for(q, mode, k, rng)
            SLATES[(mode, k, q['id'])] = s
            SIZES.append(dict(mode=mode, k=k, id=q['id'], novelty=q['cls'], size=int(len(s)),
                              has_answer=int(q['true_idx'] is not None and q['true_idx'] in set(int(i) for i in s))))
SLATE_SIZES = pd.DataFrame(SIZES)
atomic_csv(SLATE_SIZES, OUT/'slate_sizes.csv')
RANKS = {}
for p in tqdm(PLAN, desc='cell 07 ladder passes', miniters=1):
    mode, k, method = p['mode'], p['k'], p['method']
    preds = {}
    for q in tqdm(QUERIES, desc=f'cell 07 {mode} K={k} {method}',
                  miniters=CONFIG['tqdm_miniters'], leave=False):
        slate = SLATES[(mode, k, q['id'])]
        sc = scores_for(method, q, slate, SHARED[q['id']])
        preds[q['id']] = (an.rank_scores(sc, slate, pool, [], n=CONFIG['n_rank']) if method != 'ranker'
                          else fr.rank_candidates(slate, [sc[int(i)] for i in slate], pool, [],
                                                  n=CONFIG['n_rank']))
    RANKS[(mode, k, method)] = preds
_chk = SLATE_SIZES.groupby(['mode','k'], sort=True)['size'].agg(['median','max']).reset_index()
print(_chk.to_string(index=False))
print(f'[cell 07 done] {(time.time()-_t0)/60:.1f}min · {len(RANKS)} ranked passes · '
      f'slate sizes written to {OUT}/slate_sizes.csv')

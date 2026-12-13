# ════ exp_202 · coverage portfolio in ranks 2-25 of the weak group · Author J ════
# Place this cell at the very END of a Copy & Edit of the scored 0.526 notebook -- after the STRAT
# cell, and after the exp_201 admission cell if that one is also in the notebook. It must run last:
# STRAT hands the weak group its pre-overlay list back, so anything written earlier is erased for
# exactly these molecules.
#
# What it does. Rank 1 is copied across untouched for every molecule, so top-1 cannot move. For the
# weak group only -- the notebook's own helper decides who that is -- ranks 2-25 are refilled from
# several independent supplies at once, round-robin, so a supply that is wrong costs the list a
# share of its depth instead of all of it:
#   isomers_1..n  every structure in the attached pools whose formula matches one of the list's own
#                 top formula hypotheses, the leader's formula first
#   generator     proposals exp_201 wrote, if that cell ran
# A pool that carries a formula column is read directly; one that does not is indexed with RDKit
# for the few hundred formulas the tails actually ask about, so no particular Dataset is required
# beyond something with a smiles column.
# Pools are read in size order with the first file's structures keeping priority, so attach the
# natural-product pool ahead of a general catalogue: within one formula every isomer has the same
# mass, so mass accuracy says nothing there. Inside each stream the candidates are ordered by
# Morgan-fingerprint Tanimoto to the leader: the leader is the one entry every spectral stage has
# already weighed, so when it is wrong the answer is more often a near relative of it than a
# stranger. That is a prior and not evidence -- when the pipeline fixed on the wrong chemistry
# outright it orders the tail badly, which is what spreading the places across hypotheses bounds.
# Set order_by_similarity False to fall back to source priority alone.
#
# On any failure the notebook's own submission.csv stands, untouched.
import json as exp202_json
import time as exp202_time
import traceback as exp202_tb

EXP202_CONFIG = {
    'enabled': True,
    'keep': 2,                 # original entries held directly below rank 1 before any new one
    'top_formulas': 3,         # how many formula hypotheses share the tail
    'consensus_depth': 5,      # entries of the list that vote on the formula
    'max_per_formula': 400,    # cap on structures taken from the pool for one formula
    'order_by_similarity': True,   # order inside a stream by Tanimoto to the leader
    'max_index_rows': 2000000,  # cap when a pool carries no formula column and RDKit supplies it
    'budget_s': 900.0,         # give up and keep the notebook's file past this
    'session_s': 8.85 * 3600,  # do not start this late into the session
}

EXP202_RESULT = {'status': 'not_run'}
exp202_t0 = exp202_time.time()
exp202_root = globals().get('ROOT')
if exp202_root is None:
    exp202_root = __import__('pathlib').Path('/kaggle/working')
try:
    if not EXP202_CONFIG['enabled']:
        raise RuntimeError('disabled by config')
    import pandas as exp202_pd

    from casmi import tail_flood as exp202_flood

    exp202_file = exp202_root / 'submission.csv'

    exp202_elapsed = exp202_time.time() - globals().get('T0', exp202_t0)
    assert exp202_elapsed < EXP202_CONFIG['session_s'], f'session at {exp202_elapsed:.0f}s'

    # The notebook's own helper is the authority on the weak group.
    exp202_helper = globals().get('_weak_group')
    if exp202_helper is not None:
        exp202_weak = sorted(str(m) for m in exp202_helper())
        exp202_source = 'notebook helper'
    else:
        from casmi import qwen_rescue as exp202_rescue
        exp202_weak = sorted(str(m) for m in exp202_rescue.weak_group(exp202_root))
        exp202_source = 'qwen_rescue port'
    assert exp202_weak, 'the weak group is empty'

    exp202_frame = exp202_pd.read_csv(exp202_file, dtype=str, keep_default_na=False)
    assert list(exp202_frame.columns) == ['molecule_id', 'smiles'], exp202_frame.columns.tolist()
    exp202_before = {str(m): s.split(';') for m, s in
                     zip(exp202_frame.molecule_id, exp202_frame.smiles)}

    # Formulas the tails will actually ask about, so a pool without a formula column can be
    # indexed for those alone instead of all of it.
    exp202_wanted = set()
    for exp202_mid in exp202_weak:
        exp202_wanted.update(exp202_flood.formula_hypotheses(
            exp202_before.get(exp202_mid, []),
            top_n=EXP202_CONFIG['consensus_depth'])[:EXP202_CONFIG['top_formulas']])
    assert exp202_wanted, 'no formula hypothesis could be read from the weak lists'

    exp202_paths = exp202_flood.discover_formula_pools()
    exp202_indexed = False
    if exp202_paths:
        exp202_pool = exp202_flood.load_formula_pool(exp202_paths)
    else:
        exp202_paths = exp202_flood.discover_structure_pools()
        assert exp202_paths, 'no attached parquet carries a smiles column'
        exp202_pool = exp202_flood.index_by_formula(
            exp202_paths, wanted=exp202_wanted,
            max_rows=EXP202_CONFIG['max_index_rows'])
        exp202_indexed = True
    assert exp202_pool, 'the attached pools hold no structure of any hypothesised formula'

    # exp_201's proposals, if that cell ran in this notebook.
    exp202_generated = {}
    exp202_proposals = exp202_root / 'exp201_proposals.json'
    if exp202_proposals.is_file():
        try:
            exp202_generated = {str(k): [str(s) for s in v]
                                for k, v in exp202_json.loads(
                                    exp202_proposals.read_text(encoding='utf-8')).items()}
        except Exception as exp202_gen_error:
            print('[exp_202] generator proposals unreadable:', exp202_gen_error, flush=True)

    exp202_identity = globals().get('metric_identity')
    if exp202_identity is None:
        from casmi.metric import smiles_to_inchikey14 as exp202_identity_fn
    else:
        def exp202_identity_fn(smiles, _of=exp202_identity):
            key = _of(smiles)
            if key is None:
                return None
            return key[0] if isinstance(key, (tuple, list)) else key

    def exp202_streams(molecule_id):
        listed = exp202_before.get(molecule_id, [])
        if not listed:
            return []
        hypotheses = exp202_flood.formula_hypotheses(
            listed, top_n=EXP202_CONFIG['consensus_depth'])[:EXP202_CONFIG['top_formulas']]
        raw = [(f'isomers_{index}', exp202_pool.get(formula, []))
               for index, formula in enumerate(hypotheses, start=1)]
        raw.append(('generator', exp202_generated.get(molecule_id, [])))
        order = None
        if EXP202_CONFIG['order_by_similarity']:
            order = exp202_flood.similarity_to(listed[0])
        return exp202_flood.order_streams(listed[0], raw, order_by=order,
                                          cap=EXP202_CONFIG['max_per_formula'])

    exp202_after, exp202_report = exp202_flood.portfolio(
        exp202_before, exp202_weak, exp202_streams, exp202_identity_fn,
        keep=EXP202_CONFIG['keep'])

    exp202_spent = exp202_time.time() - exp202_t0
    assert exp202_spent < EXP202_CONFIG['budget_s'], f'budget: {exp202_spent:.0f}s'
    exp202_flood.check_leaders_intact(exp202_before, exp202_after, exp202_identity_fn)

    exp202_out = exp202_pd.DataFrame(
        [(m, ';'.join(exp202_after[str(m)])) for m in exp202_frame.molecule_id],
        columns=['molecule_id', 'smiles'])
    assert exp202_out.molecule_id.tolist() == exp202_frame.molecule_id.tolist()
    exp202_flood.write_atomic(exp202_out, str(exp202_file))

    EXP202_RESULT = dict(exp202_report.as_dict(), status='applied',
                         weak_group=len(exp202_weak), weak_group_source=exp202_source,
                         pools=exp202_paths, pool_indexed_with_rdkit=exp202_indexed,
                         formulas_wanted=len(exp202_wanted), formulas_in_pool=len(exp202_pool),
                         generator_molecules=len(exp202_generated),
                         seconds=round(exp202_time.time() - exp202_t0, 1))
except Exception as exp202_error:
    EXP202_RESULT = {'status': 'error_submission_kept',
                     'error': f'{type(exp202_error).__name__}: {exp202_error}',
                     'seconds': round(exp202_time.time() - exp202_t0, 1)}
    print(exp202_tb.format_exc()[-2000:], flush=True)
try:
    (exp202_root / 'exp202_tail_portfolio_audit.json').write_text(
        exp202_json.dumps(dict(config=EXP202_CONFIG, result=EXP202_RESULT),
                          indent=2, default=str) + '\n', encoding='utf-8')
except Exception as exp202_receipt_error:
    print('[exp_202] receipt not written:', exp202_receipt_error, flush=True)
print('[exp_202]', {k: v for k, v in EXP202_RESULT.items() if k != 'per_molecule'}, flush=True)

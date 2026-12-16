# ════ exp_204 · coverage portfolio in ranks 2-25 of the weak group · Author J ════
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
import json as exp204_json
import time as exp204_time
import traceback as exp204_tb

EXP204_CONFIG = {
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

EXP204_RESULT = {'status': 'not_run'}
exp204_t0 = exp204_time.time()
exp204_root = globals().get('ROOT')
if exp204_root is None:
    exp204_root = __import__('pathlib').Path('/kaggle/working')
try:
    if not EXP204_CONFIG['enabled']:
        raise RuntimeError('disabled by config')
    import pandas as exp204_pd

    from casmi import tail_flood as exp204_flood

    exp204_file = exp204_root / 'submission.csv'

    exp204_elapsed = exp204_time.time() - globals().get('T0', exp204_t0)
    assert exp204_elapsed < EXP204_CONFIG['session_s'], f'session at {exp204_elapsed:.0f}s'

    # The notebook's own helper is the authority on the weak group.
    exp204_helper = globals().get('_weak_group')
    if exp204_helper is not None:
        exp204_weak = sorted(str(m) for m in exp204_helper())
        exp204_source = 'notebook helper'
    else:
        from casmi import qwen_rescue as exp204_rescue
        exp204_weak = sorted(str(m) for m in exp204_rescue.weak_group(exp204_root))
        exp204_source = 'qwen_rescue port'
    assert exp204_weak, 'the weak group is empty'

    exp204_frame = exp204_pd.read_csv(exp204_file, dtype=str, keep_default_na=False)
    assert list(exp204_frame.columns) == ['molecule_id', 'smiles'], exp204_frame.columns.tolist()
    exp204_before = {str(m): s.split(';') for m, s in
                     zip(exp204_frame.molecule_id, exp204_frame.smiles)}

    # Formulas the tails will actually ask about, so a pool without a formula column can be
    # indexed for those alone instead of all of it.
    exp204_wanted = set()
    for exp204_mid in exp204_weak:
        exp204_wanted.update(exp204_flood.formula_hypotheses(
            exp204_before.get(exp204_mid, []),
            top_n=EXP204_CONFIG['consensus_depth'])[:EXP204_CONFIG['top_formulas']])
    assert exp204_wanted, 'no formula hypothesis could be read from the weak lists'

    exp204_paths = exp204_flood.discover_formula_pools()
    exp204_indexed = False
    if exp204_paths:
        exp204_pool = exp204_flood.load_formula_pool(exp204_paths)
    else:
        exp204_paths = exp204_flood.discover_structure_pools()
        assert exp204_paths, 'no attached parquet carries a smiles column'
        exp204_pool = exp204_flood.index_by_formula(
            exp204_paths, wanted=exp204_wanted,
            max_rows=EXP204_CONFIG['max_index_rows'])
        exp204_indexed = True
    assert exp204_pool, 'the attached pools hold no structure of any hypothesised formula'

    # exp_201's proposals, if that cell ran in this notebook.
    exp204_generated = {}
    exp204_proposals = exp204_root / 'exp201_proposals.json'
    if exp204_proposals.is_file():
        try:
            exp204_generated = {str(k): [str(s) for s in v]
                                for k, v in exp204_json.loads(
                                    exp204_proposals.read_text(encoding='utf-8')).items()}
        except Exception as exp204_gen_error:
            print('[exp_204] generator proposals unreadable:', exp204_gen_error, flush=True)

    exp204_identity = globals().get('metric_identity')
    if exp204_identity is None:
        from casmi.metric import smiles_to_inchikey14 as exp204_identity_fn
    else:
        def exp204_identity_fn(smiles, _of=exp204_identity):
            key = _of(smiles)
            if key is None:
                return None
            return key[0] if isinstance(key, (tuple, list)) else key

    def exp204_streams(molecule_id):
        listed = exp204_before.get(molecule_id, [])
        if not listed:
            return []
        hypotheses = exp204_flood.formula_hypotheses(
            listed, top_n=EXP204_CONFIG['consensus_depth'])[:EXP204_CONFIG['top_formulas']]
        raw = [(f'isomers_{index}', exp204_pool.get(formula, []))
               for index, formula in enumerate(hypotheses, start=1)]
        raw.append(('generator', exp204_generated.get(molecule_id, [])))
        order = None
        if EXP204_CONFIG['order_by_similarity']:
            order = exp204_flood.similarity_to(listed[0])
        return exp204_flood.order_streams(listed[0], raw, order_by=order,
                                          cap=EXP204_CONFIG['max_per_formula'])

    exp204_after, exp204_report = exp204_flood.portfolio(
        exp204_before, exp204_weak, exp204_streams, exp204_identity_fn,
        keep=EXP204_CONFIG['keep'])

    exp204_spent = exp204_time.time() - exp204_t0
    assert exp204_spent < EXP204_CONFIG['budget_s'], f'budget: {exp204_spent:.0f}s'
    exp204_flood.check_leaders_intact(exp204_before, exp204_after, exp204_identity_fn)

    exp204_out = exp204_pd.DataFrame(
        [(m, ';'.join(exp204_after[str(m)])) for m in exp204_frame.molecule_id],
        columns=['molecule_id', 'smiles'])
    assert exp204_out.molecule_id.tolist() == exp204_frame.molecule_id.tolist()
    exp204_flood.write_atomic(exp204_out, str(exp204_file))

    EXP204_RESULT = dict(exp204_report.as_dict(), status='applied',
                         weak_group=len(exp204_weak), weak_group_source=exp204_source,
                         pools=exp204_paths, pool_indexed_with_rdkit=exp204_indexed,
                         formulas_wanted=len(exp204_wanted), formulas_in_pool=len(exp204_pool),
                         generator_molecules=len(exp204_generated),
                         seconds=round(exp204_time.time() - exp204_t0, 1))
except Exception as exp204_error:
    EXP204_RESULT = {'status': 'error_submission_kept',
                     'error': f'{type(exp204_error).__name__}: {exp204_error}',
                     'seconds': round(exp204_time.time() - exp204_t0, 1)}
    print(exp204_tb.format_exc()[-2000:], flush=True)
try:
    (exp204_root / 'exp204_tail_portfolio_audit.json').write_text(
        exp204_json.dumps(dict(config=EXP204_CONFIG, result=EXP204_RESULT),
                          indent=2, default=str) + '\n', encoding='utf-8')
except Exception as exp204_receipt_error:
    print('[exp_204] receipt not written:', exp204_receipt_error, flush=True)
print('[exp_204]', {k: v for k, v in EXP204_RESULT.items() if k != 'per_molecule'}, flush=True)

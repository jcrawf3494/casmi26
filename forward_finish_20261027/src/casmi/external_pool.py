from __future__ import annotations
import re
REGISTERED_ASSETS = {
    'coconut': 'COCONUT, CC0 / CC BY 4.0, host-cleared by name (743234); register row 2026-10-17',
    'pubchem': 'PubChem, public domain (NLM), host-cleared by name (745072); register row in §7',
}


COMPETITION_ONLY_DATASETS = ('enveda-casmi26-molecule-id-mass-spectra', 'casmi26-wheels',
                             'casmi26-exp004-keys', 'casmi26-matchms-wheels')


EXTERNAL_OWN_DATASETS = ('casmi26-coconut-pool', 'casmi26-ranker-b', 'casmi26-pubchem-np')


def check_external_policy(cfg, attached=None):
    """Raise unless the run's external assets agree with `cfg['external_data']`.

    `cfg['external_assets']` lists the external assets this notebook reads. `attached` is the
    list of Kaggle input directory names (see `kaggle_attached`); None off Kaggle.
    Returns a small record for results.md.
    """
    if 'external_data' not in cfg:
        raise ValueError("CONFIG must set 'external_data' (rules §0.8): False for the "
                         'competition-only path, True for the external path')
    flag = bool(cfg['external_data'])
    assets = [str(a).lower() for a in cfg.get('external_assets', [])]
    if not flag and assets:
        raise ValueError(f'external_data=False but CONFIG names external assets {assets}; a '
                         'competition-only result must not touch them')
    unregistered = [a for a in assets if a not in REGISTERED_ASSETS]
    if unregistered:
        raise ValueError(f'unregistered external assets {unregistered}: log them in '
                         'PROJECT_STATE §7 and REGISTERED_ASSETS first (rules §5.7)')
    foreign, ignored = [], []
    if attached is not None and not flag:
        allowed = {d.lower() for d in COMPETITION_ONLY_DATASETS} | {
            d.lower() for d in cfg.get('own_datasets', [])}
        # The competition's own mount slug is not fixed across Kaggle layouts (docs/ENV.md).
        rest = sorted(d for d in attached if d.lower() not in allowed
                      and not re.match(r'enveda.*casmi', d.lower()))
        # Our own casmi26-* Datasets the run does not read (e.g. casmi26-repo) are harmless;
        # external-data ones and anything not ours (rules §0.7) still stop the run.
        ignored = [d for d in rest if d.lower().startswith('casmi26-')
                   and d.lower() not in EXTERNAL_OWN_DATASETS]
        foreign = [d for d in rest if d not in ignored]
        if foreign:
            raise ValueError(f'external_data=False but these Kaggle inputs are attached: {foreign}. '
                             'Detach them: path A may not attach external-data or non-casmi26 '
                             "Datasets, and our own competition-only ones go in CONFIG['own_datasets']")
    return dict(external_data=flag, external_assets=assets,
                registered={a: REGISTERED_ASSETS[a] for a in assets},
                attached=sorted(attached) if attached is not None else None,
                ignored=ignored)


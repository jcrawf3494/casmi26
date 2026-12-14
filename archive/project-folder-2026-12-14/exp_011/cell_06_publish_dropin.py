# [cell 06] PUBLISH the wheels as a private, versioned Kaggle Dataset  (drop-in fix, 2026-10-21)
# WHY THE OLD CELL GOT 401: the KAGGLE_API_TOKEN secret holds a new-style KGAT_ token (docs/SETUP.md
# Part E). The old cell treated it as a legacy *key*, put it in KAGGLE_KEY and wrote a kaggle.json,
# so the client used legacy username:key Basic auth, which Kaggle rejects for a KGAT token. A KGAT
# token must reach the client as KAGGLE_API_TOKEN (Bearer auth). This cell clears every legacy
# credential first, so nothing stale from the earlier run can win, and decides create vs. new
# version by checking whether the Dataset exists instead of catching every error.
_t0 = time.time()
if not CONFIG['publish']:
    print(f"[cell 06] publish=False — upload {WHEELS} manually: Kaggle > Datasets > New Dataset")
    DATASET_REF = None
else:
    from google.colab import userdata
    raw = (userdata.get(CONFIG['kaggle_secret']) or '').strip()   # never printed
    assert raw, f"Colab Secret {CONFIG['kaggle_secret']} is empty — add it in the key-icon panel"

    # 1) wipe legacy credentials left by the old cell 06 (env vars AND ~/.kaggle/kaggle.json)
    for var in ('KAGGLE_USERNAME', 'KAGGLE_KEY', 'KAGGLE_API_TOKEN'):
        os.environ.pop(var, None)
    kdir = pathlib.Path.home() / '.kaggle'
    for f in ('kaggle.json', 'access_token', 'access_token.txt'):
        (kdir / f).unlink(missing_ok=True)

    # 2) hand the client the credential in the form it actually is
    if raw.startswith('{'):                              # a whole legacy kaggle.json pasted in
        creds = _json.loads(raw)
        os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = creds['username'], creds['key']
        mode = 'legacy kaggle.json'
    else:                                                # KGAT_ access token (the documented setup)
        if not raw.startswith('KGAT_'):
            print("  note: token does not start with KGAT_; trying it as an access token anyway")
        os.environ['KAGGLE_API_TOKEN'] = raw
        mode = 'access token (Bearer)'

    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle'], check=True)  # 2.x reads KAGGLE_API_TOKEN
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()                # a NEW instance re-reads the env above
    user = api.get_config_value('username')              # filled from the token itself
    assert user, ("Kaggle accepted no credential. Make a fresh token at kaggle.com > Settings > API > "
                  f"Create New API Token and paste it into the {CONFIG['kaggle_secret']} Colab Secret.")
    print(f"  authenticated as {user} via {mode}")

    DATASET_REF = f"{user}/{CONFIG['dataset_slug']}"
    shutil.copy(OUT / 'license_inventory.csv', WHEELS / 'license_inventory.csv')  # ships WITH the wheels
    (WHEELS / 'dataset-metadata.json').write_text(_json.dumps(
        {'title': CONFIG['dataset_title'], 'id': DATASET_REF,
         'licenses': [{'name': 'other'}]}, indent=2))

    # 3) create or version, decided by an existence check (a 401 must surface, not be swallowed)
    mine = api.dataset_list(mine=True, search=CONFIG['dataset_slug']) or []
    exists = any(getattr(d, 'ref', '') == DATASET_REF for d in mine if d is not None)
    if exists:
        resp = api.dataset_create_version(folder=str(WHEELS), version_notes=f"{CONFIG['pin']} closure",
                                          dir_mode='zip')
        action = 'new version'
    else:
        resp = api.dataset_create_new(folder=str(WHEELS), dir_mode='zip',
                                      public=not CONFIG['dataset_private'])
        action = 'created'
    err = getattr(resp, 'error', None)
    assert not err, f"Kaggle refused the {action}: {err}"
    print(f"  Dataset {action}: {DATASET_REF} (private={CONFIG['dataset_private']}) "
          f"· {getattr(resp, 'url', '') or 'https://www.kaggle.com/datasets/' + DATASET_REF}")
    print(f"  Kaggle needs a few minutes to process it; check `api.dataset_status('{DATASET_REF}')` == 'ready'")
    print(f"  attach it to a submission notebook alongside {CONFIG['rdkit_wheels_exp']}'s "
          f"casmi26-wheels, then: pip install matchms --no-index --find-links <both paths>")
print(f"[cell 06 done] {time.time()-_t0:.1f}s")
